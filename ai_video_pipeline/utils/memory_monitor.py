# =============================================================================
# utils/memory_monitor.py
# Background RAM watchdog — logs a warning when RSS climbs above a threshold.
#
# On a 16 GB laptop with an iGPU that shares system RAM, the pipeline must
# never exhaust memory.  This module runs a daemon thread that samples RSS
# every few seconds and emits WARNING logs before things go critical.
# =============================================================================

import gc
import logging
import os
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)


def _read_rss_mb() -> float:
    """Read the current process RSS from /proc (Linux only)."""
    try:
        with open(f"/proc/{os.getpid()}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def _read_system_available_mb() -> float:
    """Read MemAvailable from /proc/meminfo (Linux only)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float("inf")


class MemoryWatchdog:
    """
    Daemon thread that monitors RAM usage and calls back when limits are hit.

    Usage
    ─────
    watchdog = MemoryWatchdog(warn_rss_mb=8000, critical_rss_mb=12000)
    watchdog.start()
    # … run pipeline …
    watchdog.stop()
    print(watchdog.peak_rss_mb)
    """

    def __init__(
        self,
        warn_rss_mb: float = 8_000,
        critical_rss_mb: float = 12_000,
        poll_interval_s: float = 5.0,
        on_critical: Optional[Callable[[], None]] = None,
    ):
        """
        Parameters
        ----------
        warn_rss_mb      : Log WARNING when process RSS exceeds this value.
        critical_rss_mb  : Log ERROR (and call on_critical) above this value.
        poll_interval_s  : How often to sample, in seconds.
        on_critical      : Optional callback invoked when critical threshold
                           is breached (e.g. trigger GC or abort a stage).
        """
        self._warn     = warn_rss_mb
        self._critical = critical_rss_mb
        self._interval = poll_interval_s
        self._on_crit  = on_critical or self._default_critical_handler

        self._peak_rss: float = 0.0
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="MemWatchdog", daemon=True
        )

    # ------------------------------------------------------------------

    def start(self) -> "MemoryWatchdog":
        self._thread.start()
        logger.debug(
            f"MemoryWatchdog started  warn={self._warn:.0f} MB  "
            f"critical={self._critical:.0f} MB  interval={self._interval}s"
        )
        return self

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=self._interval * 2)

    @property
    def peak_rss_mb(self) -> float:
        return self._peak_rss

    # ------------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop_event.wait(timeout=self._interval):
            rss = _read_rss_mb()
            avail = _read_system_available_mb()

            if rss > self._peak_rss:
                self._peak_rss = rss

            if rss >= self._critical:
                logger.error(
                    f"⚠ CRITICAL RAM: process RSS {rss:.0f} MB  "
                    f"system available {avail:.0f} MB  — invoking handler"
                )
                self._on_crit()

            elif rss >= self._warn:
                logger.warning(
                    f"High RAM: process RSS {rss:.0f} MB  "
                    f"system available {avail:.0f} MB"
                )
            else:
                logger.debug(
                    f"RAM OK: {rss:.0f} MB RSS  {avail:.0f} MB available"
                )

    @staticmethod
    def _default_critical_handler() -> None:
        """
        Default response to a critical RAM event: force a GC cycle and log.

        A more aggressive handler might pause the producer threads or reduce
        the RIFE micro-batch size dynamically, but for a first pass GC is
        the safest non-disruptive action.
        """
        logger.error("MemoryWatchdog: running emergency gc.collect()")
        gc.collect()


# ---------------------------------------------------------------------------
# Convenience context manager
# ---------------------------------------------------------------------------

class monitor_memory:
    """
    Context manager that starts the watchdog on entry and stops on exit.

    Usage
    ─────
    with monitor_memory(warn_rss_mb=8000, critical_rss_mb=12000) as wdog:
        pipeline.process_video(...)
    print(f"Peak RAM: {wdog.peak_rss_mb:.0f} MB")
    """

    def __init__(self, **kwargs):
        self._watchdog = MemoryWatchdog(**kwargs)

    def __enter__(self) -> MemoryWatchdog:
        self._watchdog.start()
        return self._watchdog

    def __exit__(self, *_) -> None:
        self._watchdog.stop()
        logger.info(f"Peak process RSS: {self._watchdog.peak_rss_mb:.0f} MB")
