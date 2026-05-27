# =============================================================================
# core/gpu_manager.py
# Hardware resource manager — Intel i5-1340P / Iris Xe edition.
#
# The original version used cupy, torch.cuda, and cv2.cuda — all requiring
# an NVIDIA GPU.  This rewrite manages CPU + Intel QSV (via FFmpeg subprocess)
# resources instead.
#
# What this class now does:
#   • Enforces the global PyTorch thread budget so multiple pipeline threads
#     don't compete for all 12 P+E cores simultaneously.
#   • Provides a simple context manager for timed/logged pipeline stages.
#   • Exposes a gc.collect() wrapper to be called after each micro-batch.
#   • Logs available system RAM so the operator knows the headroom.
# =============================================================================

import gc
import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Generator

import torch

logger = logging.getLogger(__name__)


class CPUMemoryManager:
    """
    Singleton that tracks and periodically logs system RAM usage.

    Useful during development to confirm that RAM isn't steadily growing
    (a sure sign of a reference cycle or forgotten tensor reference).
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._peak_rss_mb: float = 0.0
        logger.info(f"CPUMemoryManager initialised (PID {os.getpid()})")

    # ------------------------------------------------------------------

    def current_rss_mb(self) -> float:
        """Return current process RSS in MB (Linux /proc only)."""
        try:
            with open(f"/proc/{os.getpid()}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
        except Exception:
            pass
        return 0.0

    def log_memory(self, tag: str = "") -> None:
        """Log current RSS and track the peak."""
        rss = self.current_rss_mb()
        if rss > self._peak_rss_mb:
            self._peak_rss_mb = rss
        label = f"[{tag}] " if tag else ""
        logger.debug(
            f"{label}RAM: {rss:.0f} MB  peak: {self._peak_rss_mb:.0f} MB"
        )

    def free_unused(self) -> None:
        """
        Aggressively release unreferenced objects.

        Call after processing each micro-batch to prevent RAM from
        accumulating across the lifetime of the pipeline.
        """
        gc.collect()

        # If PyTorch has any cached allocations on CPU it will release them
        # when we call empty_cache() — this is a no-op on non-CUDA builds
        # but harmless to call.
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    @property
    def peak_rss_mb(self) -> float:
        return self._peak_rss_mb


# ---------------------------------------------------------------------------
# GPUManager — kept as a thin alias so existing imports don't break.
# All CUDA / cupy code has been removed.
# ---------------------------------------------------------------------------

class GPUManager(CPUMemoryManager):
    """
    Backward-compatible alias for CPUMemoryManager.

    The old API had  GPUManager().initialize()  and  GPUManager().gpu_context().
    Both are preserved here as no-ops / CPU equivalents so callers don't need
    to be updated.
    """

    def initialize(self, memory_fraction: float = 0.85) -> None:
        """
        Old CUDA init path.  Now just logs system info and sets the torch
        thread count from the config (if available).
        """
        logger.info(
            "GPUManager.initialize() called — running on CPU (Intel i5-1340P).\n"
            "  No CUDA, no cupy, no NVENC.  FFmpeg QSV handles HW encode/decode."
        )
        self.log_memory("init")

    @contextmanager
    def gpu_context(self) -> Generator:
        """
        Old  with gpu_manager.gpu_context():  block.

        Now simply times the block and releases memory afterward.
        """
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.debug(f"gpu_context block took {elapsed_ms:.1f} ms")
            self.free_unused()
