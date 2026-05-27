# =============================================================================
# core/video_io.py
# Video I/O helpers — Intel QSV decode probe + cv2 frame reader.
#
# ORIGINAL FILE PROBLEMS
# ───────────────────────
# The original used:
#   ffmpeg.input(path, hwaccel='cuda', hwaccel_output_format='cuda')
#   cv2.cuda_GpuMat for every frame upload
#   GPUManager().gpu_manager (undefined circular reference)
#
# This rewrite:
#   • Probes Intel QSV decode availability via a short FFmpeg test run.
#   • Falls back to software (cv2 VideoCapture) transparently.
#   • Provides VideoMetadata — a single source of truth for frame dimensions,
#     fps, and total frames so every pipeline stage reads from one place.
#   • Provides a thread-safe FrameReader generator used by _thread_reader.
# =============================================================================

import logging
import os
import subprocess
from dataclasses import dataclass
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# VideoMetadata
# ---------------------------------------------------------------------------

@dataclass
class VideoMetadata:
    """All the facts about a source video file in one place."""
    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_s: float
    codec_name: str      # e.g. "h264", "hevc", "vp9"
    has_audio: bool

    @property
    def resolution(self) -> Tuple[int, int]:
        """(width, height)"""
        return (self.width, self.height)

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(self.height, 1)

    def __str__(self) -> str:
        return (
            f"{self.width}×{self.height} @ {self.fps:.2f} fps  "
            f"{self.total_frames} frames  {self.duration_s:.1f}s  "
            f"codec={self.codec_name}  audio={self.has_audio}"
        )


def probe_video(path: str) -> VideoMetadata:
    """
    Extract video metadata using cv2 + a lightweight ffprobe call for
    codec name and audio track presence.

    Falls back gracefully if ffprobe is absent.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cv2 cannot open video: {path}")

    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n     = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    duration = n / fps if fps > 0 else 0.0

    # Try ffprobe for codec + audio info
    codec_name = "unknown"
    has_audio  = False
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name",
                "-of", "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            codec_name = result.stdout.strip().splitlines()[0]

        audio_result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_name",
                "-of", "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            capture_output=True, text=True, timeout=10,
        )
        has_audio = bool(audio_result.stdout.strip())

    except (FileNotFoundError, subprocess.TimeoutExpired):
        logger.debug("ffprobe not available — codec/audio info unavailable")

    meta = VideoMetadata(
        path=path,
        width=w, height=h,
        fps=fps, total_frames=n,
        duration_s=duration,
        codec_name=codec_name,
        has_audio=has_audio,
    )
    logger.info(f"Video probe: {meta}")
    return meta


# ---------------------------------------------------------------------------
# QSV decode probe
# ---------------------------------------------------------------------------

def probe_qsv_decode(path: str, codec: str = "h264_qsv") -> bool:
    """
    Test whether Intel QSV hardware decode is available for the given file.

    Attempts to decode exactly 1 frame with the requested QSV codec.
    Returns True if FFmpeg exits cleanly, False otherwise.

    This is called once at pipeline startup.  If QSV decode is unavailable
    the pipeline continues with software (cv2) decode — only encoding is
    accelerated by QSV.
    """
    cmd = [
        "ffmpeg", "-y",
        "-hwaccel",        "qsv",
        "-hwaccel_device", "/dev/dri/renderD128",   # Intel iGPU DRM node
        "-c:v",            codec,
        "-i",              path,
        "-vframes",        "1",
        "-f",              "null",
        "-",
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, timeout=15,
        )
        ok = result.returncode == 0
        if ok:
            logger.info(f"Intel QSV decode available ({codec}) ✓")
        else:
            stderr = result.stderr.decode(errors="replace")[-400:]
            logger.info(f"QSV decode not available ({codec}): {stderr}")
        return ok
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        logger.debug(f"QSV probe failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# FrameReader — software decode via cv2 (the decode path used by Thread 1)
# ---------------------------------------------------------------------------

class FrameReader:
    """
    Iterator over BGR frames from a video file using cv2.VideoCapture.

    Why not FFmpeg pipe for decode?
    ────────────────────────────────
    • cv2 wraps FFmpeg's demuxer internally so we still get good format
      support without managing a subprocess.
    • For the i5-1340P the decode bottleneck is almost never the CPU —
      it's the downstream processing stages.  Software decode is fast enough.
    • QSV decode output surfaces cannot be read back to NumPy without an
      explicit download step that negates most of the QSV benefit on the
      decode side.  QSV value is maximised on the encode side.

    Usage
    ─────
    reader = FrameReader("input.mp4", start_frame=0)
    for idx, frame in reader:
        process(frame)   # frame is H×W×3 uint8 BGR ndarray
    """

    def __init__(
        self,
        path: str,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
    ):
        self.path        = path
        self.start_frame = start_frame
        self.end_frame   = end_frame
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> "FrameReader":
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise IOError(f"Cannot open video: {self.path}")
        if self.start_frame > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        return self

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "FrameReader":
        return self.open()

    def __exit__(self, *_) -> None:
        self.close()

    def __iter__(self) -> Generator[Tuple[int, np.ndarray], None, None]:
        """Yields (frame_index, bgr_frame) tuples."""
        if self._cap is None:
            self.open()

        idx = self.start_frame
        while True:
            if self.end_frame is not None and idx >= self.end_frame:
                break
            ret, frame = self._cap.read()
            if not ret:
                break
            yield idx, frame
            idx += 1

    @property
    def fps(self) -> float:
        if self._cap is None:
            self.open()
        return self._cap.get(cv2.CAP_PROP_FPS) or 30.0

    @property
    def total_frames(self) -> int:
        if self._cap is None:
            self.open()
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def width(self) -> int:
        if self._cap is None:
            self.open()
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        if self._cap is None:
            self.open()
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


# ---------------------------------------------------------------------------
# VideoIO — thin facade used by the original import path
# ---------------------------------------------------------------------------

class VideoIO:
    """
    Facade that the original codebase imported as `from core.video_io import VideoIO`.

    Provides probe_video() and FrameReader as instance methods so existing
    code that does  self.video_io.frame_generator(path)  still works.
    """

    def __init__(self, config):
        self.config = config

    def probe(self, path: str) -> VideoMetadata:
        return probe_video(path)

    def frame_generator(
        self, path: str, start: int = 0, end: Optional[int] = None
    ) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Convenience generator.  Used like:
            for idx, frame in self.video_io.frame_generator(input_path):
                ...
        """
        with FrameReader(path, start_frame=start, end_frame=end) as reader:
            yield from reader

    def check_qsv_available(self, path: str) -> bool:
        """
        Return True if QSV decode works for this file's codec.
        Caches the result for the lifetime of this VideoIO instance.
        """
        if not hasattr(self, "_qsv_checked"):
            meta = probe_video(path)
            qsv_codec = f"{meta.codec_name}_qsv"
            self._qsv_available = probe_qsv_decode(path, qsv_codec)
            self._qsv_checked = True
        return self._qsv_available
