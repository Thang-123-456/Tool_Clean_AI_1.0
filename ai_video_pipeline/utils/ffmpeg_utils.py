# =============================================================================
# utils/ffmpeg_utils.py
# FFmpeg helper utilities — Intel QSV command builders and safe subprocess wrappers.
#
# All functions in this module are pure utility: no class state, no model
# loading.  They are imported by pipeline.py and core/video_io.py.
# =============================================================================

import logging
import os
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Environment checks
# ---------------------------------------------------------------------------

def check_ffmpeg_available() -> bool:
    """Return True if ffmpeg is on PATH."""
    found = shutil.which("ffmpeg") is not None
    if not found:
        logger.error(
            "ffmpeg not found in PATH.\n"
            "Install via:  sudo apt install ffmpeg\n"
            "or build from source with --enable-libmfx for QSV support."
        )
    return found


def get_ffmpeg_version() -> Optional[str]:
    """Return the ffmpeg version string, or None if not available."""
    try:
        r = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0:
            return r.stdout.splitlines()[0]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def list_available_encoders() -> List[str]:
    """Return a list of encoder names that ffmpeg supports on this machine."""
    try:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=10,
        )
        encoders = []
        for line in r.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0].startswith("V"):
                encoders.append(parts[1])
        return encoders
    except Exception:
        return []


def qsv_encoder_available(codec: str = "hevc_qsv") -> bool:
    """
    Test whether a QSV encoder is compiled into this FFmpeg build AND the
    Intel iGPU driver is accessible.

    We do a short null-encode of a synthetic 1-frame black video rather
    than checking the encoder list alone, because the encoder may be
    compiled in but the driver (intel-media-va-driver) might not be loaded.
    """
    if codec not in list_available_encoders():
        logger.info(f"{codec} not compiled into this FFmpeg build")
        return False

    cmd = [
        "ffmpeg", "-y",
        "-f",       "lavfi",
        "-i",       "color=black:size=64x64:rate=1:duration=0.1",
        "-init_hw_device", "qsv=hw",
        "-vf",      "hwupload=extra_hw_frames=4,format=qsv",
        "-c:v",     codec,
        "-frames:v", "1",
        "-f",       "null", "-",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=15)
        ok = r.returncode == 0
        if ok:
            logger.info(f"QSV encoder '{codec}' verified ✓")
        else:
            stderr = r.stderr.decode(errors="replace")[-300:]
            logger.info(f"QSV encoder '{codec}' unavailable: {stderr}")
        return ok
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        logger.debug(f"QSV encoder test failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Command builders
# ---------------------------------------------------------------------------

def build_extract_audio_cmd(
    input_path: str,
    output_path: str,
    sample_rate: int = 44100,
    channels: int = 2,
) -> List[str]:
    """
    FFmpeg command to extract raw PCM audio from a video file.

    Always extracts to uncompressed WAV so downstream processing (Demucs,
    librosa) sees lossless data.
    """
    return [
        "ffmpeg", "-y",
        "-i",       input_path,
        "-vn",                          # no video
        "-acodec",  "pcm_s16le",        # 16-bit PCM
        "-ar",      str(sample_rate),
        "-ac",      str(channels),
        output_path,
    ]


def build_mux_cmd(
    video_path: str,
    audio_path: str,
    output_path: str,
    audio_codec: str = "aac",
    audio_bitrate: str = "192k",
) -> List[str]:
    """
    FFmpeg command to combine a (silent) video with a processed audio track.

    Uses stream-copy for video (no re-encode) and encodes audio to AAC.
    -movflags +faststart re-orders the MP4 atoms so web players can begin
    playback before the full file is downloaded.
    """
    return [
        "ffmpeg", "-y",
        "-i",       video_path,
        "-i",       audio_path,
        "-c:v",     "copy",             # stream-copy — no video re-encode
        "-c:a",     audio_codec,
        "-b:a",     audio_bitrate,
        "-movflags", "+faststart",
        output_path,
    ]


def build_qsv_encode_cmd(
    output_path: str,
    width: int,
    height: int,
    fps: int,
    global_quality: int = 20,
    preset: str = "fast",
    bitrate: str = "12M",
    maxrate: str = "20M",
    bufsize: str = "24M",
    pixel_format: str = "yuv420p",
) -> List[str]:
    """
    FFmpeg command that reads raw BGR24 frames from stdin and encodes
    to HEVC using Intel Quick Sync Video (hevc_qsv).

    The caller must open this command as a subprocess with stdin=PIPE
    and write frame bytes to proc.stdin.
    """
    return [
        "ffmpeg", "-y",
        # ── Raw input from pipeline stdin ──────────────────────────────
        "-f",        "rawvideo",
        "-pix_fmt",  "bgr24",
        "-s",        f"{width}x{height}",
        "-r",        str(fps),
        "-i",        "pipe:0",
        # ── QSV hardware device init ────────────────────────────────────
        "-init_hw_device", "qsv=hw",
        "-filter_hw_device", "hw",
        # ── Upload frame to QSV surface then encode ────────────────────
        "-vf",       "hwupload=extra_hw_frames=64,format=qsv",
        "-c:v",      "hevc_qsv",
        "-global_quality", str(global_quality),
        "-preset",   preset,
        "-b:v",      bitrate,
        "-maxrate",  maxrate,
        "-bufsize",  bufsize,
        "-pix_fmt",  pixel_format,
        "-movflags", "+faststart",
        output_path,
    ]


def build_sw_encode_cmd(
    output_path: str,
    width: int,
    height: int,
    fps: int,
    crf: int = 22,
    preset: str = "fast",
    bitrate: str = "12M",
    pixel_format: str = "yuv420p",
) -> List[str]:
    """
    Software fallback encoder command (libx265) for when QSV is unavailable.

    Same stdin interface as build_qsv_encode_cmd so the encoder thread
    can switch transparently.
    """
    return [
        "ffmpeg", "-y",
        "-f",       "rawvideo",
        "-pix_fmt", "bgr24",
        "-s",       f"{width}x{height}",
        "-r",       str(fps),
        "-i",       "pipe:0",
        "-c:v",     "libx265",
        "-crf",     str(crf),
        "-preset",  preset,
        "-b:v",     bitrate,
        "-pix_fmt", pixel_format,
        "-movflags", "+faststart",
        output_path,
    ]


# ---------------------------------------------------------------------------
# Safe subprocess runner
# ---------------------------------------------------------------------------

def run_ffmpeg(
    cmd: List[str],
    timeout: int = 3600,
    log_stderr: bool = True,
) -> subprocess.CompletedProcess:
    """
    Run an FFmpeg command synchronously and raise on non-zero exit.

    Parameters
    ----------
    cmd         : Full command list including 'ffmpeg' as first element.
    timeout     : Hard timeout in seconds.
    log_stderr  : If True, write FFmpeg stderr to the Python logger.

    Raises
    ------
    RuntimeError if FFmpeg exits with a non-zero return code.
    """
    logger.debug(f"FFmpeg: {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        capture_output=True,
        timeout=timeout,
    )
    if log_stderr and result.stderr:
        # FFmpeg writes progress to stderr even on success; only log at
        # WARNING level when the exit code is non-zero.
        level = logging.WARNING if result.returncode != 0 else logging.DEBUG
        logger.log(level, result.stderr.decode(errors="replace")[-800:])

    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed (exit {result.returncode}).\n"
            f"Command: {' '.join(cmd)}\n"
            f"Stderr (tail): {result.stderr.decode(errors='replace')[-600:]}"
        )
    return result


def start_ffmpeg_pipe(
    cmd: List[str],
) -> subprocess.Popen:
    """
    Launch an FFmpeg process with stdin=PIPE for streaming frame data.

    Returns the Popen object.  The caller must:
        proc.stdin.write(frame_bytes)
        proc.stdin.close()
        proc.wait()
    """
    logger.debug(f"FFmpeg pipe start: {' '.join(cmd)}")
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


# ---------------------------------------------------------------------------
# Diagnostic summary
# ---------------------------------------------------------------------------

def print_environment_summary() -> Dict[str, object]:
    """
    Print a human-readable summary of the FFmpeg + QSV environment.

    Useful for debugging why QSV isn't working.
    """
    info: Dict[str, object] = {}

    version = get_ffmpeg_version()
    info["ffmpeg_version"] = version or "NOT FOUND"

    drm_node = "/dev/dri/renderD128"
    info["drm_node_exists"]    = os.path.exists(drm_node)
    info["drm_node_readable"]  = os.access(drm_node, os.R_OK) if os.path.exists(drm_node) else False

    info["hevc_qsv_available"] = qsv_encoder_available("hevc_qsv")
    info["h264_qsv_available"] = qsv_encoder_available("h264_qsv")

    lines = ["", "─── FFmpeg / Intel QSV Environment ───"]
    for k, v in info.items():
        flag = "✓" if v and v is not False and v != "NOT FOUND" else "✗"
        lines.append(f"  {flag}  {k:<30s} {v}")
    lines.append("")

    print("\n".join(lines))
    logger.info("\n".join(lines))
    return info
