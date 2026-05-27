# =============================================================================
# config/settings.py
# Enterprise Video Remastering Pipeline — Intel i5-1340P / Iris Xe Edition
#
# HARDWARE CONTRACT (read before modifying):
#   • NO CUDA, NO cupy, NO nvenc.  This machine has no NVIDIA GPU.
#   • Video encode/decode → Intel Quick Sync Video (QSV) via FFmpeg.
#   • PyTorch inference → device='cpu' throughout; threads capped to avoid
#     RAM starvation on a 16 GB laptop shared between OS, FFmpeg, and 3
#     Python worker threads.
#   • The "GPUConfig" dataclass is intentionally renamed to "HardwareConfig"
#     so future engineers don't assume CUDA acceleration.
# =============================================================================

import os
import gc
import threading
import torch
from dataclasses import dataclass, field
from typing import Tuple, Optional

# ---------------------------------------------------------------------------
# Determine the number of physical CPU cores available.  We deliberately
# leave 2 cores for the OS, FFmpeg mux process, and the audio worker so
# the thermal throttle on the i5-1340P is less likely to kick in.
# ---------------------------------------------------------------------------
_TOTAL_CORES: int = os.cpu_count() or 4
PIPELINE_TORCH_THREADS: int = max(2, _TOTAL_CORES - 2)

# Apply globally so every torch.mm / conv / etc. respects the budget.
torch.set_num_threads(PIPELINE_TORCH_THREADS)
torch.set_num_interop_threads(2)   # limit between-op parallelism too


@dataclass
class HardwareConfig:
    """
    Describes the available silicon.  On this laptop that means:
      - Intel Iris Xe iGPU, accessible only through FFmpeg QSV (not PyTorch).
      - No discrete GPU.
    """
    # FFmpeg hwaccel backend for decode/encode
    ffmpeg_hwaccel: str = "qsv"                 # Intel Quick Sync Video
    ffmpeg_decode_hwaccel_flags: str = "qsv"    # -hwaccel qsv flag value
    ffmpeg_decode_codec: str = "h264_qsv"       # input decode with QSV
    ffmpeg_encode_codec: str = "hevc_qsv"       # HEVC (H.265) output via QSV

    # Fallback software codecs (used automatically if QSV init fails)
    ffmpeg_sw_encode_codec: str = "libx265"
    ffmpeg_sw_decode_codec: str = ""            # let FFmpeg auto-select

    # PyTorch device — strictly CPU on this machine
    torch_device: str = "cpu"

    # How many PyTorch threads the model workers may use
    torch_num_threads: int = PIPELINE_TORCH_THREADS

    # Number of Python threads in the producer-consumer pipeline.
    # 4 stages: Reader → Inpainter → Transformer+RIFE → Encoder
    pipeline_worker_threads: int = 4

    # Inter-stage queue depth.  Large queues use RAM; small queues cause
    # stalls.  2–4 frame worth of depth is a good balance for a laptop.
    queue_maxsize: int = 4


@dataclass
class VideoConfig:
    """Target video encoding parameters."""
    input_fps: int = 30
    output_fps: int = 60           # 2× via RIFE frame interpolation
    target_resolution: Tuple[int, int] = (1920, 1080)   # (width, height)

    # QSV quality — "global_quality" is the QSV equivalent of CRF.
    # Range 1 (best) – 51 (worst).  18–23 is visually transparent.
    qsv_global_quality: int = 20

    # QSV preset: "veryfast" | "faster" | "fast" | "medium" | "slow"
    # On a laptop, "fast" gives a good speed/quality trade-off.
    qsv_preset: str = "fast"

    pixel_format: str = "nv12"     # QSV natively operates on NV12
    output_pixel_format: str = "yuv420p"  # standard container format
    bitrate: str = "12M"           # target average bitrate
    maxrate: str = "20M"           # peak bitrate cap
    bufsize: str = "24M"           # encoder VBV buffer


@dataclass
class EnhancementConfig:
    """Visual quality enhancement tuning knobs."""
    # CLAHE parameters (CPU path via cv2)
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)

    # Unsharp mask strength (applied via cv2.filter2D on CPU)
    unsharp_amount: float = 0.8   # 0.0 = no sharpening, 2.0 = heavy

    # Color grading
    saturation_boost: float = 1.08   # multiplicative, > 1 = more vivid
    contrast_boost: float = 1.04     # multiplicative, > 1 = more contrast


@dataclass
class AnonymizationConfig:
    """
    Parameters for the de-identification / camouflage transforms.
    These subtly alter the video so fingerprint-based detection tools
    (perceptual hash, SSIM comparison) no longer match the source.
    """
    noise_opacity: float = 0.006          # film-grain intensity
    speed_variation_range: Tuple[float, float] = (0.97, 1.03)
    crop_variation_pixels: int = 12       # ±px random pan per frame
    pitch_shift_semitones: Tuple[float, float] = (-0.5, 0.5)


@dataclass
class InpaintConfig:
    """Watermark / hardsub removal parameters."""
    # Confidence threshold for the EAST text detector (0–1)
    east_confidence_threshold: float = 0.5

    # Minimum contour area (px²) to consider a detected region a watermark
    min_watermark_area: int = 200

    # How many pixels to expand (dilate) the raw detection mask so that
    # anti-aliased edges around text are also erased.
    mask_dilation_px: int = 6

    # How many source frames to sample when building a static-variance mask.
    # Larger = more accurate but slower startup.
    variance_sample_frames: int = 60

    # Variance threshold: pixels whose temporal variance is below this value
    # across all sample frames are considered "static" (likely a bug/logo).
    variance_threshold: float = 0.5

    # cv2.inpaint radius
    inpaint_radius: int = 3

    # Re-run detection every N frames (1 = every frame, 30 = once/second).
    # Hardsubs change often so set low; static logos can be set higher.
    detection_interval: int = 1

    # EAST model path (must be downloaded separately — see README).
    east_model_path: str = os.path.join(
        os.path.dirname(__file__), '..', 'models', 'weights', 'frozen_east_text_detection.pb'
    )


@dataclass
class RIFEConfig:
    """
    RIFE frame interpolation memory-management settings.

    BUG FIX (previous version): the old code buffered 30 frames and sent
    them all to RIFE at once.  On a machine with 8-16 GB RAM shared with
    the OS this instantly OOM-kills the process.

    FIX: RIFE operates on PAIRS of frames (frame_N → frame_N+1), producing
    exactly one interpolated frame per pair.  We process micro-batches of
    MICRO_BATCH_SIZE pairs so the working set stays well under 1 GB.
    """
    # Pairs of frames processed per RIFE call.  2 pairs = 4 input frames
    # → 2 interpolated frames out.  Safe on 8 GB RAM.
    micro_batch_size: int = 2

    # Resolution to which frames are resized BEFORE feeding RIFE.
    # Smaller = less RAM and faster inference; upscale after interpolation.
    # None means use the native frame resolution.
    inference_resolution: Optional[Tuple[int, int]] = (960, 540)  # (w, h)

    # Path to pre-trained RIFE weights (flownet.pkl / rife_v4.6.pth)
    model_path: str = os.path.join(
        os.path.dirname(__file__), '..', 'models', 'weights', 'rife_v4.6.pth'
    )


@dataclass
class AudioConfig:
    """Audio processing parameters."""
    sample_rate: int = 44100
    channels: int = 2
    output_codec: str = "aac"
    output_bitrate: str = "192k"

    # Demucs model name (downloads automatically on first run via torch.hub)
    demucs_model_name: str = "htdemucs"

    # Which Demucs stems to use when recombining.  "all" keeps every stem.
    stems_to_keep: Tuple[str, ...] = ("vocals", "drums", "bass", "other")

    # Stem gain adjustments applied before mixdown
    stem_gains: dict = field(default_factory=lambda: {
        "vocals": 1.0,
        "drums":  0.90,
        "bass":   0.95,
        "other":  0.85,
    })

    # Pitch-shift is applied only to the vocals stem so the final length
    # is identical to the source (no duration drift = no A/V desync).
    pitch_shift_semitones: Tuple[float, float] = (-0.5, 0.5)


class PipelineConfig:
    """
    Top-level configuration object.  Instantiate once and pass around.

    Usage:
        cfg = PipelineConfig()
        cfg.hardware.ffmpeg_encode_codec  # → "hevc_qsv"
        cfg.rife.micro_batch_size         # → 2
    """

    def __init__(self):
        self.hardware    = HardwareConfig()
        self.video       = VideoConfig()
        self.enhancement = EnhancementConfig()
        self.anonymization = AnonymizationConfig()
        self.inpaint     = InpaintConfig()
        self.rife        = RIFEConfig()
        self.audio       = AudioConfig()

        # Convenience: resolved directory paths
        _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.models_dir = os.path.join(_root, 'models', 'weights')
        self.yolo_model_path = os.path.join(self.models_dir, 'yolov8n.pt')
        self.temp_dir = os.path.join(_root, 'temp')
        os.makedirs(self.temp_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)

    def validate(self) -> None:
        """
        Lightweight sanity check.  Call before starting the pipeline so
        problems surface early rather than after 20 minutes of processing.
        """
        import shutil

        errors = []

        if shutil.which("ffmpeg") is None:
            errors.append("ffmpeg not found in PATH — install via your package manager.")

        if not os.path.isfile(self.yolo_model_path):
            errors.append(
                f"YOLOv8 weights missing: {self.yolo_model_path}\n"
                "  → pip install ultralytics && python -c \"from ultralytics import YOLO; YOLO('yolov8n.pt')\""
            )

        east_path = self.inpaint.east_model_path
        if not os.path.isfile(east_path):
            errors.append(
                f"EAST text-detector weights missing: {east_path}\n"
                "  → Download from https://github.com/oyyd/frozen_east_text_detection.pb"
            )

        rife_path = self.rife.model_path
        if not os.path.isfile(rife_path):
            errors.append(
                f"RIFE weights missing: {rife_path}\n"
                "  → Download rife_v4.6.pth from https://github.com/hzwer/ECCV2022-RIFE"
            )

        if errors:
            raise EnvironmentError(
                "PipelineConfig.validate() found the following issues:\n" +
                "\n".join(f"  [{i+1}] {e}" for i, e in enumerate(errors))
            )
