# =============================================================================
# config/models_config.py
# Per-model hyperparameter configuration.
#
# Keeping model-specific knobs here (rather than buried in PipelineConfig)
# means you can tune YOLO confidence or RIFE timestep without touching the
# pipeline orchestration code.  All values have been chosen conservatively
# for an Intel i5-1340P with 16 GB RAM.
# =============================================================================

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class YOLOModelConfig:
    """
    Tuning parameters for the YOLOv8 object detector.

    The detector is used exclusively for ROI (region-of-interest) detection
    so the SpatiotemporalTransformer can apply a content-aware crop.  We
    do NOT need high-confidence class labels — just a reliable bounding box
    around the dominant subject — so confidence can be set lower than in a
    typical detection task.
    """

    # Minimum detection confidence [0–1].
    # Lower = more detections but more false positives.
    # 0.20 catches most subjects without swamping the transformer with noise.
    confidence_threshold: float = 0.20

    # Non-Maximum Suppression IoU threshold.
    # Boxes with IoU > this value are merged.
    nms_iou_threshold: float = 0.45

    # COCO class IDs we care about.  Empty list = use all classes.
    # Restricting to "person" (0) + common object classes avoids treating
    # on-screen text or logos as the ROI subject.
    # See: https://docs.ultralytics.com/datasets/detect/coco/#categories
    target_class_ids: List[int] = field(default_factory=lambda: [
        0,   # person
        1,   # bicycle
        2,   # car
        3,   # motorcycle
        5,   # bus
        7,   # truck
        14,  # bird
        15,  # cat
        16,  # dog
        17,  # horse
        62,  # tv / monitor
        63,  # laptop
    ])

    # How many frames to skip between full YOLO inference calls.
    # Subjects rarely move so fast that ROI changes every single frame.
    # 15 = re-detect every 0.5 s at 30 fps — good balance of accuracy vs CPU.
    inference_stride: int = 15

    # Input image size fed to YOLO.  Must be a multiple of 32.
    # Smaller = faster but lower accuracy on small subjects.
    # 640 is the YOLOv8 native training size.
    imgsz: int = 640

    # How much to expand the raw detection bbox (as a fraction of bbox size)
    # before using it as the crop ROI.
    roi_expand_ratio: float = 0.20


@dataclass
class RIFEModelConfig:
    """
    RIFE frame-interpolation model parameters.

    RIFE produces one synthetic mid-frame between each pair of input frames,
    doubling the apparent frame rate (30 → 60 fps).
    """

    # Timestep for the interpolated frame: 0.5 = exactly halfway.
    # Values other than 0.5 shift the interpolated frame toward one
    # of the inputs (useful for slow-motion effects, not needed here).
    timestep: float = 0.5

    # Resolution to which frames are downscaled BEFORE feeding RIFE.
    # None = use native input resolution.
    # Downscaling saves RAM and speeds up CPU inference at a minor quality
    # cost; RIFE output is then upscaled back to original size via Lanczos.
    # At 960×540 the working set per pair is ~47 MB.  At 1920×1080 it's ~188 MB.
    inference_resolution: Tuple[int, int] = (960, 540)   # (width, height)

    # Maximum pairs to process in a single torch.no_grad() block.
    # 1 = safest; 2 = good throughput without RAM pressure on 16 GB laptop.
    micro_batch_size: int = 2

    # Interpolation method for upscaling after low-res RIFE inference.
    # cv2.INTER_LANCZOS4 (slow, high quality) vs cv2.INTER_LINEAR (fast).
    upscale_interpolation: int = 4   # cv2.INTER_LANCZOS4


@dataclass
class DemucsModelConfig:
    """
    Demucs source-separation model parameters.

    htdemucs is the recommended model for music + speech separation.
    It supports 4 stems: vocals, drums, bass, other.
    """

    # Model variant.  Options: 'htdemucs', 'htdemucs_ft', 'mdx_extra'
    # 'htdemucs' downloads ~300 MB; 'htdemucs_ft' is fine-tuned (~600 MB).
    model_name: str = "htdemucs"

    # Segment length in seconds for chunked inference.
    # Shorter = less RAM; longer = better temporal coherence at boundaries.
    # 10 s keeps peak RAM under 3 GB on CPU with htdemucs.
    segment_length_s: int = 10

    # Overlap between segments [0–1].  Higher overlap = smoother boundaries
    # but more compute (each second of audio is processed 1/(1-overlap) times).
    overlap: float = 0.25

    # Number of random shifts applied during inference for quality boost.
    # shifts=0 = fastest; shifts=1 adds one random circular shift.
    shifts: int = 0

    # Whether to split stereo into two mono passes and recombine.
    # split_stereo=True slightly improves stereo separation at 2× compute cost.
    split_stereo: bool = False


@dataclass
class EASTModelConfig:
    """
    EAST text-detection model parameters used by AdvancedInpainter.
    """

    # Detection confidence — lower catches more text but generates false masks.
    # 0.5 is the standard EAST paper threshold.
    confidence_threshold: float = 0.5

    # NMS threshold for merging overlapping text boxes.
    nms_threshold: float = 0.4

    # Mean pixel values used during training (ImageNet means, BGR order)
    mean_bgr: Tuple[float, float, float] = (123.68, 116.78, 103.94)

    # Maximum input size fed to EAST.  Must be a multiple of 32.
    # Smaller = faster but misses small text.
    # 640×640 covers most 1080p subtitle sizes comfortably.
    max_side: int = 640


@dataclass
class AllModelsConfig:
    """
    Aggregates all per-model configs into one object.

    Usage in pipeline:
        from config.models_config import AllModelsConfig
        mcfg = AllModelsConfig()
        stride = mcfg.yolo.inference_stride
    """
    yolo:   YOLOModelConfig  = field(default_factory=YOLOModelConfig)
    rife:   RIFEModelConfig  = field(default_factory=RIFEModelConfig)
    demucs: DemucsModelConfig = field(default_factory=DemucsModelConfig)
    east:   EASTModelConfig  = field(default_factory=EASTModelConfig)


# Convenience singleton — import this directly if you just need defaults.
DEFAULT_MODELS_CONFIG = AllModelsConfig()
