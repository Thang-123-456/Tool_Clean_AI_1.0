# =============================================================================
# utils/tensor_utils.py
# CPU-safe tensor / NumPy conversion utilities.
#
# All helpers here are stateless functions — no class needed.  They are used
# by the model wrappers (RIFE, YOLO) and the processor stages to convert
# between cv2 BGR arrays and PyTorch tensors without touching CUDA or cupy.
# =============================================================================

import gc
import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Frame ↔ Tensor conversions
# ---------------------------------------------------------------------------

def bgr_to_tensor(
    frame_bgr: np.ndarray,
    target_size: Optional[Tuple[int, int]] = None,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Convert an H×W×3 uint8 BGR frame (as returned by cv2) to a
    (1, 3, H, W) float32 tensor in [0, 1] with RGB channel order.

    Parameters
    ----------
    frame_bgr   : NumPy array, dtype uint8, shape (H, W, 3)
    target_size : Optional (width, height) to resize to before conversion.
                  Uses INTER_AREA for downscale, INTER_LANCZOS4 for upscale.
    device      : torch.device — always 'cpu' in this pipeline.

    Returns
    -------
    torch.Tensor  shape (1, 3, H, W), dtype float32, range [0, 1]
    """
    if target_size is not None:
        tw, th = target_size
        h, w = frame_bgr.shape[:2]
        if (w, h) != (tw, th):
            interp = cv2.INTER_AREA if (tw * th < w * h) else cv2.INTER_LANCZOS4
            frame_bgr = cv2.resize(frame_bgr, (tw, th), interpolation=interp)

    # BGR → RGB
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # (H, W, 3) uint8 → (3, H, W) float32 / 255
    tensor = (
        torch.from_numpy(rgb.astype(np.float32) / 255.0)
        .permute(2, 0, 1)       # H W C → C H W
        .unsqueeze(0)            # → 1 C H W
        .to(device)
    )
    return tensor


def tensor_to_bgr(
    tensor: torch.Tensor,
    target_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Convert a (1, 3, H, W) float32 tensor in [0, 1] back to an
    H×W×3 uint8 BGR NumPy array.

    Parameters
    ----------
    tensor      : shape (1, 3, H, W) or (3, H, W), range [0, 1]
    target_size : Optional (width, height) to resize the output to.

    Returns
    -------
    np.ndarray  shape (H, W, 3), dtype uint8, BGR
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)    # (3, H, W)

    # (3, H, W) → (H, W, 3)
    arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)

    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    if target_size is not None:
        tw, th = target_size
        h, w = bgr.shape[:2]
        if (w, h) != (tw, th):
            interp = cv2.INTER_AREA if (tw * th < w * h) else cv2.INTER_LANCZOS4
            bgr = cv2.resize(bgr, (tw, th), interpolation=interp)

    return bgr


def frames_to_batch(
    frames_bgr: List[np.ndarray],
    target_size: Optional[Tuple[int, int]] = None,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Stack a list of BGR frames into a single (B, 3, H, W) batch tensor.

    Parameters
    ----------
    frames_bgr  : list of H×W×3 uint8 BGR arrays (all must be same size
                  OR target_size must be specified)
    target_size : Optional (width, height) — all frames resized to this.
    device      : torch.device

    Returns
    -------
    torch.Tensor  (B, 3, H, W) float32 in [0, 1]
    """
    tensors = [bgr_to_tensor(f, target_size, device) for f in frames_bgr]
    return torch.cat(tensors, dim=0)   # (B, 3, H, W)


def batch_to_frames(
    batch: torch.Tensor,
    target_size: Optional[Tuple[int, int]] = None,
) -> List[np.ndarray]:
    """
    Inverse of frames_to_batch.

    Parameters
    ----------
    batch       : (B, 3, H, W) float32 tensor
    target_size : Optional (width, height) for each output frame.

    Returns
    -------
    List of B H×W×3 uint8 BGR arrays.
    """
    return [tensor_to_bgr(batch[i].unsqueeze(0), target_size) for i in range(batch.shape[0])]


# ---------------------------------------------------------------------------
# Padding helpers (RIFE requires dims divisible by 32)
# ---------------------------------------------------------------------------

def pad_to_multiple(
    tensor: torch.Tensor,
    multiple: int = 32,
    mode: str = "reflect",
) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """
    Pad a (B, C, H, W) tensor so H and W are multiples of `multiple`.

    Returns
    -------
    padded_tensor  : (B, C, H_pad, W_pad)
    padding        : (pad_left, pad_right, pad_top, pad_bottom) — needed
                     to undo the padding after inference.
    """
    _, _, h, w = tensor.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    pad_top    = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left   = pad_w // 2
    pad_right  = pad_w - pad_left

    # F.pad order: (left, right, top, bottom)
    padded = F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), mode=mode)
    return padded, (pad_left, pad_right, pad_top, pad_bottom)


def unpad(
    tensor: torch.Tensor,
    padding: Tuple[int, int, int, int],
) -> torch.Tensor:
    """
    Remove padding applied by pad_to_multiple.

    Parameters
    ----------
    tensor  : (B, C, H_pad, W_pad)
    padding : (pad_left, pad_right, pad_top, pad_bottom)

    Returns
    -------
    torch.Tensor  (B, C, H_orig, W_orig)
    """
    pad_left, pad_right, pad_top, pad_bottom = padding
    _, _, h, w = tensor.shape
    h_end = h - pad_bottom if pad_bottom > 0 else h
    w_end = w - pad_right  if pad_right  > 0 else w
    return tensor[:, :, pad_top:h_end, pad_left:w_end]


# ---------------------------------------------------------------------------
# Memory accounting
# ---------------------------------------------------------------------------

def tensor_ram_mb(tensor: torch.Tensor) -> float:
    """Return the RAM footprint of a tensor in megabytes."""
    return tensor.nelement() * tensor.element_size() / (1024 ** 2)


def estimate_batch_ram_mb(
    n_frames: int,
    width: int,
    height: int,
    dtype: torch.dtype = torch.float32,
    channels: int = 3,
) -> float:
    """
    Estimate how much RAM a batch of frames will consume as a tensor.

    Useful for deciding micro-batch sizes before allocating.

    Example
    -------
    >>> estimate_batch_ram_mb(2, 960, 540)
    5.93   # MB — safe for a RIFE micro-batch pair
    >>> estimate_batch_ram_mb(30, 1920, 1080)
    669.0  # MB — the old buffer that caused OOM
    """
    bytes_per_element = {
        torch.float32: 4,
        torch.float16: 2,
        torch.uint8:   1,
    }.get(dtype, 4)

    total_bytes = n_frames * channels * height * width * bytes_per_element
    return total_bytes / (1024 ** 2)


def safe_micro_batch_size(
    width: int,
    height: int,
    available_ram_mb: float = 2048.0,
    safety_factor: float = 4.0,
) -> int:
    """
    Suggest a conservative micro-batch size for RIFE given available RAM.

    RIFE's intermediate feature maps are roughly `safety_factor` × the raw
    input size.  We keep the working set under available_ram_mb / 2 so
    we stay well within limits.

    Parameters
    ----------
    width, height      : frame dimensions (the RIFE inference resolution)
    available_ram_mb   : headroom left for this process (conservative default 2 GB)
    safety_factor      : multiplier for RIFE's intermediate allocations (~4×)

    Returns
    -------
    int  : recommended micro_batch_size (at least 1)
    """
    ram_per_pair_mb = estimate_batch_ram_mb(2, width, height) * safety_factor
    budget_mb = available_ram_mb / 2.0           # use half the headroom
    size = max(1, int(budget_mb / max(ram_per_pair_mb, 1)))
    logger.debug(
        f"safe_micro_batch_size: {size} pairs  "
        f"(~{ram_per_pair_mb:.0f} MB/pair, budget {budget_mb:.0f} MB)"
    )
    return size


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def normalize(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std:  Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """
    ImageNet-style normalisation for a (B, 3, H, W) or (3, H, W) tensor.

    Used when feeding frames to models trained with ImageNet statistics
    (e.g. YOLO backbone, future super-resolution models).
    """
    mean_t = torch.tensor(mean, dtype=tensor.dtype).view(1, 3, 1, 1)
    std_t  = torch.tensor(std,  dtype=tensor.dtype).view(1, 3, 1, 1)
    if tensor.dim() == 3:
        mean_t = mean_t.squeeze(0)
        std_t  = std_t.squeeze(0)
    return (tensor - mean_t) / (std_t + 1e-8)


def denormalize(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std:  Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Inverse of normalize()."""
    mean_t = torch.tensor(mean, dtype=tensor.dtype).view(1, 3, 1, 1)
    std_t  = torch.tensor(std,  dtype=tensor.dtype).view(1, 3, 1, 1)
    if tensor.dim() == 3:
        mean_t = mean_t.squeeze(0)
        std_t  = std_t.squeeze(0)
    return tensor * std_t + mean_t


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

def free_tensors(*tensors: torch.Tensor) -> None:
    """
    Delete tensor references and call gc.collect().

    Convenience wrapper for the pattern that appears after every RIFE call:
        free_tensors(t0, t1, mid)
    """
    for t in tensors:
        del t
    gc.collect()
