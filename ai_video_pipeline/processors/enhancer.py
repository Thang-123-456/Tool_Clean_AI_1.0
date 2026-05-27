# =============================================================================
# processors/enhancer.py
# Visual quality enhancement — CPU-only (cv2 + NumPy).
#
# All cv2.cuda_ calls have been removed.  The Intel Iris Xe iGPU is NOT
# accessible from Python/OpenCV's CUDA module (that requires an NVIDIA GPU).
# The operations here are fast enough in pure CPU OpenCV for 1080p at 30 fps
# when combined with Intel QSV decode/encode handling the I/O throughput.
# =============================================================================

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VisualEnhancer:
    """
    Applies a sequence of perceptual quality improvements to each frame:
      1. CLAHE — adaptive local contrast enhancement (LAB L-channel)
      2. Saturation & brightness adjustment (HSV S+V channels)
      3. Unsharp mask — detail sharpening

    All operations run on CPU using OpenCV.
    """

    def __init__(self, config):
        self.cfg = config.enhancement

        # Pre-allocate the CLAHE object (stateless between frames)
        self._clahe = cv2.createCLAHE(
            clipLimit=self.cfg.clahe_clip_limit,
            tileGridSize=self.cfg.clahe_tile_grid_size,
        )

    # ──────────────────────────────────────────────────────────────────

    def apply_clahe(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Adaptive contrast enhancement via CLAHE on the L channel of LAB.

        Operates in LAB colour space so only luminance is touched;
        hue and chroma are unaffected.
        """
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2Lab)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self._clahe.apply(l_ch)
        lab_eq = cv2.merge([l_eq, a_ch, b_ch])
        return cv2.cvtColor(lab_eq, cv2.COLOR_Lab2BGR)

    # ──────────────────────────────────────────────────────────────────

    def adjust_color(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Boost saturation and value (brightness) in HSV space.

        Gains are applied as multiplicative scalars then clamped to [0, 255].
        """
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

        hsv[..., 1] = np.clip(hsv[..., 1] * self.cfg.saturation_boost, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * self.cfg.contrast_boost,   0, 255)

        hsv_u8 = hsv.astype(np.uint8)
        return cv2.cvtColor(hsv_u8, cv2.COLOR_HSV2BGR)

    # ──────────────────────────────────────────────────────────────────

    def apply_unsharp_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Unsharp mask: sharpen = original + amount × (original − blurred).

        Uses a 5×5 Gaussian blur as the low-pass component.
        Clamps output to uint8 range to prevent wrap-around artefacts.
        """
        if self.cfg.unsharp_amount <= 0.0:
            return frame_bgr

        blurred = cv2.GaussianBlur(frame_bgr, (5, 5), sigmaX=1.0)
        frame_f  = frame_bgr.astype(np.float32)
        blur_f   = blurred.astype(np.float32)

        sharpened = frame_f + self.cfg.unsharp_amount * (frame_f - blur_f)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    # ──────────────────────────────────────────────────────────────────

    def enhance_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Apply the full enhancement chain to a single BGR frame.

        Pipeline order matters:
          CLAHE → colour grading → sharpening

        CLAHE should come first so that subsequent colour operations have
        a well-distributed luminance distribution to work with.
        """
        out = self.apply_clahe(frame_bgr)
        out = self.adjust_color(out)
        out = self.apply_unsharp_mask(out)
        return out
