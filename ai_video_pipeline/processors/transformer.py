# =============================================================================
# processors/transformer.py
# Spatiotemporal anonymisation transforms — CPU-only.
#
# Removes all cv2.cuda_GpuMat references.  All ops run on NumPy / OpenCV CPU
# which is perfectly adequate for the amounts of data processed per frame.
# =============================================================================

import logging
import random
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class SpatiotemporalTransformer:
    """
    Applies subtle geometric and noise transforms to each frame so the
    output video produces a different perceptual hash from the source.

    1. Content-aware crop (YOLO ROI → smart expand → slight random pan)
    2. Invisible film-grain noise overlay
    """

    def __init__(self, config, yolo_detector, rife_interpolator):
        self.config = config
        self.acfg   = config.anonymization
        self.yolo   = yolo_detector
        self.rife   = rife_interpolator    # kept as attribute; used by pipeline for interpolation

        # Cache last ROI to avoid re-running YOLO on every frame
        self._last_roi: Optional[Tuple[int, int, int, int]] = None
        self._roi_frame_counter: int = 0
        self._roi_refresh_interval: int = 15   # re-detect ROI every 15 frames

    # ──────────────────────────────────────────────────────────────────

    def detect_roi(
        self, frame_bgr: np.ndarray
    ) -> Tuple[int, int, int, int]:
        """
        Use YOLO to find the largest detected object (the main subject)
        and return its expanded bounding box as the ROI.

        Falls back to a centre-crop if nothing is detected.
        """
        h, w = frame_bgr.shape[:2]

        # Throttle YOLO calls
        if (
            self._last_roi is not None
            and self._roi_frame_counter % self._roi_refresh_interval != 0
        ):
            self._roi_frame_counter += 1
            return self._last_roi

        self._roi_frame_counter += 1

        detections = self.yolo.detect(frame_bgr)
        if detections:
            largest = detections[0]   # already sorted by area desc
            roi = self._expand_roi(largest, w, h)
        else:
            # Centre-crop fallback: 60% of frame
            margin_x = int(w * 0.20)
            margin_y = int(h * 0.20)
            roi = (margin_x, margin_y, w - margin_x, h - margin_y)

        self._last_roi = roi
        return roi

    def _expand_roi(
        self,
        bbox: Tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        expand_ratio: float = 0.20,
    ) -> Tuple[int, int, int, int]:
        """Expand a bounding box by expand_ratio on each side, clamped to frame."""
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1
        ex = int(bw * expand_ratio)
        ey = int(bh * expand_ratio)
        return (
            max(0,       x1 - ex),
            max(0,       y1 - ey),
            min(frame_w, x2 + ex),
            min(frame_h, y2 + ey),
        )

    # ──────────────────────────────────────────────────────────────────

    def smart_crop(
        self, frame_bgr: np.ndarray, roi: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """
        Crop to the ROI with a subtle per-frame random pan effect, then
        resize back to the original frame dimensions.

        The pan effect shifts the crop window by ±crop_variation_pixels
        pixels so consecutive frames have slightly different composition,
        defeating scene-boundary fingerprinting.
        """
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = roi
        v = self.acfg.crop_variation_pixels

        # Random sub-pixel pan
        dx = random.randint(-v, v)
        dy = random.randint(-v, v)
        x1c = max(0,  x1 + dx)
        y1c = max(0,  y1 + dy)
        x2c = min(w,  x2 + dx)
        y2c = min(h,  y2 + dy)

        # Guard against degenerate crop
        if x2c <= x1c or y2c <= y1c:
            return frame_bgr

        cropped = frame_bgr[y1c:y2c, x1c:x2c]
        resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LANCZOS4)
        return resized

    # ──────────────────────────────────────────────────────────────────

    def add_invisible_noise(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Overlay imperceptible film-grain noise (σ ≈ 1 DN on an 8-bit scale).

        Uses a mix of Gaussian and Poisson noise to simulate analogue film
        grain rather than pure digital noise, which is more visually neutral.
        """
        h, w = frame_bgr.shape[:2]
        opacity = self.acfg.noise_opacity   # default 0.006

        gaussian = np.random.normal(0.0, 1.0, (h, w, 3)).astype(np.float32)
        poisson  = np.random.poisson(1,        (h, w, 3)).astype(np.float32)
        poisson  = cv2.GaussianBlur(poisson, (3, 3), 0)

        grain = 0.65 * gaussian + 0.35 * poisson

        noisy = frame_bgr.astype(np.float32) + grain * opacity * 255.0
        return np.clip(noisy, 0, 255).astype(np.uint8)

    # ──────────────────────────────────────────────────────────────────

    def process_frame(
        self, frame_bgr: np.ndarray, frame_index: int
    ) -> np.ndarray:
        """
        Apply the full transformation pipeline to a single BGR frame.

        Parameters
        ----------
        frame_bgr   : H×W×3 uint8 NumPy array
        frame_index : global frame counter (used for future time-based fx)

        Returns
        -------
        np.ndarray  H×W×3 uint8 — transformed frame (same shape as input)
        """
        roi = self.detect_roi(frame_bgr)
        transformed = self.smart_crop(frame_bgr, roi)
        transformed = self.add_invisible_noise(transformed)
        return transformed
