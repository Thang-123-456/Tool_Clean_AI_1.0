# =============================================================================
# processors/inpainter.py
# AI-driven watermark / hardsub removal — dynamic masks only.
#
# BUG FIX (previous version)
# ───────────────────────────
# The old _get_watermark_mask() in pipeline.py iterated over
# config.inpaint.watermark_regions — a list of HARDCODED percentage regions
# (top-left corner, top-right corner, bottom bar, centre).  The EAST detector
# and variance analysis built into AdvancedInpainter were never called.
#
# THE FIX
# ────────
# 1. build_static_mask() samples N frames at startup and computes a temporal-
#    variance mask.  Pixels that barely change (σ² < threshold) are likely
#    a bug or channel logo.  Result is cached and reused every frame.
#
# 2. detect_text_regions() runs the EAST text detector on the current frame
#    and returns bounding boxes around any detected text (hardsubs, lower
#    thirds, tickers).  Called every `config.inpaint.detection_interval`
#    frames so we don't pay full cost on every frame.
#
# 3. generate_mask() combines both masks (OR) and dilates to capture
#    anti-aliased edges.
#
# 4. process_frame() calls generate_mask() dynamically — no hardcoded coords.
# =============================================================================

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class AdvancedInpainter:
    """
    Detects and removes watermarks / hardsubs using two complementary methods:

    A) Temporal variance analysis (static logos/bugs)
       ─ Sample the first N frames; pixels with near-zero temporal variance
         are "frozen" → flag as a static watermark.

    B) EAST neural text detector (dynamic text / hardsubs)
       ─ Run EAST on each (or every Nth) frame to catch text that changes
         between frames (subtitles, lower-thirds, live tickers).

    The two binary masks are OR-combined, dilated, and fed to cv2.inpaint.
    """

    def __init__(self, config):
        self.config = config
        self.icfg = config.inpaint  # shorthand

        # Will be populated by build_static_mask() before frame processing
        self._static_mask: Optional[np.ndarray] = None

        # EAST text detector — loaded lazily on first use
        self._east_net: Optional[cv2.dnn.Net] = None
        self._east_output_names: Optional[List[str]] = None
        self._east_ready: bool = False

        # Frame counter for throttling EAST detections
        self._frame_counter: int = 0

        # Cache last dynamic mask so we don't re-run EAST every single frame
        self._last_dynamic_mask: Optional[np.ndarray] = None

        self._try_load_east()

    # ──────────────────────────────────────────────────────────────────
    # EAST loader
    # ──────────────────────────────────────────────────────────────────

    def _try_load_east(self) -> None:
        """
        Attempt to load the EAST text-detection model.

        If the weights file is absent we log a warning and fall back to
        variance-only detection — the pipeline still runs but will miss
        dynamic text (hardsubs).
        """
        model_path = self.icfg.east_model_path
        if not model_path or not (model_path.endswith(".pb") or model_path.endswith(".onnx")):
            logger.warning("EAST model path not configured; text detection disabled.")
            return

        if not __import__("os").path.isfile(model_path):
            logger.warning(
                f"EAST weights not found at {model_path}.\n"
                "  Dynamic text detection (hardsubs) is DISABLED.\n"
                "  Download from: https://github.com/oyyd/frozen_east_text_detection.pb\n"
                "  Only static-variance watermark removal will run."
            )
            return

        try:
            net = cv2.dnn.readNet(model_path)
            # Use CPU backend — no CUDA on this machine
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._east_net = net
            self._east_output_names = [
                "feature_fusion/Conv_7/Sigmoid",       # scores
                "feature_fusion/concat_3",             # geometry
            ]
            self._east_ready = True
            logger.info("EAST text detector loaded successfully (CPU)")
        except Exception as exc:
            logger.error(f"Failed to load EAST model: {exc} — falling back to variance-only")

    # ──────────────────────────────────────────────────────────────────
    # Phase 1 — Build static watermark mask from temporal variance
    # ──────────────────────────────────────────────────────────────────

    def build_static_mask(self, video_path: str) -> np.ndarray:
        """
        Sample the first N frames of the video and compute a binary mask
        where pixels have very low temporal variance (likely a static logo).

        Parameters
        ----------
        video_path : path to the source video file

        Returns
        -------
        np.ndarray  HxW uint8, values 0 or 255
        """
        n_frames = self.icfg.variance_sample_frames
        logger.info(f"Building static watermark mask from first {n_frames} frames…")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video for mask building: {video_path}")

        samples: List[np.ndarray] = []
        for _ in range(n_frames):
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            samples.append(gray)
        cap.release()

        if len(samples) < 2:
            logger.warning("Not enough frames to build variance mask; returning empty mask")
            h, w = samples[0].shape if samples else (1080, 1920)
            return np.zeros((h, w), dtype=np.uint8)

        stack = np.stack(samples, axis=0)    # (N, H, W)
        variance = np.var(stack, axis=0)     # (H, W)

        # Pixels with variance below threshold are "frozen" → watermark
        static_mask = (variance < self.icfg.variance_threshold).astype(np.uint8) * 255

        # Morphological ops to remove noise and fill gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        static_mask = cv2.morphologyEx(static_mask, cv2.MORPH_OPEN, kernel)

        # Reject tiny blobs (isolated noisy pixels)
        contours, _ = cv2.findContours(
            static_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        filtered = np.zeros_like(static_mask)
        for cnt in contours:
            if cv2.contourArea(cnt) >= self.icfg.min_watermark_area:
                cv2.drawContours(filtered, [cnt], -1, 255, thickness=cv2.FILLED)

        self._static_mask = filtered
        n_pixels = int(np.sum(filtered > 0))
        logger.info(
            f"Static watermark mask ready: {n_pixels} flagged pixels "
            f"({100 * n_pixels / (filtered.shape[0]*filtered.shape[1]):.2f}% of frame)"
        )
        return filtered

    # ──────────────────────────────────────────────────────────────────
    # Phase 2 — EAST dynamic text detection
    # ──────────────────────────────────────────────────────────────────

    def detect_text_regions(
        self,
        frame_bgr: np.ndarray,
    ) -> List[Tuple[int, int, int, int]]:
        """
        Run EAST on a single frame and return detected text bounding boxes.

        Returns
        -------
        List of (x1, y1, x2, y2) bounding boxes in pixel coordinates.
        Empty list if EAST is unavailable or no text is detected.
        """
        if not self._east_ready or self._east_net is None:
            return []

        h, w = frame_bgr.shape[:2]
        conf_thresh = self.icfg.east_confidence_threshold

        # EAST requires input dimensions that are multiples of 32.
        # We rescale to the nearest ≤ native size that satisfies this.
        new_w = max(32, (w // 32) * 32)
        new_h = max(32, (h // 32) * 32)

        blob = cv2.dnn.blobFromImage(
            frame_bgr,
            scalefactor=1.0,
            size=(new_w, new_h),
            mean=(123.68, 116.78, 103.94),
            swapRB=True,    # BGR → RGB
            crop=False,
        )

        self._east_net.setInput(blob)
        scores_raw, geometry_raw = self._east_net.forward(self._east_output_names)

        # ── Decode predictions ────────────────────────────────────────
        rows, cols = scores_raw.shape[2], scores_raw.shape[3]
        rects: List[Tuple[int, int, int, int]] = []
        confidences: List[float] = []

        scale_x = w / new_w
        scale_y = h / new_h

        for y in range(rows):
            sc   = scores_raw[0, 0, y]
            x0d  = geometry_raw[0, 0, y]   # top distance
            x1d  = geometry_raw[0, 1, y]   # right distance
            x2d  = geometry_raw[0, 2, y]   # bottom distance
            x3d  = geometry_raw[0, 3, y]   # left distance
            angles = geometry_raw[0, 4, y]

            for x in range(cols):
                if sc[x] < conf_thresh:
                    continue

                offset_x = x * 4.0
                offset_y = y * 4.0
                angle = angles[x]
                cos_a  = np.cos(angle)
                sin_a  = np.sin(angle)

                bh = x0d[x] + x2d[x]   # box height
                bw = x1d[x] + x3d[x]   # box width

                end_x = int(offset_x + cos_a * x1d[x] + sin_a * x2d[x])
                end_y = int(offset_y - sin_a * x1d[x] + cos_a * x2d[x])
                start_x = int(end_x - bw)
                start_y = int(end_y - bh)

                # Scale back to original frame coordinates
                sx1 = max(0, int(start_x * scale_x))
                sy1 = max(0, int(start_y * scale_y))
                sx2 = min(w, int(end_x   * scale_x))
                sy2 = min(h, int(end_y   * scale_y))

                # Reject degenerate boxes
                if sx2 <= sx1 or sy2 <= sy1:
                    continue

                rects.append((sx1, sy1, sx2, sy2))
                confidences.append(float(sc[x]))

        if not rects:
            return []

        # NMS to merge overlapping detections
        indices = cv2.dnn.NMSBoxes(
            bboxes=[(r[0], r[1], r[2]-r[0], r[3]-r[1]) for r in rects],
            scores=confidences,
            score_threshold=float(conf_thresh),
            nms_threshold=0.4,
        )

        if len(indices) == 0:
            return []

        # cv2 NMSBoxes returns different shapes depending on version
        flat = (indices.flatten() if hasattr(indices, "flatten")
                else [i[0] for i in indices])
        return [rects[i] for i in flat]

    # ──────────────────────────────────────────────────────────────────
    # Mask composition
    # ──────────────────────────────────────────────────────────────────

    def _build_dynamic_mask(
        self,
        frame_bgr: np.ndarray,
    ) -> np.ndarray:
        """
        Detect text in the current frame and return a binary mask
        (255 where text was found, 0 elsewhere).
        """
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        boxes = self.detect_text_regions(frame_bgr)
        pad = self.icfg.mask_dilation_px
        for x1, y1, x2, y2 in boxes:
            x1p = max(0, x1 - pad)
            y1p = max(0, y1 - pad)
            x2p = min(w, x2 + pad)
            y2p = min(h, y2 + pad)
            mask[y1p:y2p, x1p:x2p] = 255

        return mask

    def generate_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Combine static + dynamic masks for the current frame.

        Dynamic text detection is throttled to every
        `config.inpaint.detection_interval` frames and cached in between.

        Parameters
        ----------
        frame_bgr : current frame (H×W×3 uint8)

        Returns
        -------
        np.ndarray  H×W uint8 — 255 where inpainting should occur
        """
        h, w = frame_bgr.shape[:2]

        # ── Static mask ───────────────────────────────────────────────
        if self._static_mask is not None:
            sm = self._static_mask
            if sm.shape != (h, w):
                sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            sm = np.zeros((h, w), dtype=np.uint8)

        # ── Dynamic EAST mask (throttled) ────────────────────────────
        interval = max(1, self.icfg.detection_interval)
        if self._frame_counter % interval == 0 or self._last_dynamic_mask is None:
            dm = self._build_dynamic_mask(frame_bgr)
            self._last_dynamic_mask = dm
        else:
            dm = self._last_dynamic_mask

        self._frame_counter += 1

        # ── Combine ───────────────────────────────────────────────────
        combined = cv2.bitwise_or(sm, dm)

        # Dilate once more to catch any remaining fringe pixels
        if np.any(combined > 0):
            k = self.icfg.mask_dilation_px
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1)
            )
            combined = cv2.dilate(combined, kernel, iterations=1)

        return combined

    # ──────────────────────────────────────────────────────────────────
    # Inpainting
    # ──────────────────────────────────────────────────────────────────

    def _inpaint_frame(self, frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Apply cv2.inpaint on the CPU.

        We blend TELEA and NS results weighted by local edge density: NS
        (Navier-Stokes) preserves smooth gradients; TELEA (fast marching)
        is better at sharp edges.  Blending gives the best of both.
        """
        r = self.icfg.inpaint_radius

        inpainted_telea = cv2.inpaint(frame_bgr, mask, r, cv2.INPAINT_TELEA)
        inpainted_ns    = cv2.inpaint(frame_bgr, mask, r, cv2.INPAINT_NS)

        # Edge density in the masked region drives blend weight
        edges = cv2.Canny(frame_bgr, 80, 200)
        edge_weight = cv2.GaussianBlur(
            edges.astype(np.float32) / 255.0, (5, 5), 1.0
        )
        w3 = np.stack([edge_weight] * 3, axis=2)

        blended = (inpainted_ns.astype(np.float32) * w3 +
                   inpainted_telea.astype(np.float32) * (1.0 - w3))
        return blended.clip(0, 255).astype(np.uint8)

    # ──────────────────────────────────────────────────────────────────
    # Public entry point called by pipeline.py
    # ──────────────────────────────────────────────────────────────────

    def process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Generate a dynamic mask and inpaint the current frame.

        Parameters
        ----------
        frame_bgr : H×W×3 uint8 NumPy array (BGR, as from cv2.VideoCapture)

        Returns
        -------
        np.ndarray  H×W×3 uint8 — frame with watermarks/text removed
        """
        mask = self.generate_mask(frame_bgr)

        if not np.any(mask > 0):
            # Nothing to inpaint — return unchanged to save CPU time
            return frame_bgr

        return self._inpaint_frame(frame_bgr, mask)
