# =============================================================================
# models/yolo_detector.py
# YOLOv8 object-detection wrapper — CPU execution, Intel i5-1340P safe.
#
# PURPOSE IN THE PIPELINE
# ────────────────────────
# Detects the dominant "region of interest" (ROI) in each frame so the
# SpatiotemporalTransformer can apply a content-aware crop instead of a
# dumb centre-crop.  We reuse the same YOLO instance for every frame to
# avoid repeated model loading overhead.
#
# WHY CPU AND NOT OpenVINO?
# ─────────────────────────
# YOLOv8 ships with native OpenVINO export (`model.export(format='openvino')`)
# but that workflow requires the openvino-dev package and a two-step export.
# For plug-and-play correctness we run the vanilla PyTorch model on CPU.
# If you want the ~3-4× speedup from OpenVINO, export the model once and
# change `self.model` to use `YOLO("yolov8n_openvino_model/")`.
# =============================================================================

import logging
import gc
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)


class YOLODetector:
    """
    Thin wrapper around Ultralytics YOLOv8 for ROI detection.

    Returns bounding boxes as (x1, y1, x2, y2) tuples in pixel coordinates.
    All inference runs on CPU.  The model is loaded once at __init__ time
    and reused across frames (no repeated disk I/O).
    """

    def __init__(self, config):
        self.config = config
        self.device = config.hardware.torch_device  # always 'cpu'
        self.model = self._load_model(config.yolo_model_path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_model(self, weights_path: str):
        """
        Load YOLOv8 from the supplied .pt file.

        We import ultralytics here (not at module level) so that the rest
        of the codebase doesn't hard-depend on it at import time — useful
        for unit-testing individual components in isolation.
        """
        try:
            from ultralytics import YOLO  # pip install ultralytics
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YOLODetector.\n"
                "Install it with:  pip install ultralytics"
            ) from exc

        logger.info(f"Loading YOLO weights from {weights_path} onto '{self.device}'")

        # YOLO() accepts a path string and auto-downloads yolov8n.pt if
        # the file is absent and the name matches a known preset.
        model = YOLO(weights_path)

        # Force CPU — ultralytics respects the .to() call.
        model.to(self.device)

        # Disable gradient computation globally for this model; saves RAM.
        model.model.eval()
        for param in model.model.parameters():
            param.requires_grad_(False)

        logger.info("YOLO model loaded successfully (CPU mode)")
        return model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> List[Tuple[int, int, int, int]]:
        """
        Run inference on a single BGR frame (as returned by cv2.VideoCapture).

        Parameters
        ----------
        frame_bgr       : H×W×3 uint8 NumPy array in BGR colour order.
        conf_threshold  : Minimum detection confidence (0–1).
        iou_threshold   : NMS IoU threshold (0–1).

        Returns
        -------
        List of (x1, y1, x2, y2) integer bounding boxes, sorted descending
        by area (largest ROI first).  Empty list when nothing is detected.
        """
        # ultralytics expects RGB; cv2 gives BGR.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        with torch.no_grad():
            results = self.model.predict(
                source=frame_rgb,
                conf=conf_threshold,
                iou=iou_threshold,
                device=self.device,
                verbose=False,   # silence ultralytics console spam
            )

        boxes: List[Tuple[int, int, int, int]] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                boxes.append((x1, y1, x2, y2))

        # Sort largest area first so the transformer picks the dominant subject.
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

        # Explicit cleanup — on CPU every byte counts.
        del results
        gc.collect()

        return boxes

    def detect_batch(
        self,
        frames_bgr: List[np.ndarray],
        conf_threshold: float = 0.25,
    ) -> List[List[Tuple[int, int, int, int]]]:
        """
        Detect objects in a list of frames in a single forward pass.

        This is more efficient than calling detect() in a loop because
        ultralytics can batch the frames on a single CPU invocation.

        Returns a list-of-lists: one inner list per input frame.
        """
        if not frames_bgr:
            return []

        frames_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]

        with torch.no_grad():
            results = self.model.predict(
                source=frames_rgb,
                conf=conf_threshold,
                device=self.device,
                verbose=False,
            )

        all_boxes: List[List[Tuple[int, int, int, int]]] = []
        for result in results:
            frame_boxes: List[Tuple[int, int, int, int]] = []
            if result.boxes is not None:
                for box in result.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    frame_boxes.append((x1, y1, x2, y2))
                frame_boxes.sort(key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)
            all_boxes.append(frame_boxes)

        del results
        gc.collect()
        return all_boxes
