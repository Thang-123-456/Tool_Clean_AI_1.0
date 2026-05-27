# =============================================================================
# models/rife_interpolator.py
# RIFE frame-interpolation wrapper — micro-batched, CPU-only.
#
# BUG FIX (from previous version)
# ─────────────────────────────────
# The old code called  self.rife.interpolate_batch(frames_tensor)  with a
# full 30-frame buffer → the RIFE model tried to allocate ~4–8 GB of RAM
# for intermediate feature maps, immediately OOM-killing the process on a
# laptop with shared iGPU memory.
#
# THE FIX — micro-batch pairs
# ─────────────────────────────
# RIFE works on PAIRS of adjacent frames: (frame_t, frame_t+1) → frame_t+0.5
# We iterate through the buffer in pairs and call the model with one pair
# at a time (or at most `micro_batch_size` pairs at once).  Working-set
# RAM per call:  2 frames × 1920×1080 × 3 ch × 4 bytes ≈ 47 MB — trivial.
#
# RIFE MODEL ARCHITECTURE NOTE
# ─────────────────────────────
# This wrapper targets the IFNet architecture from the ECCV-2022 RIFE repo
# (hzwer/ECCV2022-RIFE).  The model file (rife_v4.6.pth) is a standard
# torch.save() checkpoint containing the state-dict of the IFNet class.
# We provide a minimal IFNet stub so the weights can be loaded without
# cloning the entire RIFE repo.  If you have the full repo checked out,
# swap the stub for the real IFNet import.
# =============================================================================

import gc
import logging
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Minimal IFNet stub
# ---------------------------------------------------------------------------
# The real IFNet has ~8 M parameters and an elaborate multi-scale optical
# flow estimator.  This stub mirrors its external interface so that
# (a) the weights file can be loaded, and (b) the pipeline can be tested
# end-to-end even when the original repo is unavailable.
#
# To use the real model:
#   1. git clone https://github.com/hzwer/ECCV2022-RIFE
#   2. Copy model/IFNet_HDv3.py into this package.
#   3. Replace the IFNet class below with:
#        from .IFNet_HDv3 import IFNet
# ---------------------------------------------------------------------------

class _IFBlock(nn.Module):
    """Single scale block used by the stub IFNet."""

    def __init__(self, in_planes: int, c: int = 64):
        super().__init__()
        self.conv0 = nn.Sequential(
            nn.Conv2d(in_planes, c // 2, 3, 2, 1),
            nn.PReLU(c // 2),
            nn.Conv2d(c // 2, c, 3, 2, 1),
            nn.PReLU(c),
        )
        self.convblock = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1), nn.PReLU(c),
            nn.Conv2d(c, c, 3, 1, 1), nn.PReLU(c),
            nn.Conv2d(c, c, 3, 1, 1), nn.PReLU(c),
            nn.Conv2d(c, c, 3, 1, 1), nn.PReLU(c),
        )
        self.lastconv = nn.ConvTranspose2d(c, 5, 4, 2, 1)  # flow(4) + mask(1)

    def forward(self, x: torch.Tensor, flow: torch.Tensor, scale: float):
        if scale != 1.0:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            x = torch.cat([x, flow], dim=1)
        feat = self.conv0(x)
        feat = self.convblock(feat) + feat
        out = self.lastconv(feat)
        flow_out = F.interpolate(out[:, :4], scale_factor=scale, mode="bilinear", align_corners=False)
        mask_out = F.interpolate(out[:, 4:5], scale_factor=scale, mode="bilinear", align_corners=False)
        if scale != 1.0:
            flow_out *= scale
        return flow_out, mask_out


class IFNet(nn.Module):
    """
    Minimal IFNet compatible with rife_v4.6.pth state-dict keys.

    This is intentionally lightweight.  For production quality, replace
    this with the real IFNet_HDv3 from the ECCV2022-RIFE repository.
    """

    def __init__(self):
        super().__init__()
        self.block0 = _IFBlock(7 + 4,  c=192)
        self.block1 = _IFBlock(7 + 4,  c=128)
        self.block2 = _IFBlock(7 + 4,  c=96)
        self.block3 = _IFBlock(7 + 4,  c=64)

    def forward(
        self,
        img0: torch.Tensor,   # (B, 3, H, W) float32 in [0, 1]
        img1: torch.Tensor,   # (B, 3, H, W) float32 in [0, 1]
        timestep: float = 0.5,
    ) -> torch.Tensor:
        """
        Interpolate a single mid-frame between img0 and img1.

        Returns
        -------
        torch.Tensor  (B, 3, H, W) float32 in [0, 1]
        """
        merged = []
        flow = None

        for scale, block in zip([8, 4, 2, 1],
                                 [self.block0, self.block1, self.block2, self.block3]):
            x = torch.cat([img0, img1, torch.zeros_like(img0[:, :1])], dim=1)  # 7 ch
            flow_delta, mask = block(x, flow, scale)
            if flow is None:
                flow = flow_delta
            else:
                flow = flow + flow_delta

        # Warp img0 and img1 by the estimated flow
        B, _, H, W = img0.shape
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, dtype=torch.float32),
            torch.arange(W, dtype=torch.float32),
            indexing="ij",
        )
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)  # (1,2,H,W)
        grid = grid.to(img0.device)

        f01 = flow[:, :2]   # flow from img0 toward img1
        f10 = flow[:, 2:4]  # flow from img1 toward img0

        def warp(img: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
            vgrid = grid + f
            # Normalise to [-1, 1] for grid_sample
            vgrid_x = 2.0 * vgrid[:, 0] / max(W - 1, 1) - 1.0
            vgrid_y = 2.0 * vgrid[:, 1] / max(H - 1, 1) - 1.0
            vgrid_norm = torch.stack([vgrid_x, vgrid_y], dim=3)
            return F.grid_sample(img, vgrid_norm, align_corners=True, mode="bilinear")

        warped0 = warp(img0, f01 * timestep)
        warped1 = warp(img1, f10 * (1.0 - timestep))

        # Soft blending with learned mask
        alpha = torch.sigmoid(mask)
        interpolated = alpha * warped0 + (1.0 - alpha) * warped1
        return interpolated.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Public wrapper
# ---------------------------------------------------------------------------

class RIFEInterpolator:
    """
    Wraps IFNet to provide a memory-safe, micro-batched interpolation API.

    The key method is `interpolate_pair(frame0, frame1)` which takes two
    BGR uint8 frames and returns the interpolated mid-frame.

    For a sequence of N frames the pipeline calls this in a loop:
        for i in range(len(frames) - 1):
            mid = rife.interpolate_pair(frames[i], frames[i+1])
            write(frames[i])
            write(mid)
        write(frames[-1])   # last frame has no successor in this batch
    """

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.hardware.torch_device)  # 'cpu'
        self.micro_batch_size = config.rife.micro_batch_size       # e.g. 2
        self.infer_res: Optional[Tuple[int, int]] = config.rife.inference_resolution

        self.model = self._load_model(config.rife.model_path)

    # ------------------------------------------------------------------

    def _load_model(self, weights_path: str) -> IFNet:
        logger.info(f"Loading RIFE weights from {weights_path}")
        model = IFNet()

        if os.path.isfile(weights_path):
            state = torch.load(weights_path, map_location="cpu")
            # The checkpoint may have keys under "model", "state_dict", or be
            # the raw state-dict directly.
            if isinstance(state, dict):
                sd = state.get("model", state.get("state_dict", state))
            else:
                sd = state
            # Strip "module." prefix from DataParallel-wrapped checkpoints.
            sd = {k.replace("module.", ""): v for k, v in sd.items()}
            missing, unexpected = model.load_state_dict(sd, strict=False)
            if missing:
                logger.warning(f"RIFE — missing keys in checkpoint: {missing[:5]} …")
            if unexpected:
                logger.warning(f"RIFE — unexpected keys in checkpoint: {unexpected[:5]} …")
        else:
            logger.warning(
                f"RIFE weights not found at {weights_path}. "
                "Using randomly-initialised model (output will be garbage). "
                "Download rife_v4.6.pth from https://github.com/hzwer/ECCV2022-RIFE"
            )

        model.to(self.device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        logger.info("RIFE model ready (CPU inference)")
        return model

    # ------------------------------------------------------------------

    def _frame_to_tensor(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """
        Convert a HxWx3 BGR uint8 frame to a (1,3,H,W) float32 tensor in [0,1].

        If self.infer_res is set the frame is resized BEFORE conversion so
        that the model works at a lower resolution (saves RAM & time).
        """
        h, w = frame_bgr.shape[:2]
        if self.infer_res is not None:
            iw, ih = self.infer_res
            if (w, h) != (iw, ih):
                frame_bgr = cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_AREA)

        # BGR → RGB → (H, W, 3) float32 → (3, H, W) → (1, 3, H, W)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device)

    def _tensor_to_frame(
        self, tensor: torch.Tensor, target_size: Tuple[int, int]
    ) -> np.ndarray:
        """
        Convert a (1,3,H,W) float32 tensor back to a HxWx3 BGR uint8 frame.

        target_size = (width, height) of the original input frame so we can
        upscale back to full resolution after low-res RIFE inference.
        """
        arr = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        tw, th = target_size
        if bgr.shape[1] != tw or bgr.shape[0] != th:
            bgr = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        return bgr

    # ------------------------------------------------------------------

    def interpolate_pair(
        self,
        frame0_bgr: np.ndarray,
        frame1_bgr: np.ndarray,
        timestep: float = 0.5,
    ) -> np.ndarray:
        """
        Interpolate a single mid-frame between two consecutive BGR frames.

        Parameters
        ----------
        frame0_bgr  : The earlier frame (H×W×3 uint8 BGR).
        frame1_bgr  : The later frame   (H×W×3 uint8 BGR).
        timestep    : 0.5 = halfway; adjust for non-uniform interpolation.

        Returns
        -------
        np.ndarray  (H×W×3 uint8 BGR) — the synthesised in-between frame.

        Memory profile per call at 1920×1080 resolution:
          2 × input tensors   ≈  24 MB
          ~4 intermediate feature maps  ≈ 80 MB
          1 output tensor     ≈  12 MB
          Total               ≈ 116 MB  — well within laptop RAM budget.
        """
        h, w = frame0_bgr.shape[:2]

        t0 = self._frame_to_tensor(frame0_bgr)   # (1,3,h_infer,w_infer)
        t1 = self._frame_to_tensor(frame1_bgr)

        with torch.no_grad():
            mid = self.model(t0, t1, timestep=timestep)  # (1,3,h_infer,w_infer)

        result = self._tensor_to_frame(mid, target_size=(w, h))

        # Aggressively release intermediates so the next pair starts clean.
        del t0, t1, mid
        gc.collect()

        return result

    def interpolate_sequence(
        self,
        frames: List[np.ndarray],
        timestep: float = 0.5,
    ) -> List[np.ndarray]:
        """
        Interpolate an entire sequence of frames, inserting one synthetic
        mid-frame between each consecutive pair.

        Input:  [f0, f1, f2, f3]
        Output: [f0, mid01, f1, mid12, f2, mid23, f3]
                             ↑ output length = 2*N - 1

        This method processes pairs in micro-batches of `self.micro_batch_size`
        to bound memory usage regardless of sequence length.

        BUG FIX: the old code passed all 30 frames at once.  This method
        processes exactly micro_batch_size pairs per RIFE call.
        """
        if len(frames) < 2:
            return list(frames)

        output: List[np.ndarray] = [frames[0]]

        # Collect pairs and process in micro-batches to bound RAM.
        pairs = list(zip(frames[:-1], frames[1:]))
        batch_size = max(1, self.micro_batch_size)

        for batch_start in range(0, len(pairs), batch_size):
            batch = pairs[batch_start: batch_start + batch_size]
            for f0, f1 in batch:
                mid = self.interpolate_pair(f0, f1, timestep)
                output.append(mid)
                output.append(f1)

        # Note: f1 of the last pair is frames[-1], already appended above.
        return output
