# =============================================================================
# models/demucs_separator.py
# Demucs audio source-separation wrapper — CPU-only, Intel i5-1340P safe.
#
# Demucs (Facebook Research) separates a stereo mix into individual stems:
# vocals, drums, bass, other.  The separated vocals are then pitch-shifted
# in audio_processor.py to slightly alter the speaker timbre.
#
# MEMORY STRATEGY
# ───────────────
# htdemucs processes audio in overlapping chunks internally.  On CPU a
# typical 3-minute stereo track at 44.1 kHz uses ~2–3 GB of RAM during
# the forward pass.  We set CHUNK_LEN to 10 seconds and call Demucs in
# segment mode to cap peak RAM.  This trades a small quality penalty at
# segment boundaries for safe operation on a shared-memory laptop.
# =============================================================================

import gc
import logging
import os
import tempfile
from typing import Dict, Optional

import numpy as np
import torch
import torchaudio

logger = logging.getLogger(__name__)

# Demucs segment length in seconds.  Shorter = less RAM, slightly lower
# quality near segment boundaries.  10 s is a safe value on 8 GB RAM.
_SEGMENT_LEN_S: int = 10


class DemucsSeparator:
    """
    Wraps the Demucs htdemucs model for 4-stem source separation.

    Usage
    -----
    sep = DemucsSeparator(config)
    stems = sep.separate(waveform, sample_rate)
    # stems['vocals'] → torch.Tensor (2, N) float32
    """

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.hardware.torch_device)  # 'cpu'
        self.model_name = config.audio.demucs_model_name          # 'htdemucs'
        self.model: Optional[object] = None
        self._load_model()

    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """
        Load the Demucs model via the demucs package (pip install demucs).

        We defer the import so the rest of the codebase can be imported
        even if demucs is not installed.
        """
        try:
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
        except ImportError as exc:
            raise ImportError(
                "demucs is required for DemucsSeparator.\n"
                "Install it with:  pip install demucs"
            ) from exc

        logger.info(f"Loading Demucs model '{self.model_name}' (this may download weights ~300 MB)")
        # get_model downloads & caches the pretrained checkpoint automatically.
        self.model = get_model(self.model_name)
        self.model.to(self.device)
        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad_(False)

        logger.info(f"Demucs '{self.model_name}' ready on {self.device}")

    # ------------------------------------------------------------------

    def separate(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Separate a stereo waveform into stems.

        Parameters
        ----------
        waveform    : (channels, samples) float32 tensor.  If mono
                      (1, samples) it is duplicated to stereo.
        sample_rate : Source sample rate.  Demucs expects 44100 Hz;
                      we resample automatically if needed.

        Returns
        -------
        dict mapping stem name → (2, samples) float32 tensor.
        Keys: 'vocals', 'drums', 'bass', 'other'
        """
        from demucs.apply import apply_model

        # ---- Ensure stereo ----
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0).repeat(2, 1)
        elif waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)

        # ---- Resample to Demucs native rate (44100 Hz) ----
        target_sr = 44100
        if sample_rate != target_sr:
            logger.debug(f"Resampling audio {sample_rate} Hz → {target_sr} Hz")
            waveform = torchaudio.functional.resample(waveform, sample_rate, target_sr)

        # apply_model expects (batch, channels, samples); add batch dim.
        waveform_batch = waveform.unsqueeze(0)   # (1, 2, N)
        waveform_batch = waveform_batch.to(self.device)

        logger.info("Running Demucs source separation (CPU; this takes a moment)…")

        with torch.no_grad():
            # segment= caps RAM; overlap= softens boundary artefacts.
            raw = apply_model(
                self.model,
                waveform_batch,
                segment=_SEGMENT_LEN_S,
                overlap=0.25,         # 25 % overlap to smooth segment edges
                device=self.device,
                progress=False,
            )
        # raw shape: (batch=1, stems, channels, samples)

        stem_names = self.model.sources   # e.g. ['drums', 'bass', 'other', 'vocals']
        stems: Dict[str, torch.Tensor] = {}
        for idx, name in enumerate(stem_names):
            stems[name] = raw[0, idx].cpu()   # (2, samples)

        del raw, waveform_batch
        gc.collect()

        logger.info("Source separation complete")
        return stems

    # ------------------------------------------------------------------

    def separate_file(self, audio_path: str) -> Dict[str, torch.Tensor]:
        """
        Convenience wrapper: load a WAV file then separate.

        Returns the same dict as separate().
        """
        waveform, sr = torchaudio.load(audio_path)
        return self.separate(waveform, sr)
