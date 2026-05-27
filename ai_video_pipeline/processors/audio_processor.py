# =============================================================================
# processors/audio_processor.py
# Duration-preserving audio camouflage pipeline.
#
# A/V DESYNC BUG FIX (previous version)
# ──────────────────────────────────────
# The old code used this approach to pitch-shift:
#   1. Resample waveform from 44100 → new_rate  (changes number of samples)
#   2. Resample back to 44100
#
# Resampling changes the NUMBER OF SAMPLES, so a 1-second clip at 44100 Hz
# resampled to 46000 Hz and then back produces a waveform with more or fewer
# samples than the original.  After muxing, the audio track is a DIFFERENT
# LENGTH than the video track → severe A/V desync.
#
# THE CORRECT FIX — time-preserving pitch shift
# ──────────────────────────────────────────────
# Use librosa.effects.pitch_shift (or pedalboard.PitchShift).  These use a
# phase-vocoder internally which modifies pitch WITHOUT altering the number
# of samples.  The output waveform is EXACTLY the same length as the input
# (within rounding to the nearest sample).
#
# We apply pitch-shifting ONLY to the vocals stem so the choir of digital
# voices sounds slightly different from the original without affecting the
# musical timing of instruments.
#
# DEPENDENCY NOTE
# ───────────────
# librosa  → pip install librosa   (uses SoundFile, resampy, scipy under the hood)
# pedalboard (alternative) → pip install pedalboard  (faster on CPU)
# =============================================================================

import gc
import logging
import os
import subprocess
import tempfile
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torchaudio

logger = logging.getLogger(__name__)


class AudioProcessor:
    """
    Full audio processing chain:

    extract → separate stems (Demucs) → pitch-shift vocals (time-preserving)
    → mix stems → add ambient noise → export WAV
    """

    def __init__(self, config, demucs_separator):
        self.config = config
        self.demucs = demucs_separator

    # ──────────────────────────────────────────────────────────────────
    # Step 1 — Extract raw audio from the source video
    # ──────────────────────────────────────────────────────────────────

    def extract_audio(self, video_path: str) -> Tuple[torch.Tensor, int]:
        """
        Extract the audio track from a video file using FFmpeg.

        Returns
        -------
        waveform    : (channels, samples) float32 tensor
        sample_rate : int (always 44100 — re-sampled by FFmpeg)
        """
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(tmp_fd)

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",                    # strip video
            "-acodec", "pcm_s16le",   # uncompressed PCM for lossless extraction
            "-ar", "44100",           # normalise to 44.1 kHz
            "-ac", "2",               # stereo
            tmp_path,
        ]

        result = subprocess.run(
            cmd, capture_output=True, text=True
        )
        if result.returncode != 0:
            os.unlink(tmp_path)
            raise RuntimeError(
                f"FFmpeg audio extraction failed:\n{result.stderr}"
            )

        waveform, sample_rate = torchaudio.load(tmp_path)   # (C, N)
        os.unlink(tmp_path)

        logger.info(
            f"Extracted audio: {waveform.shape[1] / sample_rate:.2f}s, "
            f"{waveform.shape[0]} ch, {sample_rate} Hz"
        )
        return waveform, sample_rate

    # ──────────────────────────────────────────────────────────────────
    # Step 2 — Pitch shift (TIME-PRESERVING)
    # ──────────────────────────────────────────────────────────────────

    def pitch_shift_preserve_duration(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        semitones: float,
    ) -> torch.Tensor:
        """
        Shift pitch by `semitones` WITHOUT changing the waveform length.

        Strategy
        ────────
        We try two backends in order:
          1. pedalboard.PitchShift  — fastest on CPU, installed optionally
          2. librosa.effects.pitch_shift — robust fallback (always available
             with `pip install librosa`)

        Both backends operate in the time domain using a phase vocoder, so
        the output sample count equals the input sample count exactly.

        Parameters
        ----------
        waveform    : (channels, samples) float32 tensor
        sample_rate : source sample rate
        semitones   : signed float, e.g. -0.5 lowers pitch by half a semitone

        Returns
        -------
        torch.Tensor  same shape as input, same duration
        """
        if abs(semitones) < 0.01:
            # Nothing to do — avoid unnecessary compute
            return waveform

        original_samples = waveform.shape[-1]

        channels = waveform.numpy()   # (C, N)
        out_channels = []

        # ── Backend 1: pedalboard (optional, faster) ─────────────────
        try:
            from pedalboard import Pedalboard, PitchShift  # pip install pedalboard

            board = Pedalboard([PitchShift(semitones=semitones)])
            for ch in channels:
                shifted = board(ch, sample_rate)
                out_channels.append(shifted)

            logger.debug(f"Pitch-shifted {semitones:+.2f} st via pedalboard")
            result = torch.from_numpy(np.stack(out_channels, axis=0))

        # ── Backend 2: librosa (always available) ─────────────────────
        except ImportError:
            try:
                import librosa  # pip install librosa

                for ch in channels:
                    # librosa.effects.pitch_shift returns array of same length
                    shifted = librosa.effects.pitch_shift(
                        ch.astype(np.float32),
                        sr=sample_rate,
                        n_steps=semitones,
                        res_type="kaiser_fast",   # fast resampling kernel
                    )
                    out_channels.append(shifted)

                logger.debug(f"Pitch-shifted {semitones:+.2f} st via librosa")
                result = torch.from_numpy(np.stack(out_channels, axis=0))

            except ImportError as exc:
                raise ImportError(
                    "Time-preserving pitch shift requires either:\n"
                    "  pip install pedalboard    (recommended)\n"
                    "  pip install librosa       (fallback)\n"
                    "Neither is installed."
                ) from exc

        # ── Safety: enforce exact sample count ────────────────────────
        # Phase vocoders may produce off-by-one sample counts.  We trim
        # or zero-pad to guarantee the audio length is bit-exact.
        current_samples = result.shape[-1]
        if current_samples > original_samples:
            result = result[:, :original_samples]
        elif current_samples < original_samples:
            pad = original_samples - current_samples
            result = torch.nn.functional.pad(result, (0, pad))

        assert result.shape[-1] == original_samples, (
            f"Pitch-shift output length mismatch: "
            f"{result.shape[-1]} != {original_samples}"
        )

        return result.float()

    # ──────────────────────────────────────────────────────────────────
    # Step 3 — Ambient noise injection
    # ──────────────────────────────────────────────────────────────────

    def add_ambient_noise(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        noise_level: float = 0.001,
    ) -> torch.Tensor:
        """
        Add very quiet brown noise (1/f² spectrum) to mask fingerprinting.

        The noise level is intentionally below the perceptual threshold
        (~1/1000 of full scale) so it is inaudible on normal playback.
        """
        # White noise → cumulative sum → 1/f² (brown/red noise)
        white = torch.randn_like(waveform)
        brown = torch.cumsum(white, dim=-1)

        # Normalise so the noise amplitude is consistent regardless of length
        brown = brown / (brown.abs().max() + 1e-8)

        # Low-pass at 400 Hz to make it sound like room tone, not hiss
        try:
            brown_lp = torchaudio.functional.lowpass_biquad(
                brown, sample_rate=sample_rate, cutoff_freq=400.0, Q=0.7
            )
        except Exception:
            # torchaudio version differences — fall back to raw brown noise
            brown_lp = brown

        mixed = waveform + brown_lp * noise_level

        # Re-normalise to prevent clipping; use soft-clip (tanh) rather
        # than hard-clip so we don't introduce harsh distortion.
        peak = mixed.abs().max()
        if peak > 0.99:
            mixed = torch.tanh(mixed / peak) * 0.99

        return mixed

    # ──────────────────────────────────────────────────────────────────
    # Step 4 — Stem mixdown
    # ──────────────────────────────────────────────────────────────────

    def mix_stems(
        self,
        stems: Dict[str, torch.Tensor],
        stem_gains: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        """
        Recombine separated stems into a single stereo mix.

        Parameters
        ----------
        stems       : dict from DemucsSeparator.separate()
        stem_gains  : optional per-stem gain factors (default from config)

        Returns
        -------
        torch.Tensor  (2, N) float32 — stereo mix
        """
        gains = stem_gains or self.config.audio.stem_gains
        mix = None
        for name, wav in stems.items():
            g = gains.get(name, 1.0)
            weighted = wav * g
            mix = weighted if mix is None else mix + weighted
        if mix is None:
            raise ValueError("stems dict is empty — nothing to mix")
        return mix

    # ──────────────────────────────────────────────────────────────────
    # Top-level entry point
    # ──────────────────────────────────────────────────────────────────

    def process_audio(self, video_path: str) -> str:
        """
        Run the full audio processing pipeline.

        Steps
        ─────
        1. Extract raw audio from video (FFmpeg).
        2. Separate into 4 stems (Demucs on CPU).
        3. Pitch-shift the vocals stem by a random amount in
           config.audio.pitch_shift_semitones range — DURATION PRESERVED.
        4. Re-mix all stems with per-stem gain adjustments.
        5. Add subtle brown-noise layer.
        6. Save to a temporary WAV file and return its path.

        The caller (pipeline.py) is responsible for deleting the temp file.

        Returns
        -------
        str  — absolute path to the processed WAV file.
        """
        logger.info(f"Audio processing started for: {video_path}")

        # 1 ── Extract ────────────────────────────────────────────────
        waveform, sr = self.extract_audio(video_path)
        original_duration_s = waveform.shape[-1] / sr

        # 2 ── Separate stems ─────────────────────────────────────────
        stems = self.demucs.separate(waveform, sr)
        del waveform        # free RAM now — we have stems
        gc.collect()

        # 3 ── Pitch-shift vocals (time-preserving) ───────────────────
        import random
        lo, hi = self.config.audio.pitch_shift_semitones
        semitones = random.uniform(lo, hi)
        logger.info(f"Pitch-shifting vocals by {semitones:+.3f} semitones")

        if "vocals" in stems:
            stems["vocals"] = self.pitch_shift_preserve_duration(
                stems["vocals"], sr, semitones
            )

        # 4 ── Mix stems ──────────────────────────────────────────────
        mix = self.mix_stems(stems)
        del stems
        gc.collect()

        # 5 ── Ambient noise ──────────────────────────────────────────
        mix = self.add_ambient_noise(mix, sr, noise_level=0.001)

        # ── Duration sanity check ─────────────────────────────────────
        processed_duration_s = mix.shape[-1] / sr
        drift_ms = abs(processed_duration_s - original_duration_s) * 1000
        if drift_ms > 10:
            logger.error(
                f"CRITICAL: Audio duration drifted by {drift_ms:.1f} ms! "
                f"Original={original_duration_s:.4f}s, "
                f"Processed={processed_duration_s:.4f}s. "
                "A/V desync likely. Check pitch-shift implementation."
            )
        else:
            logger.info(f"Duration drift: {drift_ms:.2f} ms — within tolerance ✓")

        # 6 ── Save to temp WAV ────────────────────────────────────────
        tmp_fd, tmp_path = tempfile.mkstemp(suffix="_audio_processed.wav")
        os.close(tmp_fd)

        torchaudio.save(tmp_path, mix, sr)
        logger.info(
            f"Processed audio saved: {tmp_path}  "
            f"({processed_duration_s:.2f}s, drift {drift_ms:.2f} ms)"
        )
        return tmp_path
