# =============================================================================
# pipeline.py
# Enterprise Video Remastering Pipeline — Intel i5-1340P / Iris Xe Edition
#
# ┌─────────────────── ARCHITECTURE OVERVIEW ──────────────────────────────┐
# │                                                                         │
# │  Thread 1 (Reader)     → reads frames from disk via cv2, runs YOLO ROI │
# │         ↓ Queue A (raw frames + ROI)                                    │
# │  Thread 2 (Processor)  → inpainting (EAST+variance), YOLO crop, noise  │
# │         ↓ Queue B (processed frames, pairs for RIFE)                   │
# │  Thread 3 (RIFE)       → micro-batched temporal interpolation (2×fps)  │
# │         ↓ Queue C (interpolated frame pairs ready for encoding)         │
# │  Thread 4 (Encoder)    → feeds FFmpeg stdin → hevc_qsv (Intel QSV)    │
# │                                                                         │
# │  Main thread: orchestrates startup, monitors queues, handles cleanup.   │
# │                                                                         │
# │  Queue depths are intentionally small (4 items) so RAM stays bounded.  │
# │  Each stage blocks when its output queue is full — natural back-pressure│
# │  without any additional rate-limiting code.                             │
# └─────────────────────────────────────────────────────────────────────────┘
#
# BUG FIXES from previous version
# ─────────────────────────────────
# [1] MISSING MODELS: YOLODetector, RIFEInterpolator, DemucsSeparator were
#     imported but the files were empty.  Now fully implemented in models/.
#
# [2] FAKE INPAINTING: _get_watermark_mask() used hardcoded percentage regions
#     from config.  Now AdvancedInpainter.process_frame() uses EAST + temporal
#     variance detection dynamically.  No hardcoded coords anywhere.
#
# [3] OOM / RIFE BUFFER: 30-frame buffer sent to RIFE all at once → crash.
#     Now processed in micro-batches of 2 pairs inside RIFEInterpolator.
#
# [4] FAKE ASYNC: ThreadPoolExecutor was declared but cap.read() ran on the
#     main thread.  Now a true 4-stage Producer-Consumer with queue.Queue.
#
# [5] A/V DESYNC: pitch-shift via resample changed audio length.  Now uses
#     librosa / pedalboard (phase-vocoder) in AudioProcessor.
#
# [6] CUDA / cupy / nvenc / cv2.cuda_GpuMat: all removed.
#     Encode → hevc_qsv (Intel QSV via FFmpeg subprocess with pipe).
#     Decode → FFmpeg QSV or cv2 software fallback.
# =============================================================================

import gc
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

from config.settings import PipelineConfig
from core.gpu_manager import GPUManager
from models.yolo_detector import YOLODetector
from models.rife_interpolator import RIFEInterpolator
from models.demucs_separator import DemucsSeparator
from processors.inpainter import AdvancedInpainter
from processors.enhancer import VisualEnhancer
from processors.transformer import SpatiotemporalTransformer
from processors.audio_processor import AudioProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(threadName)-12s] %(levelname)-7s %(message)s",
)
logger = logging.getLogger(__name__)

# Sentinel value placed in queues to signal "no more data"
_SENTINEL = None


# =============================================================================
# VideoAnonymizationPipeline
# =============================================================================

class VideoAnonymizationPipeline:
    """
    Enterprise-grade 4-stage Producer-Consumer video processing pipeline.

    All heavy processing (YOLO, EAST, RIFE, Demucs) runs on CPU.
    FFmpeg with Intel Quick Sync Video (QSV) handles HW-accelerated
    encode/decode.

    Usage
    ─────
    cfg = PipelineConfig()
    pipeline = VideoAnonymizationPipeline(cfg)
    pipeline.process_video("input.mp4", "output.mp4")
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.hw = self.config.hardware
        self.vcfg = self.config.video

        # ── Resource manager ──────────────────────────────────────────
        self.mem = GPUManager()
        self.mem.initialize()

        # ── AI models (loaded once, reused across frames) ─────────────
        logger.info("Loading AI models (this may take 30–60 s on first run)…")

        self.yolo   = YOLODetector(self.config)
        self.rife   = RIFEInterpolator(self.config)
        self.demucs = DemucsSeparator(self.config)

        # ── Frame processors ─────────────────────────────────────────
        self.inpainter   = AdvancedInpainter(self.config)
        self.enhancer    = VisualEnhancer(self.config)
        self.transformer = SpatiotemporalTransformer(
            self.config, self.yolo, self.rife
        )
        self.audio_proc = AudioProcessor(self.config, self.demucs)

        logger.info("Pipeline ready ✓")

    # ──────────────────────────────────────────────────────────────────
    # Public entry points
    # ──────────────────────────────────────────────────────────────────

    def process_video(self, input_path: str, output_path: str) -> str:
        """
        Process a single video file end-to-end.

        Steps
        ─────
        1. Process audio (Demucs + pitch-shift) — runs on main thread
           while video threads warm up (I/O overlap).
        2. Pre-scan N frames to build the static watermark variance mask.
        3. Launch 4 pipeline threads; wait for completion.
        4. Mux processed audio + video via FFmpeg.

        Returns the output_path on success.
        """
        logger.info(f"▶ Processing: {input_path}")
        t_start = time.perf_counter()

        # ── Step 1: Audio (can run concurrently with video warm-up) ───
        logger.info("Step 1/4 — Audio processing")
        audio_thread_exc: list = []
        processed_audio_path: list = [None]

        def _run_audio():
            try:
                processed_audio_path[0] = self.audio_proc.process_audio(input_path)
            except Exception as exc:
                logger.error(f"Audio processing failed: {exc}", exc_info=True)
                audio_thread_exc.append(exc)

        audio_thread = threading.Thread(
            target=_run_audio, name="AudioWorker", daemon=True
        )
        audio_thread.start()

        # ── Step 2: Build static watermark mask ───────────────────────
        logger.info("Step 2/4 — Building static watermark mask")
        self.inpainter.build_static_mask(input_path)

        # ── Step 3: Run 4-stage video pipeline ───────────────────────
        logger.info("Step 3/4 — Video frame processing (4-stage pipeline)")
        temp_video_path = os.path.join(
            self.config.temp_dir, f"_temp_video_{os.getpid()}.mp4"
        )
        self._run_pipeline(input_path, temp_video_path)

        # ── Step 4: Mux audio + video ─────────────────────────────────
        logger.info("Step 4/4 — Muxing audio and video")
        audio_thread.join(timeout=600)   # give audio up to 10 min
        if audio_thread_exc:
            raise audio_thread_exc[0]
        if processed_audio_path[0] is None:
            raise RuntimeError("Audio processing returned no output file.")

        self._mux_audio_video(
            temp_video_path, processed_audio_path[0], output_path
        )

        # ── Cleanup temp files ────────────────────────────────────────
        for p in [temp_video_path, processed_audio_path[0]]:
            try:
                os.unlink(p)
            except OSError:
                pass

        elapsed = time.perf_counter() - t_start
        logger.info(
            f"✓ Done in {elapsed:.1f}s  →  {output_path}  "
            f"(peak RAM: {self.mem.peak_rss_mb:.0f} MB)"
        )
        return output_path

    def process_batch(self, input_dir: str, output_dir: str) -> None:
        """Process all video files in a directory sequentially."""
        os.makedirs(output_dir, exist_ok=True)
        exts = {".mp4", ".avi", ".mov", ".mkv", ".ts", ".flv"}

        files = [
            f for f in os.listdir(input_dir)
            if os.path.splitext(f)[1].lower() in exts
        ]
        logger.info(f"Batch: {len(files)} file(s) in {input_dir}")

        for filename in files:
            inp = os.path.join(input_dir, filename)
            out = os.path.join(output_dir, f"processed_{filename}")
            try:
                self.process_video(inp, out)
            except Exception as exc:
                logger.error(f"Failed to process '{filename}': {exc}", exc_info=True)

    # ──────────────────────────────────────────────────────────────────
    # 4-Stage Pipeline orchestrator
    # ──────────────────────────────────────────────────────────────────

    def _run_pipeline(self, input_path: str, output_path: str) -> None:
        """
        Launch and coordinate the 4 pipeline worker threads.

        Inter-thread communication uses queue.Queue (thread-safe FIFO):
          q_raw    : raw BGR frames from reader
          q_proc   : inpainted + enhanced frames
          q_interp : RIFE-interpolated frame lists
          (encoder reads from q_interp and writes to FFmpeg stdin)

        Each queue has maxsize=4 (from config) so that a slow downstream
        stage naturally back-pressures the fast upstream stages instead of
        accumulating unbounded frame buffers in RAM.
        """
        # Collect video metadata before spawning threads
        meta = self._get_video_meta(input_path)
        if meta is None:
            raise IOError(f"Cannot read video metadata from {input_path}")

        src_w, src_h, src_fps, total_frames = meta
        out_fps = self.vcfg.output_fps   # 60 after 2× RIFE interpolation

        q_depth = self.hw.queue_maxsize   # 4 — bounded to limit RAM

        # ── Inter-stage queues ────────────────────────────────────────
        q_raw    = queue.Queue(maxsize=q_depth)  # (frame_idx, bgr_ndarray)
        q_proc   = queue.Queue(maxsize=q_depth)  # bgr_ndarray
        q_interp = queue.Queue(maxsize=q_depth)  # list[bgr_ndarray] (pair + mid)

        # ── Shared error list (any thread appends on failure) ─────────
        errors: list = []

        # ── Progress bar ─────────────────────────────────────────────
        pbar = tqdm(
            total=total_frames * 2,   # ×2 because RIFE doubles frame count
            desc="Frames out",
            unit="fr",
            dynamic_ncols=True,
        )

        # ── Spawn threads ─────────────────────────────────────────────
        reader_t = threading.Thread(
            target=self._thread_reader,
            args=(input_path, q_raw, errors),
            name="Reader",
            daemon=True,
        )
        processor_t = threading.Thread(
            target=self._thread_processor,
            args=(q_raw, q_proc, errors),
            name="Processor",
            daemon=True,
        )
        rife_t = threading.Thread(
            target=self._thread_rife,
            args=(q_proc, q_interp, errors),
            name="RIFE",
            daemon=True,
        )
        encoder_t = threading.Thread(
            target=self._thread_encoder,
            args=(q_interp, output_path, src_w, src_h, out_fps, pbar, errors),
            name="Encoder",
            daemon=True,
        )

        for t in [reader_t, processor_t, rife_t, encoder_t]:
            t.start()

        # ── Wait for completion ───────────────────────────────────────
        for t in [reader_t, processor_t, rife_t, encoder_t]:
            t.join()

        pbar.close()

        if errors:
            raise RuntimeError(
                f"Pipeline failed with {len(errors)} error(s):\n" +
                "\n".join(str(e) for e in errors)
            )

    # ──────────────────────────────────────────────────────────────────
    # Thread 1 — Reader
    # ──────────────────────────────────────────────────────────────────

    def _thread_reader(
        self,
        input_path: str,
        q_out: queue.Queue,
        errors: list,
    ) -> None:
        """
        Read frames from disk using cv2.VideoCapture (software decode).

        The reader is intentionally simple: it reads one frame at a time
        and places (frame_index, bgr_array) tuples into q_out.  OpenCV's
        internal I/O thread already does read-ahead buffering.

        A _SENTINEL is placed at the end to signal downstream stages that
        input is exhausted.

        NOTE: We do NOT use cv2.cuda_GpuMat.  There is no NVIDIA GPU here.
        """
        logger.info("Reader thread started")
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            err = IOError(f"Cannot open video: {input_path}")
            errors.append(err)
            q_out.put(_SENTINEL)
            return

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Block here if Processor is too slow (back-pressure)
                q_out.put((frame_idx, frame))
                frame_idx += 1

                # Periodic memory log (every ~5 s at 30 fps)
                if frame_idx % 150 == 0:
                    self.mem.log_memory(f"reader@{frame_idx}")

        except Exception as exc:
            logger.error(f"Reader error at frame {frame_idx}: {exc}", exc_info=True)
            errors.append(exc)
        finally:
            cap.release()
            q_out.put(_SENTINEL)
            logger.info(f"Reader done: {frame_idx} frames read")

    # ──────────────────────────────────────────────────────────────────
    # Thread 2 — Processor (inpaint + enhance + transform)
    # ──────────────────────────────────────────────────────────────────

    def _thread_processor(
        self,
        q_in: queue.Queue,
        q_out: queue.Queue,
        errors: list,
    ) -> None:
        """
        Consume raw frames, apply inpainting + enhancement + crop/noise.

        Output: single processed BGR frames in q_out.

        The inpainter uses its dynamically-built EAST mask + static variance
        mask — NO hardcoded watermark region coordinates.
        """
        logger.info("Processor thread started")
        frames_done = 0
        try:
            while True:
                item = q_in.get()
                if item is _SENTINEL:
                    break

                frame_idx, frame_bgr = item

                # ── Inpaint watermarks / hardsubs ─────────────────────
                # generate_mask() internally throttles EAST to every
                # config.inpaint.detection_interval frames.
                frame = self.inpainter.process_frame(frame_bgr)

                # ── Quality enhancement ───────────────────────────────
                frame = self.enhancer.enhance_frame(frame)

                # ── Spatiotemporal anonymisation ──────────────────────
                frame = self.transformer.process_frame(frame, frame_idx)

                q_out.put(frame)
                frames_done += 1

                # Free intermediates
                del frame_bgr
                if frames_done % 30 == 0:
                    self.mem.free_unused()

        except Exception as exc:
            logger.error(f"Processor error: {exc}", exc_info=True)
            errors.append(exc)
        finally:
            q_out.put(_SENTINEL)
            logger.info(f"Processor done: {frames_done} frames processed")

    # ──────────────────────────────────────────────────────────────────
    # Thread 3 — RIFE (temporal frame interpolation)
    # ──────────────────────────────────────────────────────────────────

    def _thread_rife(
        self,
        q_in: queue.Queue,
        q_out: queue.Queue,
        errors: list,
    ) -> None:
        """
        Consume processed frames in pairs and insert one interpolated
        mid-frame between each consecutive pair, doubling the frame rate.

        BUG FIX: the old code accumulated 30 frames then called RIFE with
        all 30 at once (instant OOM).  This thread always holds at most 2
        frames in memory at one time (the previous and current frame).

        Output to q_out: list[np.ndarray] — either [f0, mid, f1] for a
        complete pair or [last_frame] when the sequence ends.
        """
        logger.info("RIFE thread started")
        prev_frame: Optional[np.ndarray] = None
        frames_in = 0
        pairs_done = 0

        try:
            while True:
                curr_frame = q_in.get()
                if curr_frame is _SENTINEL:
                    # Flush the last frame with no successor
                    if prev_frame is not None:
                        q_out.put([prev_frame])
                    break

                frames_in += 1

                if prev_frame is None:
                    # First frame: we need a successor before interpolating
                    prev_frame = curr_frame
                    continue

                # ── Micro-batch: one pair at a time (OOM-safe) ─────────
                # RIFEInterpolator.interpolate_pair() processes exactly 2
                # frames and releases intermediates before returning.
                try:
                    mid_frame = self.rife.interpolate_pair(prev_frame, curr_frame)
                    q_out.put([prev_frame, mid_frame, curr_frame])
                except Exception as rife_exc:
                    logger.warning(
                        f"RIFE failed on pair (frames {frames_in-1},{frames_in}): "
                        f"{rife_exc} — using simple duplicate instead"
                    )
                    # Graceful degradation: duplicate the prev frame instead
                    q_out.put([prev_frame, prev_frame, curr_frame])

                prev_frame = curr_frame
                pairs_done += 1

                if pairs_done % 50 == 0:
                    self.mem.free_unused()

        except Exception as exc:
            logger.error(f"RIFE error: {exc}", exc_info=True)
            errors.append(exc)
        finally:
            q_out.put(_SENTINEL)
            logger.info(
                f"RIFE done: {frames_in} in, {pairs_done} pairs interpolated"
            )

    # ──────────────────────────────────────────────────────────────────
    # Thread 4 — Encoder (Intel QSV via FFmpeg pipe)
    # ──────────────────────────────────────────────────────────────────

    def _thread_encoder(
        self,
        q_in: queue.Queue,
        output_path: str,
        width: int,
        height: int,
        fps: int,
        pbar: tqdm,
        errors: list,
    ) -> None:
        """
        Read frame batches from q_in and feed them to a FFmpeg subprocess
        via stdin.  FFmpeg encodes to HEVC using Intel Quick Sync Video.

        Why FFmpeg pipe instead of cv2.VideoWriter?
        ────────────────────────────────────────────
        cv2.VideoWriter does not support Intel QSV / hevc_qsv.  FFmpeg is
        the only practical way to invoke QSV encoding from Python without
        compiling custom bindings.  We keep the pipe protocol simple:
          • raw BGR frames written to stdin as contiguous uint8 arrays
          • FFmpeg reads them with -f rawvideo -pix_fmt bgr24

        HEVC QSV vs H264 QSV: HEVC gives ~40% better compression at the
        same visual quality, which matters more than decode compatibility
        for a remastering/archival use-case.

        Fallback: if hevc_qsv fails to initialise (e.g. driver not loaded)
        we transparently fall back to libx265 software encoding and log a
        prominent warning.
        """
        logger.info("Encoder thread started")

        ffmpeg_proc = self._start_ffmpeg_encoder(output_path, width, height, fps)
        if ffmpeg_proc is None:
            errors.append(RuntimeError("Failed to start FFmpeg encoder process"))
            # Drain the queue so upstream threads aren't stuck
            while q_in.get() is not _SENTINEL:
                pass
            return

        frames_written = 0
        try:
            while True:
                batch = q_in.get()
                if batch is _SENTINEL:
                    break

                for frame in batch:
                    # Frame must be contiguous BGR uint8 for rawvideo pipe
                    if not frame.flags["C_CONTIGUOUS"]:
                        frame = np.ascontiguousarray(frame)
                    ffmpeg_proc.stdin.write(frame.tobytes())
                    frames_written += 1
                    pbar.update(1)

                del batch

        except BrokenPipeError:
            logger.error("FFmpeg stdin pipe broken — encoder process may have crashed")
            stderr = ffmpeg_proc.stderr.read() if ffmpeg_proc.stderr else b""
            logger.error(f"FFmpeg stderr:\n{stderr.decode(errors='replace')}")
            errors.append(BrokenPipeError("FFmpeg encoder pipe broke"))

        except Exception as exc:
            logger.error(f"Encoder error: {exc}", exc_info=True)
            errors.append(exc)

        finally:
            try:
                ffmpeg_proc.stdin.close()
                ffmpeg_proc.wait(timeout=120)
            except Exception as e:
                logger.warning(f"Error closing FFmpeg: {e}")
                ffmpeg_proc.kill()

            logger.info(f"Encoder done: {frames_written} frames → {output_path}")

    # ──────────────────────────────────────────────────────────────────
    # FFmpeg helpers
    # ──────────────────────────────────────────────────────────────────

    def _build_qsv_encode_cmd(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: int,
        use_qsv: bool = True,
    ) -> list:
        """
        Build the FFmpeg command list for encoding.

        Primary path  : Intel QSV (hevc_qsv) — hardware accelerated
        Fallback path : libx265 — software, always available
        """
        codec = self.hw.ffmpeg_encode_codec if use_qsv else self.hw.ffmpeg_sw_encode_codec

        cmd = [
            "ffmpeg", "-y",
            # ── Input: raw BGR frames from stdin ──────────────────────
            "-f",        "rawvideo",
            "-pix_fmt",  "bgr24",
            "-s",        f"{width}x{height}",
            "-r",        str(fps),
            "-i",        "pipe:0",           # read from stdin
        ]

        if use_qsv:
            # Tell FFmpeg to use the QSV hardware device
            cmd += ["-init_hw_device", "qsv=hw", "-filter_hw_device", "hw"]
            cmd += [
                "-vf",     "hwupload=extra_hw_frames=64,format=qsv",  # upload to QSV
                "-c:v",    "hevc_qsv",
                "-global_quality", str(self.vcfg.qsv_global_quality),
                "-preset", self.vcfg.qsv_preset,
                "-b:v",    self.vcfg.bitrate,
                "-maxrate", self.vcfg.maxrate,
                "-bufsize", self.vcfg.bufsize,
            ]
        else:
            cmd += [
                "-c:v",    "libx265",
                "-crf",    "22",
                "-preset", "fast",
                "-b:v",    self.vcfg.bitrate,
            ]

        cmd += [
            "-pix_fmt", self.vcfg.output_pixel_format,
            "-movflags", "+faststart",       # web-playback optimisation
            output_path,
        ]

        return cmd

    def _start_ffmpeg_encoder(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: int,
    ) -> Optional[subprocess.Popen]:
        """
        Start the FFmpeg encoder process.  Tries QSV first; falls back to
        software libx265 if QSV initialisation fails.
        """
        for use_qsv in (True, False):
            cmd = self._build_qsv_encode_cmd(output_path, width, height, fps, use_qsv)
            codec_label = "hevc_qsv" if use_qsv else "libx265 (SW fallback)"
            logger.info(f"Starting FFmpeg encoder ({codec_label})…")
            logger.debug(f"FFmpeg cmd: {' '.join(cmd)}")

            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )

                # Give FFmpeg 3 s to fail on initialisation (e.g. no QSV driver)
                time.sleep(3)
                if proc.poll() is not None:
                    stderr = proc.stderr.read().decode(errors="replace")
                    if use_qsv:
                        logger.warning(
                            f"hevc_qsv failed to init:\n{stderr}\n"
                            "→ Falling back to libx265 (software encoding)"
                        )
                        continue
                    else:
                        logger.error(f"libx265 fallback also failed:\n{stderr}")
                        return None

                logger.info(f"FFmpeg encoder running (PID {proc.pid}) with {codec_label}")
                return proc

            except FileNotFoundError:
                logger.error("FFmpeg not found in PATH! Install it and try again.")
                return None

        return None

    def _mux_audio_video(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
    ) -> None:
        """
        Combine the processed (silent) video with the processed audio track
        using FFmpeg stream copy — no re-encode needed.

        The -shortest flag is NOT used here.  Instead we rely on the fact
        that the audio duration should match the source within milliseconds
        (guaranteed by AudioProcessor's time-preserving pitch shift).
        """
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,            # processed video (no audio)
            "-i", audio_path,            # processed audio WAV
            "-c:v", "copy",              # stream-copy video — no re-encode
            "-c:a", self.config.audio.output_codec,
            "-b:a", self.config.audio.output_bitrate,
            "-movflags", "+faststart",
            output_path,
        ]

        logger.info(f"Muxing: {video_path} + {audio_path} → {output_path}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg mux failed (exit {result.returncode}):\n{result.stderr}"
            )
        logger.info("Mux complete ✓")

    # ──────────────────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _get_video_meta(path: str):
        """
        Return (width, height, fps, total_frames) or None on failure.
        """
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        n   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return w, h, fps, n

    def cleanup(self) -> None:
        """
        Release model objects and call GC.  Call when the pipeline
        object goes out of scope or in a finally block.
        """
        logger.info("Cleaning up pipeline resources…")
        del self.yolo, self.rife, self.demucs
        self.mem.free_unused()
        logger.info("Cleanup complete")


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AI Video Remastering Pipeline")
    parser.add_argument("input",  help="Input video file or directory")
    parser.add_argument("output", help="Output video file or directory")
    parser.add_argument("--validate", action="store_true",
                        help="Run config validation checks before processing")
    args = parser.parse_args()

    cfg = PipelineConfig()

    if args.validate:
        cfg.validate()   # Raises EnvironmentError with actionable messages if broken
        print("✓ Config validation passed")

    pipeline = VideoAnonymizationPipeline(cfg)

    try:
        if os.path.isdir(args.input):
            pipeline.process_batch(args.input, args.output)
        else:
            pipeline.process_video(args.input, args.output)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        sys.exit(1)
    except Exception as exc:
        logger.error(f"Fatal error: {exc}", exc_info=True)
        sys.exit(1)
    finally:
        pipeline.cleanup()
