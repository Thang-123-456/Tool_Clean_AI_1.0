#!/usr/bin/env bash
# =============================================================================
# setup.sh — One-shot environment setup for the Video Remastering Pipeline
#            Targets Ubuntu 22.04 / 24.04 on Intel i5-1340P (Iris Xe)
# =============================================================================
set -e

echo "=== Step 1: System packages ==="
sudo apt-get update -q
sudo apt-get install -y \
    ffmpeg \
    intel-media-va-driver-non-free \
    vainfo \
    libva-drm2 \
    libmfx1 \
    libvpl2 \
    python3-pip \
    python3-venv

echo ""
echo "=== Step 2: Verify Intel QSV / VA-API ==="
vainfo 2>&1 | grep -E "H264|HEVC|VP9" || true
echo ""
echo "Verifying FFmpeg has QSV support:"
ffmpeg -hide_banner -encoders 2>/dev/null | grep qsv || {
    echo "⚠ FFmpeg does not have QSV support compiled in."
    echo "  Install from https://launchpad.net/~savoury1/+archive/ubuntu/ffmpeg6"
    echo "  or compile FFmpeg with --enable-libmfx / --enable-qsv"
    echo "  Pipeline will fall back to libx265 software encoding."
}

echo ""
echo "=== Step 3: Python virtual environment ==="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel

echo ""
echo "=== Step 4: CPU-only PyTorch ==="
pip install torch torchaudio torchvision \
    --index-url https://download.pytorch.org/whl/cpu

echo ""
echo "=== Step 5: Remaining requirements ==="
pip install -r requirements.txt

echo ""
echo "=== Step 6: Download YOLO weights ==="
python3 -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')   # auto-downloads ~6 MB
import shutil, os
dest = 'models/weights/yolov8n.pt'
os.makedirs('models/weights', exist_ok=True)
if not os.path.exists(dest):
    import glob
    src = glob.glob(os.path.expanduser('~/.config/Ultralytics/yolov8n.pt'))
    if src:
        shutil.copy(src[0], dest)
print('YOLO weights ready.')
"

echo ""
echo "=== Step 7: Remind user about remaining manual downloads ==="
cat <<'MSG'
─────────────────────────────────────────────────────────────────────────────
Manual downloads still required:

[1] EAST text detector (for hardsub removal):
      wget https://github.com/oyyd/frozen_east_text_detection.pb/raw/master/frozen_east_text_detection.pb \
           -O models/weights/frozen_east_text_detection.pb

[2] RIFE v4.6 weights (for 2× frame interpolation):
      Download rife_v4.6.pth from https://github.com/hzwer/ECCV2022-RIFE/releases
      Place it at: models/weights/rife_v4.6.pth

After downloads, verify your setup with:
      python pipeline.py --validate input.mp4 output.mp4

─────────────────────────────────────────────────────────────────────────────
MSG

echo "Setup complete ✓"
