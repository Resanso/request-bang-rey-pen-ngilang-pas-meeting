#!/bin/bash
# Instalasi sekali: cek Python, buat .venv, pasang library, pastikan file model ada.
set -e
cd "$(dirname "$0")"

if [ "$(uname -s)" != "Darwin" ]; then
  echo "[!] Proyek ini dibuat untuk macOS."; exit 1
fi
if [ "$(uname -m)" != "arm64" ]; then
  echo "[!] Butuh Mac Apple Silicon (M1/M2/M3/M4). Mac Intel tidak didukung oleh MediaPipe versi ini."
  exit 1
fi

# Cari Python >= 3.11 (bisa dipaksa: PYTHON=/path/ke/python3 ./setup.sh)
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.12 python3.11 python3.13 python3 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      PY="$c"; break
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "[!] Python 3.11+ tidak ditemukan."
  echo "    Pasang Homebrew (https://brew.sh) lalu jalankan:  brew install python@3.12"
  echo "    Setelah itu jalankan ./setup.sh lagi."
  exit 1
fi
echo "[ok] Memakai $("$PY" --version) ($PY)"

[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# File model (sudah ikut di repo; diunduh ulang hanya kalau hilang)
mkdir -p models/naruto
for f in selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite selfie_segmenter/float16/latest/selfie_segmenter.tflite; do
  out="models/$(basename "$f")"
  [ -s "$out" ] || curl -fL -o "$out" "https://storage.googleapis.com/mediapipe-models/image_segmenter/$f"
done
NARUTO=https://raw.githubusercontent.com/Kazuhito00/NARUTO-HandSignDetection/main
[ -s models/naruto/yolox_nano.onnx ] || curl -fL -o models/naruto/yolox_nano.onnx "$NARUTO/model/yolox/yolox_nano.onnx"
[ -s models/naruto/yolox_onnx.py ]  || curl -fL -o models/naruto/yolox_onnx.py  "$NARUTO/model/yolox/yolox_onnx.py"
[ -s models/naruto/labels.csv ]     || curl -fL -o models/naruto/labels.csv     "$NARUTO/setting/labels.csv"

# Tes cepat: model bisa dimuat
.venv/bin/python -c "import cv2, onnxruntime, mediapipe, pyvirtualcam; print('[ok] Library terpasang')"
.venv/bin/python -m unittest -q 2>&1 | tail -1

if [ ! -d "/Applications/OBS.app" ]; then
  echo "[i] OBS Studio belum terpasang. Unduh dari https://obsproject.com (atau: brew install --cask obs),"
  echo "    lalu aktifkan kamera virtual sekali (lihat README bagian 1)."
fi
echo "Selesai. Jalankan: ./run.sh"
