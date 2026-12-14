#!/bin/bash
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "[!] Belum diinstal. Jalankan dulu: ./setup.sh"; exit 1
fi
# sembunyikan log teknis MediaPipe/TFLite yang tidak penting
exec .venv/bin/python jutsu.py "$@" 2> >(grep --line-buffered -v -E "^(W0000|I0000|INFO)|inference_feedback" >&2)
