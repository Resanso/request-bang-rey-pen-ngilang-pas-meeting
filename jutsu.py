#!/usr/bin/env python
"""Jutsu Menghilang - kamera virtual ala Naruto.

Webcam -> deteksi segel tangan (YOLOX, Kazuhito00/NARUTO-HandSignDetection)
-> urutan Tora -> Ushi -> Inu -> badan memudar dalam kepulan asap dan diganti
background kosong -> dikirim ke OBS Virtual Camera (Google Meet / WhatsApp).

Tombol di jendela preview:
  F      ganti efek: full (seluruh frame = background bersih) / segmen (per piksel)
  1 / 3  ganti mode: 1 segel (tahan) / 3 segel (Tora -> Ushi -> Inu)
  B      ambil background (hitung mundur 5 detik, keluarlah dari frame)
  SPASI  menghilang / muncul manual
  R      reset urutan segel
  M      mirror preview on/off
  C      coba sambungkan ulang kamera virtual
  Q/ESC  keluar
"""
from __future__ import annotations

import argparse
import math
import os
import random
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from effects import (GrainBank, GrainEstimator, LightMatcher, compose_full, far_from_person, full_weight,
                     realistic_plate,
                     resolve_effect, toggle_effect)
from seals import HoldTrigger, SealStabilizer, SequenceRecognizer, load_labels, resolve_seal, short_name

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
BG_PATH = os.path.join(HERE, "background.png")

sys.path.insert(0, os.path.join(MODEL_DIR, "naruto"))
from yolox_onnx import YoloxONNX  # noqa: E402  (MIT, Kazuhito00)


# --------------------------------------------------------------------------- #
# Deteksi segel
# --------------------------------------------------------------------------- #
class SealDetector:
    def __init__(self, score_th: float = 0.6, providers=None):
        self.labels = load_labels()
        self.score_th = score_th
        self.model = YoloxONNX(
            model_path=os.path.join(MODEL_DIR, "naruto", "yolox_nano.onnx"),
            input_shape=(416, 416),
            class_score_th=score_th,
            nms_th=0.45,
            nms_score_th=0.1,
            providers=providers or ["CPUExecutionProvider"],
        )

    def detect(self, frame_bgr):
        """Return (label|None, score, bbox|None) untuk deteksi terbaik di frame."""
        bboxes, scores, class_ids = self.model.inference(frame_bgr)
        best = (None, 0.0, None)
        for bbox, score, cid in zip(bboxes, scores, class_ids):
            if score >= self.score_th and score > best[1]:
                name = short_name(self.labels[int(cid) + 1])
                if name in ("None", "Unknown"):
                    continue
                best = (name, float(score), [int(v) for v in bbox])
        return best


# --------------------------------------------------------------------------- #
# Segmentasi orang (MediaPipe Tasks ImageSegmenter)
# --------------------------------------------------------------------------- #
class PersonSegmenter:
    """Mask orang dalam resolusi kecil (W/4 x H/4). GPU (Metal) bila bisa, CPU bila tidak."""

    SCALE = 4

    def __init__(self, quality: bool = True, gpu: bool = True):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        name = "selfie_multiclass_256x256.tflite" if quality else "selfie_segmenter.tflite"
        self.multiclass = quality
        path = os.path.join(MODEL_DIR, name)
        self.seg = None
        for use_gpu in ([True, False] if gpu else [False]):
            try:
                base = mp_python.BaseOptions(
                    model_asset_path=path,
                    delegate=mp_python.BaseOptions.Delegate.GPU if use_gpu else mp_python.BaseOptions.Delegate.CPU,
                )
                opts = vision.ImageSegmenterOptions(
                    base_options=base,
                    running_mode=vision.RunningMode.VIDEO,
                    output_confidence_masks=True,
                    output_category_mask=False,
                )
                self.seg = vision.ImageSegmenter.create_from_options(opts)
                self.device = "GPU" if use_gpu else "CPU"
                break
            except Exception as e:  # noqa: BLE001
                print(f"[i] Segmentasi {'GPU' if use_gpu else 'CPU'} gagal: {e}")
        if self.seg is None:
            raise RuntimeError("Model segmentasi tidak bisa dimuat")
        print(f"[ok] Segmentasi: {name} di {self.device}")
        self._ts = 0
        self.prev = None

    def mask(self, frame_bgr, smooth: float = 0.4):
        """Return mask float32 (H/4 x W/4), 1 = orang, dihaluskan antar frame."""
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (w // self.SCALE, h // self.SCALE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        self._ts = max(self._ts + 1, int(time.monotonic() * 1000))
        res = self.seg.segment_for_video(img, self._ts)
        m = np.squeeze(res.confidence_masks[0].numpy_view()).astype(np.float32)
        if self.multiclass:
            m = 1.0 - m  # kelas 0 = background
        if self.prev is not None and self.prev.shape == m.shape:
            m = smooth * self.prev + (1 - smooth) * m  # kurangi kedip antar frame
        self.prev = m
        return m


def expand_mask(m, grow_px: int, feather_px: int):
    """Perbesar mask (supaya tepi/rambut ikut hilang) lalu haluskan tepinya. Bekerja di resolusi mask."""
    hard = (m > 0.35).astype(np.uint8) * 255
    if grow_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1))
        hard = cv2.dilate(hard, k)
    soft = hard.astype(np.float32) / 255.0
    if feather_px > 0:
        ks = 2 * feather_px + 1
        soft = cv2.GaussianBlur(soft, (ks, ks), 0)
    return np.maximum(soft, m)


def compose(frame, bg_u8, m_small, a, grow=18):
    """Ganti area orang dengan background. a: 0 = terlihat, 1 = hilang penuh."""
    h, w = frame.shape[:2]
    ms = expand_mask(m_small, max(1, grow // PersonSegmenter.SCALE), 3)
    am = cv2.resize(ms * a, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.blendLinear(bg_u8, frame, am, 1.0 - am)


def bbox_of(mask_small, scale, shape):
    ys, xs = np.where(mask_small > 0.5)
    h, w = shape[:2]
    if len(xs) < 20:
        return (w // 3, h // 4, 2 * w // 3, h)
    return (int(xs.min() * scale), int(ys.min() * scale), int((xs.max() + 1) * scale), int((ys.max() + 1) * scale))


# --------------------------------------------------------------------------- #
# Efek asap + fade
# --------------------------------------------------------------------------- #
class Smoke:
    SCALE = 4  # render di 1/4 resolusi lalu di-blur, murah & lembut

    def __init__(self):
        self.parts = []

    def puff(self, bbox, frame_shape, n: int = 110):
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        rw, rh = max(60, (x2 - x1) / 2), max(60, (y2 - y1) / 2)
        now = time.monotonic()
        for _ in range(n):
            a = random.uniform(0, 2 * math.pi)
            r = random.uniform(0.2, 1.0)
            px, py = cx + math.cos(a) * rw * r, cy + math.sin(a) * rh * r
            speed = random.uniform(40, 160)
            self.parts.append(
                dict(
                    x=px, y=py,
                    vx=math.cos(a) * speed, vy=math.sin(a) * speed * 0.6 - random.uniform(30, 90),
                    r0=random.uniform(0.08, 0.16) * max(w, h) * 0.5,
                    t0=now + random.uniform(0, 0.25),
                    life=random.uniform(1.1, 1.8),
                )
            )

    def active(self):
        return bool(self.parts)

    def apply(self, out_bgr):
        if not self.parts:
            return out_bgr
        h, w = out_bgr.shape[:2]
        s = self.SCALE
        layer = np.zeros((h // s, w // s), np.float32)
        now = time.monotonic()
        alive = []
        for p in self.parts:
            t = now - p["t0"]
            if t > p["life"]:
                continue
            alive.append(p)
            if t < 0:
                continue
            k = t / p["life"]
            x = p["x"] + p["vx"] * t
            y = p["y"] + p["vy"] * t
            r = p["r0"] * (0.5 + 1.2 * k)
            # muncul cepat, hilang perlahan
            inten = min(1.0, t / 0.12) * (1 - k) ** 1.3 * 0.9
            cv2.circle(layer, (int(x / s), int(y / s)), max(1, int(r / s)), inten, -1, cv2.LINE_AA)
        self.parts = alive
        layer = cv2.GaussianBlur(layer, (0, 0), 5) * 1.6
        layer = cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR)
        layer = np.clip(layer, 0, 0.92)[..., None]
        smoke_color = np.array([225, 228, 232], np.float32)  # BGR putih keabu-abuan
        return (out_bgr.astype(np.float32) * (1 - layer) + smoke_color * layer).astype(np.uint8)


class Invisibility:
    """State machine: visible -> vanishing -> invisible -> appearing -> visible."""

    def __init__(self, fade_s: float = 1.0, delay_s: float = 0.15):
        self.state = "visible"
        self.t0 = 0.0
        self.fade_s = fade_s
        self.delay_s = delay_s

    def toggle(self, now):
        if self.state in ("visible", "appearing"):
            self.state, self.t0 = "vanishing", now
            return "vanish"
        self.state, self.t0 = "appearing", now
        return "appear"

    def alpha(self, now):
        """0 = terlihat penuh, 1 = tak terlihat penuh."""
        if self.state == "visible":
            return 0.0
        if self.state == "invisible":
            return 1.0
        k = (now - self.t0 - self.delay_s) / self.fade_s
        k = min(1.0, max(0.0, k))
        k = k * k * (3 - 2 * k)  # smoothstep
        if self.state == "vanishing":
            if k >= 1.0:
                self.state = "invisible"
            return k
        if k >= 1.0:
            self.state = "visible"
        return 1.0 - k


# --------------------------------------------------------------------------- #
# Kamera virtual
# --------------------------------------------------------------------------- #
VCAM_HELP = """
[!] Kamera virtual OBS belum bisa dibuka.
    Lakukan sekali saja:
      1. Buka aplikasi OBS Studio.
      2. Klik tombol "Start Virtual Camera" (kanan bawah).
      3. Bila muncul "System Extension Blocked": buka System Settings >
         General > Login Items & Extensions > Camera Extensions, aktifkan OBS
         (atau Privacy & Security > Allow), lalu masukkan password Mac.
      4. Klik "Stop Virtual Camera" lalu TUTUP OBS (OBS tidak perlu menyala).
      5. Tekan C di jendela preview (atau jalankan ulang skrip ini).
"""


OBS_LOGO_HINT = (
    "[i] Catatan: kalau di Meet/WhatsApp yang terlihat LOGO OBS, artinya skrip ini tidak sedang\n"
    "    berjalan (atau VCAM OFF), atau aplikasi OBS sedang menyalakan Virtual Camera-nya sendiri.\n"
    "    Jalankan ./run.sh dan pastikan preview menulis VCAM ON; tutup aplikasi OBS."
)


def obs_app_running() -> bool:
    """True bila aplikasi OBS Studio sedang terbuka (bisa bentrok memakai kamera virtual)."""
    try:
        return subprocess.run(["pgrep", "-x", "OBS"], capture_output=True, timeout=2).returncode == 0
    except Exception:  # noqa: BLE001
        return False


class ObsWatcher(threading.Thread):
    """Cek tiap beberapa detik (di thread terpisah supaya frame tidak tersendat)."""

    def __init__(self, every: float = 5.0):
        super().__init__(daemon=True)
        self.every = every
        self.running = obs_app_running()
        self._stop = threading.Event()

    def run(self):
        while not self._stop.wait(self.every):
            self.running = obs_app_running()

    def stop(self):
        self._stop.set()


def open_vcam(w, h, fps):
    try:
        import pyvirtualcam

        cam = pyvirtualcam.Camera(width=w, height=h, fps=fps, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
        print(f"[ok] Kamera virtual aktif: {cam.device} {w}x{h}@{fps}")
        return cam
    except Exception as e:  # noqa: BLE001
        print(f"[!] Gagal membuka kamera virtual: {e}")
        if obs_app_running():
            print("[!] Aplikasi OBS sedang terbuka. Klik 'Stop Virtual Camera' di OBS lalu TUTUP OBS,\n"
                  "    kemudian tekan C di preview. (Kalau OBS yang memegang kamera virtual, Meet/WA\n"
                  "    akan menampilkan gambar/logo OBS, bukan efek jutsu.)")
        else:
            print(VCAM_HELP)
        return None


# --------------------------------------------------------------------------- #
# Overlay preview (TIDAK dikirim ke kamera virtual)
# --------------------------------------------------------------------------- #
def put(img, text, org, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_overlay(img, info):
    h, w = img.shape[:2]
    bar = img[: 96].copy()
    cv2.rectangle(bar, (0, 0), (w, 96), (20, 20, 20), -1)
    img[:96] = cv2.addWeighted(img[:96], 0.45, bar, 0.55, 0)

    seal = info["seal"]
    put(img, f"Segel: {seal[0] + f' {seal[1]:.2f}' if seal[0] else '-'}", (14, 30),
        color=(120, 255, 120) if seal[0] else (200, 200, 200))
    if info["mode"] == "satu":
        hold = info["hold"]  # (nama segel, progress 0..1, cooldown?, detik tahan)
        put(img, f"MODE 1 SEGEL: tahan {hold[0]} {hold[3]:.1f}s", (330, 30), 0.6, (255, 200, 120))
        bx, by, bw, bh = 14, 52, 420, 26
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (90, 90, 90), -1)
        if hold[2]:
            put(img, "jeda... lepas segel dulu", (bx + 10, by + 20), 0.6, (160, 160, 255))
        else:
            fill = int(bw * hold[1])
            if fill > 0:
                cv2.rectangle(img, (bx, by), (bx + fill, by + bh), (80, 220, 80), -1)
            put(img, f"{hold[0]} {int(hold[1] * 100)}%", (bx + 10, by + 20), 0.6)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (230, 230, 230), 1)
    else:
        put(img, "MODE 3 SEGEL", (330, 30), 0.6, (255, 200, 120))
        x = 14
        for name, ok in info["status"]:
            txt = f"{name} {'OK' if ok else '...'}"
            col = (80, 220, 80) if ok else (180, 180, 180)
            put(img, txt, (x, 68), 0.8, col)
            x += 150
        put(img, "->".join(n for n, _ in info["status"]), (x + 10, 68), 0.5, (160, 160, 160), 1)

    put(img, f"EFEK: {info['effect'].upper()}", (700, 30), 0.6, (255, 160, 220))
    if info.get("obs_running"):
        put(img, "OBS terbuka! Tutup aplikasi OBS supaya kamera virtual tidak bentrok.", (14, 125), 0.6,
            (60, 160, 255))
    state_txt = {"visible": "TERLIHAT", "vanishing": "MENGHILANG...", "invisible": "TAK TERLIHAT",
                 "appearing": "MUNCUL..."}[info["state"]]
    put(img, state_txt, (w - 260, 30), 0.8, (0, 200, 255))
    put(img, f"{info['fps']:.0f} FPS", (w - 260, 68), 0.6)
    put(img, "VCAM ON" if info["vcam"] else "VCAM OFF", (w - 140, 68), 0.6,
        (80, 220, 80) if info["vcam"] else (60, 60, 255))

    if info["bbox"] is not None:
        x1, y1, x2, y2 = info["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (120, 255, 120), 2)

    if not info["has_bg"]:
        put(img, "Belum ada background! Tekan B lalu keluar dari frame.", (14, h - 50), 0.8, (60, 160, 255))
    if info["countdown"] is not None:
        txt = str(info["countdown"]) if info["countdown"] > 0 else "CEKREK!"
        put(img, "Keluar dari frame...", (w // 2 - 170, h // 2 - 90), 1.0, (0, 220, 255))
        put(img, txt, (w // 2 - 50, h // 2 + 30), 3.5, (0, 220, 255), 6)
    if info["msg"]:
        put(img, info["msg"], (14, h - 50), 0.8, (0, 220, 255))
    put(img, "1/3=mode  F=efek  B=background  SPASI=manual  R=reset  M=mirror  C=vcam  Q=keluar", (14, h - 16), 0.5,
        (220, 220, 220), 1)
    return img


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def get_args():
    p = argparse.ArgumentParser(description="Jutsu menghilang (Tora -> Ushi -> Inu)")
    p.add_argument("--mode", default="tiga", choices=["tiga", "satu", "3", "1"],
                   help="tiga = urutan Tora->Ushi->Inu (default); satu = tahan 1 segel")
    p.add_argument("--seal", default="tora", help="segel untuk mode satu (mis. tora, inu, ne, tiger)")
    p.add_argument("--hold", type=float, default=1.0, help="mode satu: lama menahan segel (detik)")
    p.add_argument("--cooldown", type=float, default=2.0, help="mode satu: jeda setelah terpicu (detik)")
    p.add_argument("--efek", default="full",
                   help="full = seluruh frame diganti background bersih (default, tanpa bayangan); "
                        "segmen = hanya badan yang dihapus per piksel")
    p.add_argument("--no-grain", action="store_true", help="efek full: tanpa grain/noise kamera")
    p.add_argument("--no-light-match", action="store_true", help="efek full: tanpa penyesuaian cahaya")
    p.add_argument("--camera", type=int, default=0, help="index webcam (0 = biasanya FaceTime HD)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--score", type=float, default=0.6, help="ambang skor deteksi segel")
    p.add_argument("--fast-seg", action="store_true", help="model segmentasi kecil (lebih cepat, tepi kurang rapi)")
    p.add_argument("--cpu-seg", action="store_true", help="segmentasi di CPU (bila GPU bermasalah)")
    p.add_argument("--coreml", action="store_true", help="jalankan YOLOX via CoreML")
    p.add_argument("--no-vcam", action="store_true", help="tanpa kamera virtual (preview saja)")
    p.add_argument("--no-mirror", action="store_true", help="preview tidak di-mirror")
    p.add_argument("--strict", action="store_true", help="segel salah di tengah urutan = reset")
    p.add_argument("--step-timeout", type=float, default=3.0, help="jeda maks antar segel (detik)")
    p.add_argument("--total-timeout", type=float, default=6.0, help="durasi maks seluruh urutan (detik)")
    p.add_argument("--grow", type=int, default=18, help="pelebaran mask (px) saat menghilang")
    p.add_argument("--no-bg-update", action="store_true", help="jangan perbarui background otomatis")
    p.add_argument("--bench", type=int, default=0, help="ukur FPS N frame tanpa jendela, lalu keluar")
    p.add_argument("--video", type=str, default=None, help="pakai file video (diulang) sebagai pengganti webcam, untuk tes")
    return p.parse_args()


class VideoFileCapture:
    """Membaca file video (diulang terus) dan menyesuaikan ukuran, untuk tes tanpa webcam."""

    def __init__(self, path, w, h, fps):
        self.cap = cv2.VideoCapture(path)
        self.size = (w, h)
        self.period = 1.0 / fps
        self.next_t = time.monotonic()

    def read(self):
        ok, f = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
            if not ok:
                return False, None
        # tiru laju webcam
        wait = self.next_t - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.next_t = max(self.next_t + self.period, time.monotonic() - self.period)
        return True, cv2.resize(f, self.size, interpolation=cv2.INTER_AREA)

    def release(self):
        self.cap.release()


def open_camera(idx, w, h, fps):
    cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def load_background(w, h):
    if os.path.exists(BG_PATH):
        bg = cv2.imread(BG_PATH)
        if bg is not None:
            if bg.shape[:2] != (h, w):
                bg = cv2.resize(bg, (w, h))
            return bg
    return None


def main():
    args = get_args()
    try:
        hold_seal = resolve_seal(args.seal)
        effect = resolve_effect(args.efek)
    except ValueError as e:
        sys.exit(f"[!] {e}")
    print("[..] Memuat model...")
    providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if args.coreml else ["CPUExecutionProvider"]
    detector = SealDetector(args.score, providers)
    segmenter = PersonSegmenter(quality=not args.fast_seg, gpu=not args.cpu_seg)

    if args.video:
        cap = VideoFileCapture(args.video, args.width, args.height, args.fps)
    else:
        cap = open_camera(args.camera, args.width, args.height, args.fps)
    ok, frame = cap.read()
    for _ in range(20):
        if ok:
            break
        time.sleep(0.1)
        ok, frame = cap.read()
    if not ok:
        print("[!] Webcam tidak bisa dibuka. Beri izin kamera untuk aplikasi Terminal:\n"
              "    System Settings > Privacy & Security > Camera > aktifkan Terminal/iTerm/VS Code,\n"
              "    lalu jalankan ulang. Kalau kamera salah, coba --camera 1")
        sys.exit(1)
    H, W = frame.shape[:2]
    print(f"[ok] Webcam {W}x{H}")

    bg = load_background(W, H)
    bg_f = bg.astype(np.float32) if bg is not None else None
    bg_u8 = bg
    plate = bg  # plate bersih (tidak ikut diperbarui otomatis) untuk efek full
    S = PersonSegmenter.SCALE
    grain_est = GrainEstimator()
    light = LightMatcher()
    grain_bank = None if args.no_grain else GrainBank(H, W)
    grain_unit_hp = grain_bank.unit_hp() if grain_bank is not None else 1.0
    plate_hp = grain_est.hp_sigma(plate) if plate is not None else 0.0
    grain_sigma = 0.0
    print(f"[ok] Efek: {effect}" + ("" if effect != "full" else
          f" (grain {'off' if args.no_grain else 'on'}, cahaya {'off' if args.no_light_match else 'on'})"))
    if obs_app_running():
        print("[!] Aplikasi OBS sedang terbuka. Sebaiknya tutup OBS (kamera virtual bisa bentrok).")
    obs_watch = ObsWatcher()
    obs_watch.start()

    vcam = None if (args.no_vcam or args.bench) else open_vcam(W, H, args.fps)
    if vcam is not None:
        print(OBS_LOGO_HINT)

    stab = SealStabilizer()
    mode = {"3": "tiga", "1": "satu"}.get(args.mode, args.mode)
    holder = HoldTrigger(seal=hold_seal, hold_s=args.hold, cooldown_s=args.cooldown)
    print(f"[ok] Mode: {'1 segel (tahan ' + hold_seal + ')' if mode == 'satu' else '3 segel (Tora -> Ushi -> Inu)'}")
    rec = SequenceRecognizer(step_timeout=args.step_timeout, total_timeout=args.total_timeout, strict=args.strict)
    inv = Invisibility()
    smoke = Smoke()
    mirror = not args.no_mirror
    countdown_end = None
    msg, msg_until = "", 0.0
    fps_ema, last_t = 0.0, time.monotonic()
    timings = {"read": [], "detect": [], "segment": [], "compose": [], "total": []}
    frames_done = 0

    def flash(text, secs=2.5):
        nonlocal msg, msg_until
        msg, msg_until = text, time.monotonic() + secs
        print("[i]", text)

    def trigger(now, m):
        if bg_u8 is None:
            flash("Ambil background dulu: tekan B lalu keluar dari frame.")
            return
        smoke.puff(bbox_of(m, S, (H, W)), (H, W))
        what = inv.toggle(now)
        flash("Jutsu menghilang!" if what == "vanish" else "Kai! Muncul kembali.")

    while True:
        t_start = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            continue
        t_read = time.perf_counter()
        now = time.monotonic()

        # 1) segel tangan
        label, score, bbox = detector.detect(frame)
        t_det = time.perf_counter()
        rec.tick(now)
        ev = stab.update(label)

        # 2) segmentasi orang
        m_raw = segmenter.mask(frame)
        t_seg = time.perf_counter()

        if mode == "satu":
            if holder.feed(label, now):
                trigger(now, m_raw)
        elif ev and rec.feed(ev, now):
            trigger(now, m_raw)

        # 3) komposisi
        a = inv.alpha(now)
        out = frame
        if effect == "full" and plate is not None and (a > 0 or frames_done % 10 == 0):
            # area jauh dari orang (dan bayangannya) untuk mengukur cahaya & noise live
            far_s = far_from_person(m_raw, 20)
            if not args.no_light_match and frames_done % 3 == 0:
                fsmall = cv2.resize(frame, (far_s.shape[1], far_s.shape[0]), interpolation=cv2.INTER_AREA)
                psmall = cv2.resize(plate, (far_s.shape[1], far_s.shape[0]), interpolation=cv2.INTER_AREA)
                light.update(fsmall, psmall, far_s)
            if grain_bank is not None and frames_done % 15 == 0:
                far_full = cv2.resize(far_s.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                grain_est.measure(frame, far_full)
                grain_sigma = grain_est.sigma_to_add(plate_hp, grain_unit_hp)
        if bg_f is not None and a > 0:
            if effect == "full":
                plate_rt = realistic_plate(
                    plate,
                    None if args.no_light_match else light.gain,
                    0.0 if grain_bank is None else grain_sigma,
                    grain_bank,
                )
                faded = plate_rt if full_weight(a) >= 1 else compose(frame, plate_rt, m_raw, a, args.grow)
                out = compose_full(frame, plate_rt, faded, a)
            else:
                out = compose(frame, bg_u8, m_raw, a, args.grow)
        if bg_f is not None:
            if not args.no_bg_update and countdown_end is None and frames_done % 3 == 0:
                # perbarui background pelan-pelan di area yang jelas bukan orang
                far = far_from_person(m_raw, 12).astype(np.uint8)
                far = cv2.resize(far, (W, H), interpolation=cv2.INTER_NEAREST)
                cv2.accumulateWeighted(frame, bg_f, 0.05, mask=far)
                bg_u8 = cv2.convertScaleAbs(bg_f)
        out = smoke.apply(out)
        t_comp = time.perf_counter()

        if vcam is not None:
            try:
                vcam.send(out)
            except Exception as e:  # noqa: BLE001
                print("[!] vcam error:", e)
                vcam = None

        # ambil background
        countdown = None
        if countdown_end is not None:
            remain = countdown_end - now
            countdown = max(0, math.ceil(remain))
            if remain <= 0:
                frames = [frame]
                for _ in range(9):
                    ok2, f2 = cap.read()
                    if ok2:
                        frames.append(f2)
                bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
                cv2.imwrite(BG_PATH, bg)
                bg_f = bg.astype(np.float32)
                bg_u8 = bg
                plate = bg
                plate_hp = grain_est.hp_sigma(plate)
                light.gain[:] = 1.0
                countdown_end = None
                countdown = None
                flash("Background tersimpan! Silakan kembali ke depan kamera.")

        dt = now - last_t
        last_t = now
        if dt > 0:
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt) if fps_ema else 1.0 / dt

        frames_done += 1
        if args.bench:
            if frames_done > 10:  # lewati pemanasan
                timings["read"].append(t_read - t_start)
                timings["detect"].append(t_det - t_read)
                timings["segment"].append(t_seg - t_det)
                timings["compose"].append(t_comp - t_seg)
                timings["total"].append(time.perf_counter() - t_start)
                if frames_done == 40:
                    inv.state = "invisible"  # ukur juga biaya komposisi saat menghilang
                    if bg_f is None:
                        bg_f = frame.astype(np.float32)
                        bg_u8 = frame.copy()
                        plate = bg_u8
                        plate_hp = grain_est.hp_sigma(plate)
                    smoke.puff((W // 3, H // 4, 2 * W // 3, H), (H, W))
            if frames_done >= args.bench + 10:
                break
            continue

        # preview (+ overlay, tidak masuk vcam)
        view = cv2.flip(out, 1) if mirror else out.copy()
        vb = None
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            vb = (W - x2, y1, W - x1, y2) if mirror else (x1, y1, x2, y2)
        draw_overlay(view, dict(
            seal=(label, score), status=rec.status(), state=inv.state, fps=fps_ema, mode=mode, effect=effect, obs_running=obs_watch.running,
            hold=(holder.seal, holder.progress, holder.in_cooldown(now), holder.hold_s),
            vcam=vcam is not None, bbox=vb, has_bg=bg_f is not None, countdown=countdown,
            msg=msg if now < msg_until else "",
        ))
        cv2.imshow("Jutsu Menghilang (preview - overlay tidak terlihat di call)", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("b"):
            countdown_end = now + 5.0
        elif key == ord(" "):
            trigger(now, m_raw)
        elif key == ord("f"):
            effect = toggle_effect(effect)
            flash("Efek FULL: seluruh frame = background bersih (tanpa bayangan)" if effect == "full"
                  else "Efek SEGMEN: hanya badan yang dihapus")
        elif key in (ord("1"), ord("3")):
            mode = "satu" if key == ord("1") else "tiga"
            rec.reset()
            holder.reset()
            stab.current = None
            flash(f"Mode 1 segel: tahan {holder.seal} {holder.hold_s:.1f} detik" if mode == "satu"
                  else "Mode 3 segel: Tora -> Ushi -> Inu")
        elif key == ord("r"):
            rec.reset()
            holder.reset()
            flash("Urutan segel direset.")
        elif key == ord("m"):
            mirror = not mirror
        elif key == ord("c") and vcam is None:
            vcam = open_vcam(W, H, args.fps)

    if args.bench:
        print(f"\n=== Benchmark {len(timings['total'])} frame @ {W}x{H} ===")
        for k, v in timings.items():
            v = np.array(v) * 1000
            print(f"  {k:8s} rata2 {v.mean():6.1f} ms   p95 {np.percentile(v, 95):6.1f} ms")
        proc = (np.array(timings["total"]) - np.array(timings["read"])).mean()
        print(f"  FPS end-to-end (dibatasi kamera): {1 / np.mean(timings['total']):.1f}")
        print(f"  FPS pemrosesan saja (tanpa tunggu kamera): {1 / proc:.1f}")

    cap.release()
    obs_watch.stop()
    if vcam is not None:
        vcam.close()
        print("[i] Kamera virtual berhenti. Meet/WhatsApp sekarang akan menampilkan logo OBS\n"
              "    sampai ./run.sh dijalankan lagi.")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
