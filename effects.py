"""Efek menghilang "full": seluruh frame diganti background bersih (tanpa bayangan,
tanpa halo tepi, tanpa benda yang dipegang), plus grain & penyesuaian cahaya supaya
tidak terlihat seperti foto beku. Hanya bergantung pada numpy + OpenCV (mudah dites).
"""
from __future__ import annotations

import cv2
import numpy as np

EFFECTS = ("full", "segmen")
EFFECT_ALIASES = {
    "full": "full", "penuh": "full", "plate": "full",
    "segmen": "segmen", "segment": "segmen", "segmentasi": "segmen", "seg": "segmen",
}


def resolve_effect(name: str) -> str:
    key = name.strip().lower()
    if key not in EFFECT_ALIASES:
        raise ValueError(f"Efek '{name}' tidak dikenal. Pilihan: full, segmen")
    return EFFECT_ALIASES[key]


def toggle_effect(effect: str) -> str:
    return "segmen" if effect == "full" else "full"


def smoothstep(e0: float, e1: float, x: float) -> float:
    k = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return k * k * (3 - 2 * k)


def full_weight(a: float, start: float = 0.55) -> float:
    """Bobot plate seluruh-frame untuk efek full, dari alpha transisi a (0..1).

    Awal transisi: orang memudar per-piksel (pakai mask) supaya halus.
    Mulai a >= `start` seluruh frame pelan-pelan diganti plate, dan di a = 1
    output 100% plate (bayangan/benda/kedip tangan hilang total).
    """
    if a <= 0:
        return 0.0
    if a >= 1:
        return 1.0
    return smoothstep(start, 1.0, a)


def far_from_person(m_small, grow_px: int):
    """Mask bool area yang jelas BUKAN orang (mask orang dilebarkan `grow_px`).

    Catatan: confidence model jarang turun di bawah ~0.1 walau di background,
    jadi pakai ambang biner (0.35) lalu dilatasi, bukan ambang confidence kecil.
    """
    hard = (m_small > 0.35).astype(np.uint8)
    if grow_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1))
        hard = cv2.dilate(hard, k)
    return hard == 0


class GrainEstimator:
    """Mengukur "grain" frame live: sigma robust dari high-pass luma (level 0-255).

    Pakai median absolute deviation di area jauh dari orang, jadi tepi/tekstur tidak
    terlalu ikut terhitung. Nilainya dihaluskan (EMA) antar pengukuran.
    """

    def __init__(self, init_sigma: float = 1.0, smooth: float = 0.8, lo: float = 0.0, hi: float = 8.0):
        self.sigma = init_sigma
        self.smooth = smooth
        self.lo, self.hi = lo, hi

    @staticmethod
    def hp_sigma(img_bgr, region=None) -> float:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp = gray - cv2.blur(gray, (3, 3))
        vals = hp[region] if region is not None and region.any() else hp.ravel()
        if vals.size < 100:
            return 0.0
        mad = np.median(np.abs(vals - np.median(vals)))
        # MAD -> sigma Gaussian; /0.943 = koreksi pengurangan rata-rata 3x3 (sqrt(8/9))
        return float(mad * 1.4826 / 0.943)

    def measure(self, frame_bgr, far_mask=None) -> float:
        s = self.hp_sigma(frame_bgr, far_mask)
        if s <= 0:
            return self.sigma
        s = min(self.hi, max(self.lo, s))
        self.sigma = self.smooth * self.sigma + (1 - self.smooth) * s
        return self.sigma

    def sigma_to_add(self, plate_hp: float, unit_hp: float) -> float:
        """Kekuatan grain yang perlu ditambahkan ke plate supaya grain-nya = grain live.

        plate_hp: grain bawaan plate (biasanya kecil karena plate = median banyak frame).
        unit_hp: grain terukur dari GrainBank pada sigma 1 (kalibrasi).
        """
        need = max(0.0, self.sigma ** 2 - plate_hp ** 2) ** 0.5
        return need / max(unit_hp, 1e-6)


class LightMatcher:
    """Gain per-kanal (BGR) supaya plate mengikuti terang/warna cahaya live.

    Dihitung dari area yang jelas bukan orang (dan bukan bayangannya, mask dilebarkan).
    Gain dihaluskan (EMA) dan dibatasi supaya perubahan tetap halus.
    """

    def __init__(self, smooth: float = 0.85, lo: float = 0.75, hi: float = 1.33, min_frac: float = 0.12):
        self.gain = np.ones(3, np.float32)
        self.smooth = smooth
        self.lo, self.hi = lo, hi
        self.min_frac = min_frac

    def update(self, frame_small, plate_small, far_mask) -> np.ndarray:
        if far_mask is None or far_mask.mean() < self.min_frac:
            return self.gain  # terlalu sedikit area bersih: pakai gain lama
        f = frame_small[far_mask].astype(np.float32)
        p = plate_small[far_mask].astype(np.float32)
        ok = p.min(axis=1) > 12  # abaikan piksel sangat gelap (rasio tidak stabil)
        if ok.sum() < 50:
            return self.gain
        # median rasio per kanal: tahan terhadap bayangan/benda yang masuk area "bersih"
        g = np.clip(np.median(f[ok] / p[ok], axis=0), self.lo, self.hi)
        self.gain = (self.smooth * self.gain + (1 - self.smooth) * g).astype(np.float32)
        return self.gain


class GrainBank:
    """Beberapa frame noise siap pakai (int16), diputar tiap frame: murah untuk 720p."""

    def __init__(self, h: int, w: int, n: int = 6, seed: int | None = None):
        rng = np.random.default_rng(seed)
        self.bank = []
        for _ in range(n):
            luma = rng.standard_normal((h, w), dtype=np.float32)
            chroma = rng.standard_normal((h, w, 3), dtype=np.float32) * 0.35
            self.bank.append(luma[..., None] + chroma)  # noise sensor: dominan luma
        self.i = 0
        self.rng = rng

    def unit_hp(self) -> float:
        """Grain terukur (cara GrainEstimator) bila bank dipakai dengan sigma 1 di atas abu-abu rata."""
        flat = np.full(self.bank[0].shape, 128.0, np.float32)
        img = np.clip(flat + self.bank[0] * 4.0 + 0.5, 0, 255).astype(np.uint8)  # x4 lalu bagi: kurangi efek kuantisasi
        return GrainEstimator.hp_sigma(img) / 4.0

    def next(self) -> np.ndarray:
        self.i = (self.i + 1) % len(self.bank)
        n = self.bank[self.i]
        # geser acak supaya pola tidak berulang terlihat
        dy, dx = int(self.rng.integers(0, 64)), int(self.rng.integers(0, 64))
        return np.roll(n, (dy, dx), axis=(0, 1))


def realistic_plate(plate_u8, gain=None, sigma: float = 0.0, grain: GrainBank | None = None):
    """Plate bersih + penyesuaian cahaya + grain. Return uint8."""
    out = plate_u8
    if gain is not None and not np.allclose(gain, 1.0, atol=1e-3):
        out = cv2.multiply(out, (float(gain[0]), float(gain[1]), float(gain[2]), 0.0))
    if grain is not None and sigma > 0.05:
        n = grain.next()
        out = np.clip(out.astype(np.float32) + n * sigma + 0.5, 0, 255).astype(np.uint8)  # +0.5 = bulatkan
    return out


def compose_full(frame, plate_rt, person_faded, a: float):
    """Efek full.

    person_faded: hasil komposisi per-piksel (orang memudar di atas plate_rt).
    Saat a naik, seluruh frame dicampur ke plate_rt; di a = 1 output = plate_rt persis.
    """
    w = full_weight(a)
    if w <= 0:
        return person_faded
    if w >= 1:
        return plate_rt
    return cv2.addWeighted(plate_rt, w, person_faded, 1.0 - w, 0)
