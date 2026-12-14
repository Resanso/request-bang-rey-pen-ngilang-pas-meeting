"""Logika segel tangan: label, penstabil deteksi, dan pengenal urutan jutsu.

Tidak bergantung pada kamera/model sehingga bisa di-unit-test dengan deteksi palsu.
"""
from __future__ import annotations

import csv
import os
from collections import deque
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS_CSV = os.path.join(HERE, "models", "naruto", "labels.csv")


def load_labels(path: str = LABELS_CSV) -> list[str]:
    """Index = class_id model + 1 (index 0 = None)."""
    with open(path, encoding="utf-8-sig") as f:
        return [row[0] for row in csv.reader(f) if row]


def short_name(label: str) -> str:
    """'Tora(Tiger)' -> 'Tora'."""
    return label.split("(")[0].strip()


# Urutan jutsu menghilang: Tora -> Ushi -> Inu
DEFAULT_SEQUENCE = ("Tora", "Ushi", "Inu")


class SealStabilizer:
    """Mengubah deteksi per-frame yang berisik jadi event segel yang stabil.

    Segel dianggap "dibuat" bila label yang sama muncul >= `min_hits` kali dalam
    `window` frame terakhir. Event hanya dikirim sekali sampai segel berganti
    (atau tangan hilang beberapa saat), jadi menahan Tora lama = 1 event Tora.
    """

    def __init__(self, window: int = 6, min_hits: int = 4, release_frames: int = 8):
        self.window = window
        self.min_hits = min_hits
        self.release_frames = release_frames
        self.history: deque[str | None] = deque(maxlen=window)
        self.current: str | None = None  # segel stabil yang sedang ditahan
        self._none_streak = 0

    def update(self, label: str | None) -> str | None:
        """Masukkan label teratas frame ini (atau None). Return nama segel baru, atau None."""
        self.history.append(label)
        if label is None:
            self._none_streak += 1
            if self._none_streak >= self.release_frames:
                self.current = None
        else:
            self._none_streak = 0

        if label is None:
            return None
        hits = sum(1 for h in self.history if h == label)
        if hits >= self.min_hits and label != self.current:
            self.current = label
            return label
        return None


@dataclass
class SequenceRecognizer:
    """Mengenali urutan segel (default Tora -> Ushi -> Inu) dalam batas waktu.

    - `step_timeout`: jeda maksimal antar segel (detik).
    - `total_timeout`: durasi maksimal seluruh urutan (detik).
    - Segel lain di tengah urutan diabaikan (toleran terhadap salah-deteksi
      saat tangan berpindah posisi), kecuali `strict=True` yang mereset.
    - Membuat segel pertama lagi di tengah urutan = mulai ulang dari langkah 1.
    """

    sequence: tuple[str, ...] = DEFAULT_SEQUENCE
    step_timeout: float = 3.0
    total_timeout: float = 6.0
    strict: bool = False
    progress: int = 0
    _start_t: float = 0.0
    _last_t: float = 0.0
    done_log: list = field(default_factory=list)

    def reset(self) -> None:
        self.progress = 0

    def tick(self, now: float) -> None:
        """Panggil tiap frame: reset bila sudah kedaluwarsa."""
        if self.progress and (
            now - self._last_t > self.step_timeout or now - self._start_t > self.total_timeout
        ):
            self.reset()

    def feed(self, seal: str, now: float) -> bool:
        """Masukkan event segel stabil. Return True kalau urutan selesai."""
        self.tick(now)
        expected = self.sequence[self.progress]
        if seal == expected:
            if self.progress == 0:
                self._start_t = now
            self._last_t = now
            self.progress += 1
            if self.progress == len(self.sequence):
                self.reset()
                self.done_log.append(now)
                return True
            return False
        if seal == self.sequence[0]:
            # mulai ulang
            self.progress = 1
            self._start_t = self._last_t = now
            return False
        if self.strict and self.progress:
            self.reset()
        return False

    def status(self) -> list[tuple[str, bool]]:
        return [(s, i < self.progress) for i, s in enumerate(self.sequence)]


# --------------------------------------------------------------------------- #
# Mode 1 segel: tahan satu segel selama `hold_s` detik
# --------------------------------------------------------------------------- #
# Nama Inggris -> nama Jepang (singkat), supaya --seal tiger juga bisa.
EN_ALIASES = {
    "rat": "Ne", "ox": "Ushi", "tiger": "Tora", "hare": "U", "rabbit": "U", "dragon": "Tatsu",
    "snake": "Mi", "horse": "Uma", "ram": "Hitsuji", "sheep": "Hitsuji", "goat": "Hitsuji",
    "monkey": "Saru", "bird": "Tori", "rooster": "Tori", "dog": "Inu", "boar": "I", "pig": "I",
}


def seal_names(labels: list[str] | None = None) -> list[str]:
    """Nama segel yang bisa dipakai (tanpa None/Unknown)."""
    labels = labels if labels is not None else load_labels()
    return [short_name(lb) for lb in labels if short_name(lb) not in ("None", "Unknown")]


def resolve_seal(name: str, labels: list[str] | None = None) -> str:
    """'tora' / 'Tiger' / 'TORA' -> 'Tora'. ValueError bila tidak dikenal."""
    key = name.strip().lower()
    for n in seal_names(labels):
        if n.lower() == key:
            return n
    if key in EN_ALIASES:
        return EN_ALIASES[key]
    raise ValueError(f"Segel '{name}' tidak dikenal. Pilihan: {', '.join(seal_names(labels))}")


@dataclass
class HoldTrigger:
    """Memicu jutsu bila satu segel ditahan terus selama `hold_s` detik.

    - Kedip deteksi singkat (< `gap_s`) tidak membatalkan tahanan.
    - Setelah memicu: `cooldown_s` detik jeda, DAN segel harus dilepas dulu
      (tidak terlihat >= `gap_s`) sebelum bisa memicu lagi. Jadi menahan segel
      lama-lama tidak membuat badan hilang-muncul-hilang.
    """

    seal: str = "Tora"
    hold_s: float = 1.0
    cooldown_s: float = 2.0
    gap_s: float = 0.35
    _hold_start: float | None = None
    _last_seen: float = -1e9
    _cooldown_until: float = -1e9
    _need_release: bool = False
    progress: float = 0.0  # 0..1, untuk progress bar

    def reset(self) -> None:
        self._hold_start = None
        self.progress = 0.0

    def in_cooldown(self, now: float) -> bool:
        return now < self._cooldown_until or self._need_release

    def feed(self, label: str | None, now: float) -> bool:
        """Masukkan label teratas frame ini (mentah, per frame). Return True bila jutsu terpicu."""
        if label == self.seal:
            self._last_seen = now
        released = now - self._last_seen >= self.gap_s
        if released:
            self._need_release = False
            self.reset()
            return False
        # segel sedang ditahan (atau baru kedip sebentar)
        if self.in_cooldown(now):
            self.reset()
            return False
        if self._hold_start is None:
            if label != self.seal:
                return False
            self._hold_start = now
        # hitung sampai terakhir segel benar-benar terlihat (bukan selama kedip)
        self.progress = min(1.0, (self._last_seen - self._hold_start) / self.hold_s)
        if self.progress >= 1.0:
            self.reset()
            self._cooldown_until = now + self.cooldown_s
            self._need_release = True
            return True
        return False
