"""Unit test logika segel dengan deteksi palsu. Jalankan: .venv/bin/python -m unittest -v"""
import unittest

from seals import HoldTrigger, SealStabilizer, SequenceRecognizer, load_labels, resolve_seal, seal_names, short_name


def run(frames, fps=30.0, rec=None, stab=None):
    """frames: list label per frame (None = tidak ada tangan). Return list waktu jutsu selesai."""
    rec = rec or SequenceRecognizer()
    stab = stab or SealStabilizer()
    fired = []
    for i, lab in enumerate(frames):
        t = i / fps
        rec.tick(t)
        ev = stab.update(lab)
        if ev and rec.feed(ev, t):
            fired.append(round(t, 2))
    return fired, rec


def hold(label, n):
    return [label] * n


class TestLabels(unittest.TestCase):
    def test_labels_map(self):
        labels = load_labels()
        # class_id model + 1 = index label
        self.assertEqual(short_name(labels[3]), "Tora")
        self.assertEqual(short_name(labels[2]), "Ushi")
        self.assertEqual(short_name(labels[11]), "Inu")


class TestStabilizer(unittest.TestCase):
    def test_single_event_for_long_hold(self):
        s = SealStabilizer()
        events = [s.update("Tora") for _ in range(60)]
        self.assertEqual([e for e in events if e], ["Tora"])

    def test_noise_ignored(self):
        s = SealStabilizer()
        frames = ["Tora", None, "Ushi", None, "Inu", None] * 5
        self.assertEqual([e for e in map(s.update, frames) if e], [])

    def test_flicker_tolerated(self):
        s = SealStabilizer()
        frames = ["Tora", "Tora", None, "Tora", "Tora", "Tora"]
        self.assertEqual([e for e in map(s.update, frames) if e], ["Tora"])

    def test_same_seal_again_after_release(self):
        s = SealStabilizer()
        frames = hold("Tora", 10) + hold(None, 10) + hold("Tora", 10)
        self.assertEqual([e for e in map(s.update, frames) if e], ["Tora", "Tora"])


class TestSequence(unittest.TestCase):
    def test_happy_path(self):
        frames = hold("Tora", 15) + hold(None, 5) + hold("Ushi", 15) + hold(None, 5) + hold("Inu", 15)
        fired, _ = run(frames)
        self.assertEqual(len(fired), 1)

    def test_direct_transitions_without_gap(self):
        fired, _ = run(hold("Tora", 12) + hold("Ushi", 12) + hold("Inu", 12))
        self.assertEqual(len(fired), 1)

    def test_wrong_order(self):
        fired, _ = run(hold("Ushi", 15) + hold("Tora", 15) + hold("Inu", 15))
        self.assertEqual(fired, [])

    def test_too_slow_between_steps(self):
        # 4 detik tanpa segel antara Ushi dan Inu > step_timeout 3s
        fired, _ = run(hold("Tora", 15) + hold("Ushi", 15) + hold(None, 120) + hold("Inu", 15))
        self.assertEqual(fired, [])

    def test_total_timeout(self):
        rec = SequenceRecognizer(step_timeout=3.0, total_timeout=4.0)
        frames = hold("Tora", 15) + hold(None, 75) + hold("Ushi", 15) + hold(None, 50) + hold("Inu", 15)
        fired, _ = run(frames, rec=rec)
        self.assertEqual(fired, [])

    def test_intermediate_wrong_seal_tolerated(self):
        frames = hold("Tora", 12) + hold("Mi", 8) + hold("Ushi", 12) + hold("Inu", 12)
        fired, _ = run(frames)
        self.assertEqual(len(fired), 1)

    def test_strict_mode_resets_on_wrong_seal(self):
        frames = hold("Tora", 12) + hold("Mi", 8) + hold("Ushi", 12) + hold("Inu", 12)
        fired, _ = run(frames, rec=SequenceRecognizer(strict=True))
        self.assertEqual(fired, [])

    def test_restart_with_first_seal(self):
        frames = hold("Tora", 12) + hold("Ushi", 12) + hold("Tora", 12) + hold("Ushi", 12) + hold("Inu", 12)
        fired, _ = run(frames)
        self.assertEqual(len(fired), 1)

    def test_twice_toggles_twice(self):
        seq = hold("Tora", 12) + hold("Ushi", 12) + hold("Inu", 12) + hold(None, 30)
        fired, _ = run(seq + seq)
        self.assertEqual(len(fired), 2)

    def test_progress_status(self):
        _, rec = run(hold("Tora", 12) + hold("Ushi", 12))
        self.assertEqual(rec.status(), [("Tora", True), ("Ushi", True), ("Inu", False)])


def run_hold(frames, fps=30.0, trig=None):
    """frames: label per frame. Return (waktu-waktu terpicu, trigger)."""
    trig = trig or HoldTrigger()
    fired = []
    for i, lab in enumerate(frames):
        t = i / fps
        if trig.feed(lab, t):
            fired.append(round(t, 2))
    return fired, trig


class TestResolveSeal(unittest.TestCase):
    def test_names(self):
        self.assertEqual(resolve_seal("tora"), "Tora")
        self.assertEqual(resolve_seal("TORA"), "Tora")
        self.assertEqual(resolve_seal("tiger"), "Tora")
        self.assertEqual(resolve_seal("dog"), "Inu")
        self.assertEqual(resolve_seal("i"), "I")
        self.assertEqual(resolve_seal("hitsuji"), "Hitsuji")

    def test_all_twelve_zodiac_seals_available(self):
        names = seal_names()
        for n in ["Ne", "Ushi", "Tora", "U", "Tatsu", "Mi", "Uma", "Hitsuji", "Saru", "Tori", "Inu", "I"]:
            self.assertIn(n, names)
            self.assertEqual(resolve_seal(n.lower()), n)
        self.assertNotIn("None", names)
        self.assertNotIn("Unknown", names)

    def test_unknown(self):
        with self.assertRaises(ValueError):
            resolve_seal("rasengan")


class TestHoldTrigger(unittest.TestCase):
    def test_hold_one_second_fires_once(self):
        fired, _ = run_hold(hold("Tora", 30 * 5))  # tahan 5 detik
        self.assertEqual(len(fired), 1)
        self.assertAlmostEqual(fired[0], 1.0, delta=0.05)

    def test_short_hold_does_not_fire(self):
        fired, trig = run_hold(hold("Tora", 24) + hold(None, 30))  # 0.8 detik
        self.assertEqual(fired, [])
        self.assertEqual(trig.progress, 0.0)  # progress kembali 0 setelah dilepas

    def test_progress_grows(self):
        _, trig = run_hold(hold("Tora", 15))
        self.assertAlmostEqual(trig.progress, 14 / 30, delta=0.05)

    def test_flicker_tolerated(self):
        frames = (hold("Tora", 10) + hold(None, 3) + hold("Tora", 10) + ["Ushi"] * 2 + hold("Tora", 15))
        fired, _ = run_hold(frames)
        self.assertEqual(len(fired), 1)

    def test_long_gap_restarts_hold(self):
        frames = hold("Tora", 20) + hold(None, 15) + hold("Tora", 20)  # 2x 0.67s, jeda 0.5s
        fired, _ = run_hold(frames)
        self.assertEqual(fired, [])

    def test_other_seal_ignored(self):
        fired, _ = run_hold(hold("Inu", 90))
        self.assertEqual(fired, [])

    def test_selected_seal(self):
        fired, _ = run_hold(hold("Inu", 40), trig=HoldTrigger(seal="Inu"))
        self.assertEqual(len(fired), 1)

    def test_must_release_before_next_toggle(self):
        # tahan 10 detik terus = hanya 1 kali, walau cooldown 2 detik sudah lewat
        fired, _ = run_hold(hold("Tora", 300))
        self.assertEqual(len(fired), 1)

    def test_cooldown_blocks_quick_retrigger(self):
        # terpicu di 1.0s, lepas 0.5s, tahan lagi: harus menunggu cooldown (2s) habis
        frames = hold("Tora", 31) + hold(None, 15) + hold("Tora", 90)
        fired, _ = run_hold(frames)
        self.assertEqual(len(fired), 2)
        # cooldown habis di ~3.0s, lalu butuh tahan 1s lagi -> ~4.0s
        self.assertGreaterEqual(fired[1], 3.9)

    def test_toggle_twice_after_cooldown(self):
        frames = hold("Tora", 35) + hold(None, 75) + hold("Tora", 35)
        fired, _ = run_hold(frames)
        self.assertEqual(len(fired), 2)

    def test_custom_hold_time(self):
        fired, _ = run_hold(hold("Tora", 60), trig=HoldTrigger(hold_s=1.5))
        self.assertEqual(len(fired), 1)
        self.assertAlmostEqual(fired[0], 1.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
