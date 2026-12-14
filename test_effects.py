"""Unit test efek full & opsi efek. Jalankan: .venv/bin/python -m unittest -v"""
import unittest

import numpy as np

from effects import (GrainBank, GrainEstimator, LightMatcher, compose_full, far_from_person, full_weight,
                     realistic_plate, resolve_effect, toggle_effect)


def scene(h=180, w=320, seed=0):
    """Plate bertekstur + frame live dengan 'orang' (kotak oranye) dan 'bayangan' (area gelap)."""
    rng = np.random.default_rng(seed)
    plate = np.clip(rng.normal(120, 25, (h, w, 3)), 0, 255).astype(np.uint8)
    frame = plate.copy()
    frame[40:160, 130:190] = (40, 120, 230)              # orang
    frame[120:180, 190:260] = (frame[120:180, 190:260] * 0.6).astype(np.uint8)  # bayangan di dinding
    frame[60:80, 110:130] = (0, 255, 0)                   # benda yang dipegang (di luar mask)
    mask = np.zeros((h, w), bool)
    mask[40:160, 130:190] = True
    return plate, frame, mask


class TestEffectOption(unittest.TestCase):
    def test_resolve(self):
        self.assertEqual(resolve_effect("full"), "full")
        self.assertEqual(resolve_effect("FULL"), "full")
        self.assertEqual(resolve_effect("penuh"), "full")
        self.assertEqual(resolve_effect("segmen"), "segmen")
        self.assertEqual(resolve_effect("segment"), "segmen")
        with self.assertRaises(ValueError):
            resolve_effect("kabut")

    def test_toggle(self):
        self.assertEqual(toggle_effect("full"), "segmen")
        self.assertEqual(toggle_effect("segmen"), "full")
        self.assertEqual(toggle_effect(toggle_effect("full")), "full")


class TestFullWeight(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(full_weight(0.0), 0.0)
        self.assertEqual(full_weight(1.0), 1.0)
        self.assertEqual(full_weight(0.3), 0.0)   # awal transisi: hanya fade per-piksel

    def test_monotonic(self):
        ws = [full_weight(a / 100) for a in range(101)]
        self.assertTrue(all(b >= a for a, b in zip(ws, ws[1:])))


class TestComposeFull(unittest.TestCase):
    def test_invisible_output_is_exactly_plate(self):
        plate, frame, _ = scene()
        out = compose_full(frame, plate, frame, 1.0)
        # tidak ada orang, bayangan, atau benda yang dipegang
        self.assertTrue(np.array_equal(out, plate))

    def test_visible_output_is_live(self):
        plate, frame, _ = scene()
        out = compose_full(frame, plate, frame, 0.0)
        self.assertTrue(np.array_equal(out, frame))

    def test_midway_is_between(self):
        plate, frame, _ = scene()
        out = compose_full(frame, plate, frame, 0.8).astype(int)
        d_live = np.abs(out - frame.astype(int)).mean()
        d_plate = np.abs(out - plate.astype(int)).mean()
        self.assertGreater(d_live, 0)
        self.assertGreater(d_plate, 0)


class TestFarFromPerson(unittest.TestCase):
    def test_background_confidence_floor_counts_as_far(self):
        # model sering memberi ~0.08 di background: harus tetap dianggap "jauh dari orang"
        m = np.full((180, 320), 0.08, np.float32)
        m[40:160, 130:190] = 0.95
        far = far_from_person(m, 10)
        self.assertGreater(far.mean(), 0.6)
        self.assertFalse(far[100, 160])          # badan
        self.assertFalse(far[100, 195])          # dekat badan (dilebarkan)
        self.assertTrue(far[10, 10])             # pojok ruangan


class TestLightMatcher(unittest.TestCase):
    def test_darker_room_lowers_gain(self):
        plate, frame, mask = scene()
        live = (frame * 0.8).astype(np.uint8)  # lampu meredup
        lm = LightMatcher(smooth=0.0)
        g = lm.update(live, plate, ~mask)
        self.assertTrue(np.all(g < 0.9) and np.all(g > 0.7), g)

    def test_gain_clamped(self):
        plate, frame, mask = scene()
        lm = LightMatcher(smooth=0.0)
        g = lm.update(np.zeros_like(frame), plate, ~mask)
        self.assertTrue(np.allclose(g, lm.lo))

    def test_smoothing_is_gradual(self):
        plate, frame, mask = scene()
        lm = LightMatcher()  # smooth 0.85
        g = lm.update((frame * 0.8).astype(np.uint8), plate, ~mask)
        self.assertTrue(np.all(g > 0.95), g)  # satu frame saja hanya geser sedikit

    def test_too_little_clean_area_keeps_gain(self):
        plate, frame, _ = scene()
        lm = LightMatcher(smooth=0.0)
        tiny = np.zeros(frame.shape[:2], bool)
        tiny[0:2, 0:2] = True
        g = lm.update((frame * 0.5).astype(np.uint8), plate, tiny)
        self.assertTrue(np.allclose(g, 1.0))

    def test_applied_to_plate(self):
        plate = np.full((10, 10, 3), 100, np.uint8)
        out = realistic_plate(plate, np.array([0.8, 1.0, 1.2], np.float32), 0.0, None)
        self.assertEqual(tuple(out[0, 0]), (80, 100, 120))


class TestGrain(unittest.TestCase):
    def test_estimates_sensor_noise(self):
        rng = np.random.default_rng(1)
        base = np.full((360, 640, 3), 128, np.float32)
        for true_sigma in (1.5, 3.0):
            noisy = np.clip(base + rng.normal(0, true_sigma, (360, 640, 1)), 0, 255).astype(np.uint8)
            est = GrainEstimator(smooth=0.0).measure(noisy)
            self.assertAlmostEqual(est, true_sigma, delta=0.5 * true_sigma)

    def test_grain_matches_live_after_calibration(self):
        # live = plate + noise sensor; plate (median) hampir tanpa noise
        rng = np.random.default_rng(2)
        plate = np.clip(rng.normal(120, 20, (180, 320, 3)), 0, 255).astype(np.uint8)
        plate = np.ascontiguousarray(np.repeat(plate[:, :, :1], 3, axis=2))
        import cv2
        plate = cv2.GaussianBlur(plate, (5, 5), 0)
        live = np.clip(plate + rng.normal(0, 2.5, (180, 320, 1)) + 0.5, 0, 255).astype(np.uint8)
        est = GrainEstimator(smooth=0.0)
        est.measure(live)
        bank = GrainBank(180, 320, n=2, seed=3)
        sig = est.sigma_to_add(est.hp_sigma(plate), bank.unit_hp())
        out = realistic_plate(plate, None, sig, bank)
        self.assertAlmostEqual(est.hp_sigma(out), est.hp_sigma(live), delta=0.25 * est.hp_sigma(live))

    def test_no_grain_needed_when_plate_already_noisy(self):
        est = GrainEstimator(init_sigma=1.0)
        self.assertEqual(est.sigma_to_add(plate_hp=1.5, unit_hp=1.0), 0.0)

    def test_grain_added_with_matching_strength(self):
        plate = np.full((180, 320, 3), 128, np.uint8)
        out = realistic_plate(plate, None, 2.0, GrainBank(180, 320, n=2, seed=0))
        diff = out.astype(np.float32) - 128
        self.assertAlmostEqual(abs(diff.mean()), 0, delta=0.2)
        self.assertGreater(diff.std(), 1.5)
        self.assertLess(diff.std(), 3.0)

    def test_grain_changes_every_frame(self):
        plate = np.full((90, 160, 3), 128, np.uint8)
        bank = GrainBank(90, 160, n=3, seed=0)
        a = realistic_plate(plate, None, 2.0, bank)
        b = realistic_plate(plate, None, 2.0, bank)
        self.assertFalse(np.array_equal(a, b))

    def test_no_grain_no_light_is_exact_plate(self):
        plate, _, _ = scene()
        self.assertTrue(np.array_equal(realistic_plate(plate, None, 0.0, None), plate))


if __name__ == "__main__":
    unittest.main()
