#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тести калібрування hand_tracker.py (без камери, звуку й робота).
Запуск: python -m unittest -v test_calibration"""
import unittest
from unittest import mock
import numpy as np
import hand_tracker as ht

DOWN, T, BENT = (5.0, 10.0, 30.0), (5.0, 80.0, 28.0), (5.0, 10.0, 70.0)


class CalibratorTest(unittest.TestCase):
    def setUp(self):
        for target, value in ((ht, {"save_calib": mock.DEFAULT, "_beep": mock.DEFAULT}),):
            p = mock.patch.multiple(target, **value)
            self.mocks = p.start(); self.addCleanup(p.stop)
        p = mock.patch.dict(ht.CALIB, clear=True); p.start(); self.addCleanup(p.stop)
        p = mock.patch.object(ht.time, "time", lambda: self.now); p.start(); self.addCleanup(p.stop)
        self.now = 100.0
        self.c = ht.Calibrator()
        self.c.start()

    def play(self, pose, limit=60):
        """pose(етап, номер спроби) -> кути обох рук або None. Повертає пройдені етапи."""
        seen, end = [self.c.stage], self.now + limit
        while self.c.stage != "idle" and self.now < end:
            self.now += 0.1
            a = pose(self.c.stage, self.c._try)
            raw = a and {s: dict(zip(("flex", "abduct", "elbow"), a), visible=True)
                         for s in ("Left", "Right")}
            self.c.update(raw, self.now)
            if self.c.stage != seen[-1]:
                seen.append(self.c.stage)
        return seen

    def test_success(self):
        seen = self.play(lambda st, n: T if st in ("tprep", "tpose") else DOWN)
        self.assertEqual(seen, ["prep", "rest", "tprep", "tpose", "idle"])
        self.assertEqual(ht.CALIB["Left"]["abduct_t"], 80.0)
        self.assertEqual(ht.CALIB["Right"]["elbow_rest"], 30.0)
        self.mocks["save_calib"].assert_called_once()
        self.assertIn("готове", self.c.lines(self.now)[0])
        self.assertEqual(self.c.lines(self.now + 60), [])

    def test_retry_then_success(self):
        """Перша спроба - без T-пози, друга правильна."""
        self.play(lambda st, n: T if n and st in ("tprep", "tpose") else DOWN)
        self.assertEqual(self.c._try, 2)
        self.assertEqual(set(ht.CALIB), {"Left", "Right"})

    def test_gives_up_and_keeps_old(self):
        ht.CALIB["Left"] = {"old": 1}
        for bad in (lambda st, n: DOWN, lambda st, n: None,
                    lambda st, n: T if st == "tpose" else BENT):
            self.c.start()
            self.play(bad)
            self.assertEqual((self.c.stage, self.c._try), ("idle", ht.Calibrator.MAX_TRIES))
            self.assertIn("не вдалося", self.c.lines(self.now)[0])
        self.assertEqual(ht.CALIB, {"Left": {"old": 1}})
        self.mocks["save_calib"].assert_not_called()

    def test_moving_during_pause_does_not_matter(self):
        self.play(lambda st, n: {"tpose": T, "rest": DOWN}.get(st, BENT))
        self.assertEqual(self.c._try, 1)
        self.assertEqual(ht.CALIB["Left"]["flex_rest"], 5.0)

    def test_draw(self):
        frame = np.zeros((600, 800, 3), np.uint8)
        ht.draw_calib(frame, self.c)
        self.assertGreater(frame[:100].max(), 0)
        self.assertEqual(frame[200:].max(), 0)


class SoundTest(unittest.TestCase):
    def test_sound_is_optional(self):
        """Зі звуком _beep запускає потік із сигналом, з --no-sound - ні."""
        for sound in (True, False):
            with mock.patch.object(ht, "SOUND", sound), \
                    mock.patch.object(ht.threading, "Thread") as thread:
                ht._beep(1)
            self.assertEqual(thread.called, sound)


if __name__ == "__main__":
    unittest.main()
