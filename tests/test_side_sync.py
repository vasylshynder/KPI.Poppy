#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тести side_sync.py (без відео). Запуск: python -m unittest -v tests.test_side_sync"""
import unittest
import numpy as np
import side_sync as s


def height(t):
    """Висота зап'ястя: неперіодичні підйоми рук."""
    return sum(np.exp(-((t - c) / 2) ** 2) * h for c, h in
               ((10, 1), (23, 2), (41, .7), (52, 1.6), (75, 1.1), (83, 2.1), (104, 1.4), (121, .9)))


class OffsetTest(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(0, 130, .13)

    def check(self, a, b, offset):
        side = np.arange(a, b, .17)                       # час бічного відео
        noise = np.random.default_rng(1).normal(0, .05, len(side))
        lag, corr, lead = s.find_offset(self.t, height(self.t), side, 1.2 * height(side + offset) + noise)
        self.assertAlmostEqual(lag, offset, delta=.1)
        self.assertTrue(s.reliable((lag, corr, lead)))

    def test_whole_video(self):
        self.check(0, 128, 1.6)                           # телефон увімкнули після сигналу
        self.check(0, 150, -23.6)                         # і задовго до нього

    def test_piece(self):
        self.check(0, 40, 70)

    def test_pause_is_noticed(self):
        side = np.arange(0, 118, .17)
        same = height(side + 1.6)
        paused = height(side + np.where(side < 70, 1.6, 10))
        ok = s.local_match(self.t, height(self.t), side, same, 1.6)
        bad = s.local_match(self.t, height(self.t), side, paused, 1.6)
        self.assertGreater(min(c for _, c in ok), s.MIN_LOCAL)
        self.assertLess(min(c for t, c in bad if t > 70), s.MIN_LOCAL)
        self.assertGreater(min(c for t, c in bad if t < 50), s.MIN_LOCAL)

    def test_search_limits(self):
        side = np.arange(0, 40, .17)
        got = s.find_offset(self.t, height(self.t), side, height(side + 10), 1.6, 61.6)
        self.assertAlmostEqual(got[0], 10, delta=.1)

    def test_unrelated_motion_is_not_accepted(self):
        side = np.arange(0, 60, .17)
        got = s.find_offset(self.t, height(self.t), side, np.sin(side * 1.3))
        self.assertFalse(s.reliable(got))

    def test_too_short(self):
        self.assertIsNone(s.find_offset(self.t, height(self.t), np.arange(0, 5, .1), np.arange(0, 5, .1)))


class ParseTest(unittest.TestCase):
    def test_parse_video(self):
        inf = float("inf")
        for text, want in (("raw/a.mov", ("raw/a.mov", 0, inf, None)), ("a.mov=-1.6", ("a.mov", 0, inf, -1.6)),
                           ("a.mov@293.8-", ("a.mov", 293.8, inf, None)),
                           (r"D:\my-dir\a.mov@0-293.8=4.5", (r"D:\my-dir\a.mov", 0, 293.8, 4.5))):
            self.assertEqual(s.parse_video(text), want)


if __name__ == "__main__":
    unittest.main()
