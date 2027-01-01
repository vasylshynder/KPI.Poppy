#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тести потоків камери й моделі (без камери, моделей і робота).
Запуск: python -m unittest -v tests.test_pipeline"""
import threading, time, unittest
import numpy as np
from unittest import mock
from movement_tracker import hands
from movement_tracker.pipeline import Pipeline


class FakeCamera:
    """Кадри 0, 1, 2...; gate - чекати дозволу перед кожним кадром."""
    def __init__(self, n, gate=None):
        self.n, self.i, self.gate = n, 0, gate

    def read(self):
        if self.gate:
            self.gate.acquire()
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, np.full((2, 3), self.i - 1, np.uint8)


class PipelineTest(unittest.TestCase):
    def run_all(self, p):
        got = []
        p.start()
        self.addCleanup(p.stop)
        while not p.finished:
            r = p.get(1.0)
            if r is not None:
                got.append(r)
        return got

    def test_every_frame_when_model_keeps_up(self):
        gate = threading.Semaphore(1)
        p = Pipeline(FakeCamera(5, gate), lambda f: int(f[0, 0]) * 10)
        p.start(); self.addCleanup(p.stop)
        got = []
        while not p.finished:
            r = p.get(1.0)
            if r is not None:
                got.append((int(r.frame[0, 0]), r.data)); gate.release()
        self.assertEqual(got, [(i, i * 10) for i in range(5)])

    def test_slow_model_skips_old_frames_and_keeps_order(self):
        """Модель повільна: старі кадри пропущено, порядок збережено, останній кадр не загублено."""
        got = [int(r.frame[0, 0]) for r in
               self.run_all(Pipeline(FakeCamera(50), lambda f: time.sleep(0.02)))]
        self.assertLess(len(got), 50)
        self.assertEqual(got, sorted(set(got)))
        self.assertEqual(got[-1], 49)

    def test_mirror(self):
        class Cam(FakeCamera):
            def read(self):
                ok, f = super().read()
                return ok, f if f is None else np.array([[1, 2, 3]], np.uint8)
        for mirror, row in ((True, [3, 2, 1]), (False, [1, 2, 3])):
            got = self.run_all(Pipeline(Cam(1), lambda f: None, mirror=mirror))
            self.assertEqual(got[0].frame[0].tolist(), row)

    def test_model_error_reaches_main_thread(self):
        p = Pipeline(FakeCamera(3), lambda f: 1 / 0)
        p.start(); self.addCleanup(p.stop)
        with self.assertRaises(ZeroDivisionError):
            p.get(2.0)

    def test_stop(self):
        """Потоки зупиняються; камера, що зависла, не блокує вихід, але про це повідомлено."""
        p = Pipeline(FakeCamera(10 ** 9), lambda f: None)
        p.start()
        self.assertTrue(p.stop())
        gate = threading.Semaphore(0)
        p = Pipeline(FakeCamera(1, gate), lambda f: None)
        p.start()
        self.assertFalse(p.stop(timeout=0.1))
        gate.release()
        self.assertTrue(Pipeline(FakeCamera(1), lambda f: None).stop())      # не запускали


class HandSearchTest(unittest.TestCase):
    """Детектор повертає номер кадру, тож видно, коли справді шукали."""
    HIDDEN = {"Left": {"upper": False}, "Right": {"upper": True}}
    SEEN = {"Left": {"upper": True}, "Right": {"upper": True}}

    def play(self, every, poses):
        det = mock.Mock(); det.process.side_effect = lambda frame: [frame]
        s = hands.HandSearch(det)
        with mock.patch.object(hands, "HANDS_EVERY", every):
            return [s.process(i, p) for i, p in enumerate(poses)]

    def test_every_nth_frame_last_result_between(self):
        for every, want in ((1, [0, 1, 2, 3, 4]), (2, [0, 0, 2, 2, 4]), (3, [0, 0, 0, 3, 3])):
            self.assertEqual(self.play(every, [self.HIDDEN] * 5), [[w] for w in want])
        self.assertEqual(self.play(2, [None] * 3), [[0], [0], [2]])

    def test_search_at_once_when_arm_disappears(self):
        h, s = self.HIDDEN, self.SEEN
        self.assertEqual(self.play(3, [h, s, h, h, s, h]), [[0], [], [2], [2], [], [5]])


if __name__ == "__main__":
    unittest.main()
