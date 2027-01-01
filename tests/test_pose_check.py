#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тести перевірки поз у session.py і pose_ok у replay.py (без камери й MediaPipe).
Запуск: python -m unittest -v tests.test_pose_check"""
import csv, math, os, tempfile, unittest
from unittest import mock
import numpy as np
import replay
import session as pc


def person(flex=0, side=0, elbow=0, tilt=0):
    """33 точки в пікселях, вигляд спереду без перспективи. Тулуб 200 px, плече й передпліччя по 100.
    flex - вперед (на камеру, тож видно лише висоту), side - вбік, elbow - згин уперед."""
    def seg(f, s):
        f, s = math.radians(f), math.radians(s)
        return np.array([math.sin(s), math.cos(s) * math.cos(f)]) * 100
    xy = np.zeros((33, 2))
    # на дзеркальному кадрі точка 11 праворуч чи ліворуч - байдуже, геометрія сама знаходить "назовні"
    for sign, (s, e, w, h) in ((1, (11, 13, 15, 23)), (-1, (12, 14, 16, 24))):
        xy[s], xy[h] = (400 + 60 * sign, 200), (400 + 60 * sign, 400)
        xy[e] = xy[s] + seg(flex, side) * [sign, 1]
        xy[w] = xy[e] + seg(flex + elbow, side) * [sign, 1]
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    return (xy - 400) @ np.array([[c, s], [-s, c]]) + 400


def verdict(pose, **kw):
    got = []
    for arm in ("Left", "Right"):
        g, rest, t = (pc.arm_geometry(person(**k), arm) for k in (kw, {}, {"side": 90}))
        got.append(pc.check(pose, g, rest, t))
    assert abs(got[0][2] - got[1][2]) < 1e-3, "руки симетричні"
    return got[0]


class CheckTest(unittest.TestCase):
    POSES = {"rest": {}, "calib_t": {"side": 90}, "side45": {"side": 45}, "side90": {"side": 90},
             "side135": {"side": 135}, "front45": {"flex": 45}, "front90": {"flex": 90},
             "front135": {"flex": 135}, "elbow45": {"elbow": 45}, "elbow90": {"elbow": 90}}

    def test_correct_poses(self):
        for pose, kw in self.POSES.items():
            for tilt in (0, 8, -8):                       # нахилена камера не заважає
                with self.subTest(pose=pose, tilt=tilt):
                    _, target, angle, bad = verdict(pose, **kw, tilt=tilt)
                    self.assertEqual(bad, "")
                    self.assertAlmostEqual(angle, target, delta=0.1)

    def test_wrong_angle(self):
        for pose, kw in (("side90", {"side": 60}), ("side135", {"side": 110}),
                         ("front90", {"flex": 60}), ("front45", {"flex": 80}),
                         ("elbow90", {"elbow": 50}), ("rest", {"side": 45})):
            with self.subTest(pose=pose):
                self.assertNotEqual(verdict(pose, **kw)[3], "")

    def test_wrong_direction(self):
        for pose, kw in (("side45", {"flex": 45}), ("side90", {"flex": 90}),
                         ("front90", {"side": 90}), ("front45", {"side": 45}),
                         ("rest", {"flex": 60}), ("elbow90", {"side": 90})):
            with self.subTest(pose=pose):
                self.assertNotEqual(verdict(pose, **kw)[3], "")

    def test_kind(self):
        self.assertEqual(verdict("side90", side=90)[0], "measured")
        self.assertEqual(verdict("front90", flex=90)[0], "estimate")

    def test_unknown_pose(self):
        with self.assertRaises(ValueError):
            verdict("jump")


class CacheTest(unittest.TestCase):
    def test_cache_depends_on_model(self):
        with mock.patch.object(replay.detectors, "POSE_MODEL_FILE", os.path.join("x", "pose_landmarker_lite.task")):
            lite = replay.cache_path("rest_r1")
        self.assertEqual(lite, "rest_r1_lite_raw.npy")
        self.assertEqual(replay.cache_path("rest_r1"), "rest_r1_full_raw.npy")


class CalibrationTest(unittest.TestCase):
    def calibrate(self, elbow):
        """Калібрування replay.py, коли пряму руку модель бачить зігнутою на elbow."""
        raw = {"calib_rest": (5.0, 10.0, elbow), "calib_t": (5.0, 78.0, 30.0)}
        detect = lambda name, fps: [{"pose": os.path.basename(name)[:-3]}] * 5
        def analyze(pose, apply_cal):
            return {s: dict(zip(("flex", "abduct", "elbow"), raw[pose]), visible=True)
                    for s in ("Left", "Right")}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(replay, "detect", detect), \
                mock.patch.object(replay.angles, "analyze_pose", analyze):
            return replay.calibration(d, 21.0)

    def test_straight_arm_accepted_bent_rejected(self):
        self.assertEqual(set(self.calibrate(35.5)), {"Left", "Right"})   # як у записі laptop2
        self.assertEqual(self.calibrate(65.0), {})


class ReplayPoseOkTest(unittest.TestCase):
    def test_load(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(replay.load_pose_ok(d), {})
            with open(os.path.join(d, "pose_check.csv"), "w", newline="", encoding="utf-8") as f:
                out = csv.DictWriter(f, pc.CHECK_FIELDS)
                out.writeheader()
                out.writerow({"pose": "side45", "repeat": 1, "side": "Left", "ok": 0})
                out.writerow({"pose": "side45", "repeat": 1, "side": "Right", "ok": 1})
            self.assertEqual(replay.load_pose_ok(d), {("side45", "1", "Left"): "0",
                                                      ("side45", "1", "Right"): "1"})


if __name__ == "__main__":
    unittest.main()
