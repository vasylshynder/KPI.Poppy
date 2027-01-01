#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тести side_reference.py і еталону в replay.py (без камери, телефона й MediaPipe).
Запуск: python -m unittest -v tests.test_side_reference"""
import csv, json, math, os, subprocess, sys, tempfile, unittest
from unittest import mock
import cv2
import numpy as np
from scipy.io import wavfile
import replay
import session as rs2
import side_reference as sr

SR = sr.AUDIO_SR


def tone(seconds, at, hz=sr.BEEP_HZ, dur=0.3, noise=0.05, seed=0):
    """Шум + тон hz тривалістю dur з секунди at."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, noise, int(seconds * SR)).astype(np.float32)
    n = np.arange(int(dur * SR))
    x[int(at * SR):int(at * SR) + len(n)] += 0.3 * np.sin(2 * np.pi * hz * n / SR)
    return x


def landmarks(flex, elbow=0.0, size=(1, 1)):
    """33 точки збоку: плече над стегном, рука під кутом flex до тулуба, лікоть зігнутий на elbow.
    Кути задані в пікселях кадру size=(w, h); координати, як у MediaPipe, - частки w і h."""
    xy = np.zeros((33, 3), np.float32)
    sh, hip = np.array([0.5, 0.4]), np.array([0.5, 0.8])
    up = np.radians(flex)
    upper = np.array([math.sin(up), math.cos(up)])          # 0° = вниз (вісь y кадру вниз)
    fore_a = up + np.radians(elbow)
    fore = np.array([math.sin(fore_a), math.cos(fore_a)])
    for side in sr.ARMS.values():
        s, e, w, h = side
        xy[s, :2], xy[h, :2] = sh, hip
        xy[e, :2] = sh + 0.15 * upper
        xy[w, :2] = xy[e, :2] + 0.15 * fore
    xy[:, 0] /= size[0] / max(size)
    xy[:, 1] /= size[1] / max(size)
    return xy


class BeepTest(unittest.TestCase):
    def test_finds_tone(self):
        self.assertAlmostEqual(sr.find_beep(tone(10, 4.25)), 4.25, delta=0.02)

    def test_loud_noise_is_not_a_beep(self):
        x = tone(10, 4.25, noise=0.05)
        x[SR * 6:SR * 7] += np.random.default_rng(1).normal(0, 0.8, SR).astype(np.float32)
        self.assertAlmostEqual(sr.find_beep(x), 4.25, delta=0.02)

    def test_no_tone(self):
        self.assertIsNone(sr.find_beep(tone(10, 4.25, hz=500)))
        self.assertIsNone(sr.find_beep(tone(10, 4.25, dur=0.03)))     # коротке клацання
        self.assertIsNone(sr.find_beep(np.zeros(SR // 2, np.float32)))


class AngleTest(unittest.TestCase):
    def test_angles(self):
        vis = np.ones(33)
        for flex, elbow in ((0, 0), (45, 0), (90, 0), (135, 0), (0, 90), (20, 45)):
            got = sr.arm_angles(landmarks(flex, elbow)[:, :2], vis, "Left")
            self.assertAlmostEqual(got[0], flex, delta=0.05)          # float32
            self.assertAlmostEqual(got[1], elbow, delta=0.05)

    def test_hidden_arm(self):
        vis = np.ones(33); vis[13] = 0.2                          # лівий лікоть
        self.assertIsNone(sr.arm_angles(landmarks(90)[:, :2], vis, "Left"))
        self.assertIsNotNone(sr.arm_angles(landmarks(90)[:, :2], vis, "Right"))

    def test_side_ratio(self):
        xy = landmarks(0)[:, :2]
        self.assertLess(sr.side_ratio(xy), 0.05)
        xy[11, 0], xy[12, 0] = 0.4, 0.6                           # плечі розійшлись - вигляд спереду
        self.assertGreater(sr.side_ratio(xy), sr.SIDE_RATIO_MAX)

    def test_measurable(self):
        self.assertEqual([sr.measurable(p) for p in ("rest", "front45", "elbow90", "side90",
                                                     "calib_t")], [True, True, True, False, False])


class ReplayReferenceTest(unittest.TestCase):
    def test_reference(self):
        refs = {("front90", "1"): (74.4, 8.0)}
        self.assertEqual(replay.reference("front90", "1", refs), [74.4, 0, 8.0, "side"])
        self.assertEqual(replay.reference("front90", "2", refs), [90, 0, 0, "nominal"])
        self.assertEqual(replay.reference("side90", "1", refs), [0, 90, 0, "nominal"])

    def test_load_skips_unmeasurable(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "reference.csv"), "w", newline="", encoding="utf-8") as f:
                out = csv.writer(f); out.writerow(sr.REF_FIELDS)
                out.writerow(["front90", 1, "Left", 1, 74.4, 8, 2, 1, 100, 0.05])
                out.writerow(["side90", 1, "Left", 0, 30, 5, 2, 1, 100, 0.05])
                out.writerow(["elbow90", 1, "Left", 1, "", "", "", "", 0, ""])
            self.assertEqual(replay.load_reference(d), {("front90", "1"): (74.4, 8.0)})
            self.assertEqual(replay.load_reference(os.path.join(d, "немає")), {})


class EndToEndTest(unittest.TestCase):
    """Сесія: сигнал на t_mono=100; front90 тримають 103..108, elbow90 - 111..116, side90 - 119..124.
    Бічне відео (mp4 з h264 і звуком, як з телефона): сигнал на 2,0 с, тож утримання - 5..10,
    13..18 і 21..26 с. Яскравість кадру кодує утримання, а підмінений детектор
    перетворює її на кут: зсув синхронізації дав би чужі кути."""
    FPS, SECONDS, BEEP = 30, 28, 2.0
    HOLDS = [("front90", 103.0, 60), ("elbow90", 111.0, 120), ("side90", 119.0, 180)]

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cwd = tmp.name
        folder = os.path.join(cls.cwd, "data", "p1", "c")
        os.makedirs(folder)
        with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"sync_t_mono": 100.0}, f)
        with open(os.path.join(folder, "session_frames.csv"), "w", newline="", encoding="utf-8") as f:
            out = csv.writer(f); out.writerow(rs2.FIELDS)
            for i in range(30 * 26):
                t = 100.0 + i / 30
                pose = next((p for p, lo, _ in cls.HOLDS if lo <= t < lo + 5), "")
                out.writerow([i, f"{t:.6f}", "", pose, 1 if pose else 0,
                              "hold" if pose else "wait", 1])
        # відео
        avi, wav = os.path.join(cls.cwd, "v.avi"), os.path.join(cls.cwd, "a.wav")
        cls.video = os.path.join(cls.cwd, "side.mp4")
        writer = cv2.VideoWriter(avi, cv2.VideoWriter_fourcc(*"MJPG"), cls.FPS, (320, 240))
        for i in range(cls.FPS * cls.SECONDS):
            t_mono = 100.0 + i / cls.FPS - cls.BEEP
            level = next((v for _, lo, v in cls.HOLDS if lo <= t_mono < lo + 5), 0)
            writer.write(np.full((240, 320, 3), level, np.uint8))
        writer.release()
        wavfile.write(wav, SR, (tone(cls.SECONDS, cls.BEEP) * 32767).astype(np.int16))
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", avi, "-i", wav,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", cls.video],
                       check=True)
        cls.folder = folder

    def run_main(self, *extra):
        class FakeDetector:
            def process(self, frame):
                level = float(frame.mean())
                if level < 30:
                    return None
                flex = {60: 80.0, 120: 15.0, 180: 40.0}[min((60, 120, 180),
                                                           key=lambda v: abs(v - level))]
                elbow = 85.0 if flex == 15.0 else 5.0
                return {"img": landmarks(flex, elbow, (320, 240)), "vis": np.ones(33, np.float32)}

            def close(self):
                pass

        old = os.getcwd()
        os.chdir(self.cwd)
        self.addCleanup(os.chdir, old)
        argv = ["side_reference.py", "p1", "c", "--video", self.video, *extra]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(sr.detectors, "PoseDetector", FakeDetector), \
                mock.patch("builtins.print"):
            sr.main()
        with open(os.path.join(self.folder, "reference.csv"), encoding="utf-8") as f:
            rows = {r["pose"]: r for r in csv.DictReader(f)}
        with open(os.path.join(self.folder, "reference_meta.json"), encoding="utf-8") as f:
            return rows, json.load(f)

    def check(self, rows):
        self.assertEqual(list(rows), ["front90", "elbow90", "side90"])
        self.assertAlmostEqual(float(rows["front90"]["ref_flex"]), 80.0, delta=0.1)
        self.assertAlmostEqual(float(rows["elbow90"]["ref_flex"]), 15.0, delta=0.1)
        self.assertAlmostEqual(float(rows["elbow90"]["ref_elbow"]), 85.0, delta=0.1)
        self.assertEqual([rows[p]["measurable"] for p in rows], ["1", "1", "0"])
        for r in rows.values():
            self.assertAlmostEqual(int(r["frames"]), 4 * self.FPS, delta=3)   # 5 с - 2 * 0,5 с
            self.assertEqual(float(r["flex_iqr"]), 0.0)                       # жодного чужого кадру

    def test_audio_sync(self):
        rows, meta = self.run_main()
        self.assertAlmostEqual(meta["beep_at_s"], self.BEEP, delta=0.03)
        self.assertEqual(meta["beep_source"], "audio")
        self.check(rows)
        self.assertTrue(os.path.exists(os.path.join(self.folder, "side_check.jpg")))

    def test_manual_sync(self):
        rows, meta = self.run_main("--beep-at", "2.0", "--arm", "Right")
        self.assertEqual((meta["beep_source"], meta["arm"]), ("manual", "Right"))
        self.check(rows)


if __name__ == "__main__":
    unittest.main()
