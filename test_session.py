#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тести запису й нарізки в session.py і set_language (без камери, V-REP і мікрофона).
Запуск: python -m unittest -v test_session     (або: pytest test_session.py)"""
import csv, glob, json, os, subprocess, sys, tempfile, unittest
from unittest import mock
import cv2
import numpy as np
import session as rs2
import voice_commands

HERE = os.path.dirname(os.path.abspath(__file__))
FPS, SECONDS = 30, 60


def make_video(path):
    """60 с кольорових кадрів із номером кадру."""
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (320, 180))
    for i in range(FPS * SECONDS):
        frame = np.full((180, 320, 3), (i % 256, i // 8 % 256, 128), np.uint8)
        cv2.putText(frame, str(i), (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
        out.write(frame)
    out.release()


def run(cwd, script, *args):
    return subprocess.run([sys.executable, os.path.join(HERE, script), *args], cwd=cwd,
                          capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_video(path):
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return frames
        frames.append(frame)


class SessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cwd = tmp.name
        video = os.path.join(cls.cwd, "synthetic.avi")
        make_video(video)
        # 3 с синхронізації + 11 поз по 5 с = 58 с
        cls.rec = run(cls.cwd, "session.py", "p1", "full", "--only", "record", "--dry-run", video,
                      "--repeats", "1", "--transition", "2", "--hold", "3", "--seed", "7",
                      "--lux", "300")
        # повна сесія довша за відео: воно закінчиться посеред пози
        cls.rec_cut = run(cls.cwd, "session.py", "p1", "cut", "--only", "record", "--dry-run", video)
        cls.split = run(cls.cwd, "session.py", "p1", "full", "--only", "split")
        cls.folder = os.path.join(cls.cwd, "data", "p1", "full")
        cls.rows = read_csv(os.path.join(cls.folder, "session_frames.csv"))
        cls.clips = sorted(glob.glob(os.path.join(cls.cwd, "data", "*", "*", "*.avi")))

    def test_scripts_succeed(self):
        for p in (self.rec, self.rec_cut, self.split):
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_rows_match_video(self):
        n = len(read_video(os.path.join(self.folder, "raw", "session.avi")))
        self.assertEqual(len(self.rows), n)
        self.assertEqual(n, 58 * FPS + 12)                  # + по кадру wait до і після кожної пози
        self.assertEqual([int(r["frame_id"]) for r in self.rows], list(range(n)))

    def test_video_ends_early(self):
        folder = os.path.join(self.cwd, "data", "p1", "cut")
        rows = read_csv(os.path.join(folder, "session_frames.csv"))
        self.assertEqual(len(rows), FPS * SECONDS)          # жодного кадру входу не загублено
        self.assertEqual(len(read_video(os.path.join(folder, "raw", "session.avi"))), len(rows))
        self.assertEqual(rows[-1]["valid"], "0")            # обірвана поза не потрапить у кліпи
        with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
            self.assertFalse(json.load(f)["completed"])

    def test_meta(self):
        with open(os.path.join(self.folder, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.assertTrue(meta["completed"])
        self.assertAlmostEqual(meta["fps_measured"], FPS, delta=0.01)
        self.assertAlmostEqual(meta["sync_t_mono"], float(self.rows[0]["t_mono"]), places=5)
        self.assertEqual((meta["resolution"], meta["lux_chest"]), ([320, 180], 300))

    def test_clips(self):
        names = {os.path.basename(c)[:-4] for c in self.clips}
        self.assertEqual(names, {p + "_r1" for p in rs2.POSES})   # session.avi у glob не потрапив
        total = 0
        for clip in self.clips:
            times = read_csv(clip[:-4] + "_time.csv")
            self.assertEqual({r["phase"] for r in times}, {"transition", "hold"})
            self.assertEqual(float(times[0]["t"]), 0.0)
            frames = read_video(clip)
            self.assertEqual(len(frames), len(times))
            total += len(frames)
        self.assertEqual(total, sum(r["valid"] == "1" and r["pose"] != "" for r in self.rows))

    def test_clip_content(self):
        """Кадри кліпу - саме ті кадри сесії (перевірка на зсув за номером на кадрі)."""
        source = read_video(os.path.join(self.folder, "raw", "session.avi"))
        ids = {r["t_mono"]: int(r["frame_id"]) for r in self.rows}
        for clip in self.clips:
            times, frames = read_csv(clip[:-4] + "_time.csv"), read_video(clip)
            for k in (0, len(frames) // 2, len(frames) - 1):
                i = ids[times[k]["t_mono"]]
                diff = [np.abs(frames[k].astype(int) - source[j]).mean() for j in (i - 1, i, i + 1)
                        if j < len(source)]
                self.assertEqual(int(np.argmin(diff)), 1, (clip, k))

    def test_split_keeps_existing(self):
        clip = self.clips[0]
        before = os.stat(clip).st_mtime_ns
        self.assertEqual(run(self.cwd, "session.py", "p1", "full", "--only", "split").returncode, 0)
        self.assertEqual(os.stat(clip).st_mtime_ns, before)
        cache = clip[:-4] + "_full_raw.npy"
        open(cache, "w").close()
        self.assertEqual(run(self.cwd, "session.py", "p1", "full", "--only", "split", "--overwrite").returncode, 0)
        self.assertNotEqual(os.stat(clip).st_mtime_ns, before)
        self.assertFalse(os.path.exists(cache))             # старий кеш replay.py прибрано

    def test_record_refuses_overwrite(self):
        p = run(self.cwd, "session.py", "p1", "full", "--only", "record", "--dry-run", "synthetic.avi")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("уже існує", p.stderr)

    def test_replay_detect(self):
        import replay
        name = os.path.join(self.folder, "front90_r1")
        fake = mock.Mock()
        fake.process.return_value = None
        with mock.patch.object(replay.detectors, "PoseDetector", return_value=fake), \
                mock.patch.object(replay.detectors, "HandDetector", return_value=fake):
            frames = replay.detect(name, 21.0)
        for path in (replay.cache_path(name), name + "_landmarks.csv"):
            os.remove(path)
        self.assertGreater(len(frames), 60)
        self.assertLess(frames[-1]["t"], 5.0)


class KeysTest(unittest.TestCase):
    def play(self, keys, frames=200, default=" ", auto=None):
        """Пози rest, front45 по 1+1 с на 10 кадрах/с. keys: {номер кадру: клавіша},
        на решті кадрів - default (пробіл = у фазі wait одразу далі)."""
        with tempfile.TemporaryDirectory() as d:
            log = rs2.FrameLog(os.path.join(d, "f.csv"))
            feed = iter([("кадр", i / 10, "") for i in range(frames)])
            _, done = rs2.run_session(
                lambda: next(feed, None), lambda f: None, log,
                [("rest", 1), ("front45", 1)], 1.0, 1.0,
                lambda *_: ord(keys.get(len(log.rows) - 1, default)), lambda t: t, auto)
            log.close()
            rows = read_csv(log.path)
        self.assertEqual([int(r["frame_id"]) for r in rows], list(range(len(rows))))
        return rows, done

    def count(self, rows, pose, valid, phase=None):
        return sum(r["pose"] == pose and r["valid"] == valid and phase in (None, r["phase"])
                   for r in rows)

    def first(self, rows, pose, phase):
        return next(i for i, r in enumerate(rows) if r["pose"] == pose and r["phase"] == phase)

    def test_no_keys(self):
        rows, done = self.play({})
        self.assertTrue(done)
        self.assertEqual(sum(r["phase"] == "wait" for r in rows), 3)   # перед, між і після поз
        self.assertEqual(self.count(rows, "rest", "1", "hold"), 10)
        self.assertEqual(self.count(rows, "front45", "1", "hold"), 10)
        self.assertEqual(self.count(rows, "rest", "0") + self.count(rows, "front45", "0"), 0)

    def test_waits_for_key(self):
        """Ніхто не натискає: після оплеску запис стоїть у wait і до поз не доходить."""
        rows, done = self.play({}, default="\0")
        self.assertFalse(done)
        self.assertEqual({r["phase"] for r in rows[30:]}, {"wait"})
        self.assertFalse(any(r["pose"] for r in rows))

    def test_auto_continues_without_keys(self):
        """--auto: пози йдуть самі, кожне очікування триває auto секунд, мітки поз ті самі."""
        rows, done = self.play({}, default="\0", auto=2.0)
        self.assertTrue(done)
        self.assertEqual(sum(r["phase"] == "wait" for r in rows), 3 * 21)
        for pose in ("rest", "front45"):
            self.assertEqual(self.count(rows, pose, "1", "hold"), 10)
            self.assertEqual(self.count(rows, pose, "0"), 0)

    def test_auto_pause_and_retry(self):
        rows, _ = self.play({}, default="\0", auto=2.0)
        wait = self.first(rows, "front45", "transition") - 5          # відлік після rest
        paused, done = self.play({wait: "p"}, default="\0", auto=2.0)
        self.assertFalse(done)                                        # стоїть, доки не Enter
        self.assertEqual(self.count(paused, "front45", "1"), 0)
        resumed, done = self.play({wait: "p", wait + 40: "\r"}, default="\0", auto=2.0)
        self.assertTrue(done)                                         # далі відлік знову працює
        again, done = self.play({wait: "r"}, default="\0", auto=2.0)
        self.assertTrue(done)
        self.assertEqual(self.count(again, "rest", "0", "hold"), 10)
        self.assertEqual(self.count(again, "rest", "1", "hold"), 10)

    def test_retry_during_pose(self):
        rows, _ = self.play({})
        rows, done = self.play({self.first(rows, "rest", "hold") + 2: "r"})
        self.assertTrue(done)
        self.assertGreater(self.count(rows, "rest", "0"), 0)
        self.assertEqual(self.count(rows, "rest", "1", "hold"), 10)
        self.assertEqual(self.count(rows, "front45", "1", "hold"), 10)

    def test_retry_after_pose(self):
        rows, _ = self.play({})
        wait = self.first(rows, "front45", "transition") - 1          # wait після rest
        rows, done = self.play({wait: "r"})
        self.assertTrue(done)
        self.assertEqual(self.count(rows, "rest", "0", "hold"), 10)   # перша спроба вся
        self.assertEqual(self.count(rows, "rest", "1", "hold"), 10)
        self.assertEqual(rows[wait]["valid"], "1")                    # кадри wait не чіпаємо

    def test_backspace_and_ukrainian_r(self):
        rows, _ = self.play({})
        wait = self.first(rows, "front45", "transition") - 1
        for key in ("\b", chr(0xEA)):
            again, _ = self.play({wait: key})
            self.assertEqual(self.count(again, "rest", "0", "hold"), 10)

    def test_quit_in_wait_keeps_pose(self):
        rows, _ = self.play({})
        wait = self.first(rows, "front45", "transition") - 1
        rows, done = self.play({wait: "q"})
        self.assertFalse(done)
        self.assertEqual(len(rows), wait + 1)
        self.assertEqual(self.count(rows, "rest", "1", "hold"), 10)

    def test_quit_during_pose(self):
        rows, _ = self.play({})
        rows, done = self.play({self.first(rows, "front45", "hold") + 3: "\x1b"})   # Esc
        self.assertFalse(done)
        self.assertEqual(self.count(rows, "rest", "1", "hold"), 10)
        self.assertEqual(self.count(rows, "front45", "1"), 0)
        self.assertGreater(self.count(rows, "front45", "0"), 0)


class StepsTest(unittest.TestCase):
    def steps(self, *args, started=True):
        """Які кроки й у якому порядку виконає main()."""
        done = []
        with mock.patch.object(rs2, "record", lambda a: done.append("record") or started), \
                mock.patch.object(rs2, "split", lambda a: done.append("split")), \
                mock.patch.object(rs2, "check_session", lambda a: done.append("check")):
            rs2.main(["p1", "x", *args])
        return done

    def test_all_steps_in_order(self):
        self.assertEqual(self.steps(), ["record", "split", "check"])

    def test_only_one_step(self):
        for step in ("record", "split", "check"):
            self.assertEqual(self.steps("--only", step), [step])

    def test_quit_before_recording(self):
        self.assertEqual(self.steps(started=False), ["record"])


class PlanTest(unittest.TestCase):
    def test_plan(self):
        plan = rs2.make_plan(3, 5)
        self.assertEqual(plan, rs2.make_plan(3, 5))
        self.assertNotEqual(plan, rs2.make_plan(3, 6))
        self.assertEqual(plan[:2], [("calib_rest", 1), ("calib_t", 1)])
        self.assertEqual(len(set(plan)), 2 + 9 * 3)
        self.assertEqual(rs2.pose_ua("front90"), "Вперед 90°")
        self.assertTrue(all(rs2.pose_ua(p) for p in rs2.POSES))


class LanguageTest(unittest.TestCase):
    def test_back_to_ukrainian(self):
        self.addCleanup(voice_commands.set_language, "uk")
        self.assertEqual(voice_commands.match_command("стоп"), "stop")
        voice_commands.set_language("en")
        self.assertIsNone(voice_commands.match_command("стоп"))
        voice_commands.set_language("uk")
        self.assertIs(voice_commands.COMMANDS, voice_commands.COMMANDS_UK)
        self.assertEqual(voice_commands.match_command("стоп"), "stop")


class PrepareTextTest(unittest.TestCase):
    def test_every_pose_is_explained(self):
        """На екрані підготовки є назва, обидва рядки пояснення, і вони влазять у кадр 800x600."""
        plan = [(p, 1) for p in rs2.POSES]
        for i, (pose, _) in enumerate(plan):
            lines = rs2.prepare_text(i, plan).split("\n")
            self.assertEqual(lines[1:3], [rs2.HINTS[pose], rs2.DETAILS[pose]])
            self.assertLessEqual(max(map(len, lines)), 52)


if __name__ == "__main__":
    unittest.main()
