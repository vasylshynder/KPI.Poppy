#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тести калібрування hand_tracker.py (без камери, звуку й робота).
Запуск: python -m unittest -v tests.test_calibration"""
import math, unittest
from unittest import mock
import numpy as np
from movement_tracker import angles, calibration, hands, robot, ui

DOWN, T, BENT = (5.0, 10.0, 30.0), (5.0, 80.0, 28.0), (5.0, 10.0, 70.0)


class CalibratorTest(unittest.TestCase):
    def setUp(self):
        for target, value in ((calibration, {"save_calib": mock.DEFAULT, "_beep": mock.DEFAULT}),):
            p = mock.patch.multiple(target, **value)
            self.mocks = p.start(); self.addCleanup(p.stop)
        p = mock.patch.dict(calibration.CALIB, clear=True); p.start(); self.addCleanup(p.stop)
        p = mock.patch.object(calibration.time, "time", lambda: self.now); p.start(); self.addCleanup(p.stop)
        self.now = 100.0
        self.c = calibration.Calibrator()
        self.c.start()

    def play(self, pose, limit=120):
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
        self.assertEqual(calibration.CALIB["Left"]["abduct_t"], 80.0)
        self.assertEqual(calibration.CALIB["Right"]["elbow_rest"], 30.0)
        self.mocks["save_calib"].assert_called_once()
        self.assertIn("готове", self.c.lines(self.now)[0])
        self.assertEqual(self.c.lines(self.now + 60), [])

    def test_retry_then_success(self):
        """Перша спроба - без T-пози, друга правильна."""
        self.play(lambda st, n: T if n and st in ("tprep", "tpose") else DOWN)
        self.assertEqual(self.c._try, 2)
        self.assertEqual(set(calibration.CALIB), {"Left", "Right"})

    def test_gives_up_and_keeps_old(self):
        calibration.CALIB["Left"] = {"old": 1}
        for bad in (lambda st, n: DOWN, lambda st, n: None,
                    lambda st, n: T if st == "tpose" else BENT):
            self.c.start()
            self.play(bad)
            self.assertEqual((self.c.stage, self.c._try), ("idle", calibration.Calibrator.MAX_TRIES))
            self.assertIn("не вдалося", self.c.lines(self.now)[0])
        self.assertEqual(calibration.CALIB, {"Left": {"old": 1}})
        self.mocks["save_calib"].assert_not_called()

    def test_moving_during_pause_does_not_matter(self):
        self.play(lambda st, n: {"tpose": T, "rest": DOWN}.get(st, BENT))
        self.assertEqual(self.c._try, 1)
        self.assertEqual(calibration.CALIB["Left"]["flex_rest"], 5.0)

    def test_draw(self):
        frame = np.zeros((600, 800, 3), np.uint8)
        ui.draw_calib(frame, self.c)
        self.assertGreater(frame[:100].max(), 0)
        self.assertEqual(frame[200:].max(), 0)


def arm_pose(elev, side):
    """Поза з обома прямими руками: elev - підняття (0 вниз, 180 вгору), side - 0 вперед, 90 вбік."""
    w = np.zeros((33, 3))
    w[0] = (0, -0.3, -0.2)                                # ніс: попереду (z від камери)
    e, s = math.radians(elev), math.radians(side)
    for sign, (sh, el, wr, hip) in ((1, (11, 13, 15, 23)), (-1, (12, 14, 16, 24))):
        w[sh], w[hip] = (0.2 * sign, 0, 0), (0.2 * sign, 0.5, 0)
        d = np.array([math.sin(e) * math.sin(s) * sign, math.cos(e), -math.sin(e) * math.cos(s)])
        w[el], w[wr] = w[sh] + 0.3 * d, w[sh] + 0.6 * d
    return {"world": w, "img": np.full((33, 3), 0.5), "vis": np.ones(33)}


class AnglesTest(unittest.TestCase):
    CAL = {s: {"flex_rest": 5.0, "abduct_rest": 10.0, "elbow_rest": 25.0, "abduct_t": 85.0}
           for s in ("Left", "Right")}

    def angles(self, elev, side):
        with mock.patch.dict(calibration.CALIB, self.CAL, clear=True):
            a = angles.analyze_pose(arm_pose(elev, side))
        self.assertEqual(a["Left"]["abduct"], a["Right"]["abduct"])
        return a["Left"]

    def test_y_pose_is_sideways(self):
        """«Y» біля 145° раніше ставала відведенням 90° і підняттям уперед."""
        for elev in (130, 139, 141, 145, 150):
            a = self.angles(elev, 90)
            self.assertAlmostEqual(a["abduct"], elev, delta=6)
            self.assertLess(a["flex"], 10)

    def test_no_jumps(self):
        """Плавний рух руки вгору не дає стрибків, хоч би куди вона дивилась."""
        for side in (0, 45, 70, 90):
            seq = [self.angles(e, side) for e in np.arange(60, 175, 0.1)]
            for key in ("flex", "abduct"):
                steps = np.abs(np.diff([a[key] for a in seq]))
                self.assertLess(steps.max(), 2.5, (side, key))   # було до 45 на 140°

    def test_straight_up_and_t(self):
        self.assertAlmostEqual(self.angles(85, 90)["abduct"], 90, delta=1)
        up = self.angles(176, 90)
        self.assertEqual(up["abduct"], 0)
        self.assertGreater(up["flex"], 165)


class ForearmBendTest(unittest.TestCase):
    """Опущене плече: лікоть рахується за довжиною передпліччя в кадрі."""
    CAL = {s: dict(c, fore_rest=0.5, fore_t=0.4) for s, c in AnglesTest.CAL.items()}

    def elbow(self, length, elev=10, hips=True, cal=None):
        pose = arm_pose(elev, 0)
        img = pose["img"] = np.full((33, 3), 0.5)
        img[[11, 12], 1], img[[23, 24], 1] = 0.2, 0.6           # тулуб 0.4 висоти кадру
        for el, wr in ((13, 15), (14, 16)):
            img[el, 1], img[wr, 1] = 0.4, 0.4 + 0.4 * length
        pose["world"][[15, 16], 1] = 0.3                        # зап'ястя вище стегон
        if not hips:
            pose["vis"][[23, 24]] = 0
        with mock.patch.dict(calibration.CALIB, cal or self.CAL, clear=True):
            return angles.analyze_pose(pose)["Left"]["elbow"]

    def test_shorter_forearm_means_bent_elbow(self):
        self.assertEqual(self.elbow(0.5), 0)
        self.assertEqual(self.elbow(0.6), 0)
        self.assertAlmostEqual(self.elbow(0.5 * math.cos(math.radians(45))), 45, delta=1)
        self.assertGreater(self.elbow(0.05), 80)

    def test_hand_above_elbow_is_more_than_90(self):
        """Було: передпліччя знову довшає в кадрі, і згин помилково зменшувався."""
        self.assertAlmostEqual(self.elbow(-0.5 * math.cos(math.radians(60))), 120, delta=1)
        seq = [self.elbow(x) for x in np.arange(0.5, -0.5, -0.01)]
        self.assertEqual(seq, sorted(seq))

    def test_raised_arm_hidden_hips_and_old_file_use_the_model(self):
        for kw in ({"elev": 60}, {"hips": False}):
            self.assertEqual(self.elbow(0.25, **kw), self.elbow(0.5, **kw))
        self.assertEqual(self.elbow(0.25, cal=AnglesTest.CAL), self.elbow(0.5, cal=AnglesTest.CAL))

    def test_t_pose_length_for_sideways_forearm(self):
        with mock.patch.dict(calibration.CALIB, self.CAL, clear=True):
            self.assertAlmostEqual(calibration.forearm_bend("Left", (0.4, 0.0, 0.4)), 0, delta=1)
            self.assertAlmostEqual(calibration.forearm_bend("Left", (0.0, 0.5, 0.5)), 0, delta=1)
            self.assertIsNone(calibration.forearm_bend("Left", None))


class NeedHandsTest(unittest.TestCase):
    def test_only_when_arm_is_hidden(self):
        arm = lambda *v: {s: {"upper": x} for s, x in zip(("Left", "Right"), v)}
        self.assertFalse(hands.need_hands(arm(True, True)))
        self.assertTrue(hands.need_hands(arm(True, False)))
        self.assertTrue(hands.need_hands(None))


class NoWristTest(unittest.TestCase):
    """Зап'ястя не видно: плече рухається, лікоть 2 с тримається, потім випрямляється."""

    def setUp(self):
        for d in (robot.state.smooth, robot.state.hist, robot.state.last_sent, robot.state.arm_seen_t):
            p = mock.patch.dict(d, clear=True); p.start(); self.addCleanup(p.stop)
        for p in (mock.patch.dict(calibration.CALIB, clear=True), mock.patch.object(robot.state, "poppy", None),
                  mock.patch.object(robot.state, "last_send_t", 0.0)):
            p.start(); self.addCleanup(p.stop)
        self.now = 100.0

    def play(self, elev, seconds, wrist=True, elbow=True, bent=False):
        pose = arm_pose(elev, 90)
        for sh, el, wr in ((11, 13, 15), (12, 14, 16)):
            if bent:                                   # передпліччя вперед
                pose["world"][wr] = pose["world"][el] + (0, 0, -0.3)
            pose["vis"][wr], pose["vis"][el] = wrist, elbow
        for _ in range(int(seconds * 20)):
            self.now += 0.05
            robot.follow_arms([], angles.analyze_pose(pose), self.now)
        return {j: abs(robot.state.last_sent[f"l_{j}"]) for j in robot.ARM_MOTORS}

    def test_shoulder_moves_elbow_holds(self):
        start = self.play(60, 2, bent=True)
        self.assertGreater(start["elbow_y"], 80)
        moved = self.play(110, 1.5, wrist=False)
        self.assertAlmostEqual(moved["shoulder_x"], 110, delta=3)
        self.assertEqual(moved["elbow_y"], start["elbow_y"])
        self.assertLess(self.play(110, 3, wrist=False)["elbow_y"], 5)

    def test_without_elbow_whole_arm_holds(self):
        start = self.play(60, 2)
        self.assertEqual(self.play(110, 1.5, wrist=False, elbow=False), start)


class RestCorrectionTest(unittest.TestCase):
    def test_fades_to_zero_at_90(self):
        """Нуль лишається нулем, 90° і вище не занижуються, між ними без стрибків і спадів."""
        for rest in (0.0, 10.0, calibration.CAL_ELBOW_MAX):
            self.assertEqual(calibration._minus_rest(rest, rest), 0)
            self.assertEqual(calibration._minus_rest(90.0, rest), 90)
            self.assertEqual(calibration._minus_rest(135.0, rest), 135)
            v = [calibration._minus_rest(a, rest) for a in np.arange(0, 180, 0.1)]
            self.assertGreaterEqual(min(np.diff(v)), 0)
            self.assertLess(max(np.diff(v)), 0.25)


class MenuTest(unittest.TestCase):
    def test_choices(self):
        for calib, second in (({"Left": {}}, "saved"), ({}, "none")):
            with mock.patch.dict(calibration.CALIB, calib, clear=True):
                items = ui.menu_items()
            rects = ui.menu_rects(960, 540, 2)
            pick = lambda key=255, click=None: ui.menu_choice(items, rects, key, click)
            center = lambda r: ((r[0] + r[2]) // 2, (r[1] + r[3]) // 2)
            self.assertIsNone(pick())
            self.assertIsNone(pick(click=(5, 5)))            # клік повз кнопки
            self.assertEqual(pick(ord("1")), "calibrate")
            self.assertEqual(pick(ord("2")), second)
            self.assertEqual(pick(click=center(rects[0])), "calibrate")
            self.assertEqual(pick(click=center(rects[1])), second)
            self.assertEqual(pick(27), "quit")
            late = lambda key: ui.menu_choice(items, rects, key, None, left=0)
            self.assertEqual(late(255), "calibrate")         # час вийшов - калібруємо самі
            self.assertEqual(late(ord("2")), second)         # але натиснуте важливіше


class SoundTest(unittest.TestCase):
    def test_sound_is_optional(self):
        """Зі звуком _beep запускає потік із сигналом, з --no-sound - ні."""
        for sound in (True, False):
            with mock.patch.object(calibration, "SOUND", sound), \
                    mock.patch.object(calibration.threading, "Thread") as thread:
                calibration._beep(1)
            self.assertEqual(thread.called, sound)


if __name__ == "__main__":
    unittest.main()
