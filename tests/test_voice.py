#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тести голосових режимів і фільтра команд (без мікрофона, камери й робота).
Запуск: python -m unittest -v tests.test_voice"""
import json, unittest
from unittest import mock
from movement_tracker import robot, voice_control
from movement_tracker import voice_commands


class VoiceModesTest(unittest.TestCase):
    def setUp(self):
        for d in (voice_control.voice_state, robot.state.last_sent, robot.state.smooth, robot.state.hist):
            p = mock.patch.dict(d); p.start(); self.addCleanup(p.stop)
        voice_control.voice_state.update(mode="follow", before_wave="follow", wave_t0=0.0, text="")
        robot.state.last_sent.clear()
        self.calibrator = mock.Mock()

    def say(self, cmd, now=0.0):
        voice_control.handle_voice(cmd, cmd, self.calibrator, now)
        return voice_control.voice_state["mode"]

    def test_modes(self):
        for cmd, mode in (("stop", "paused"), ("start", "follow"), ("arms_up", "pose"),
                          ("home", "paused"), ("calibrate", "follow"), ("wave", "wave")):
            self.assertEqual(self.say(cmd), mode, cmd)
        self.calibrator.start.assert_called_once()

    def test_every_command_is_handled(self):
        for words in (voice_commands.COMMANDS_UK, voice_commands.COMMANDS_EN):
            self.assertEqual(set(words), {"stop", "start", "calibrate", "home", "wave", "arms_up"})

    def test_poses(self):
        self.say("arms_up")
        self.assertEqual(robot.state.last_sent["l_shoulder_y"], robot.ARM_UP)
        self.say("home")
        for motor, pos in robot.DEFAULT_POSE.items():
            self.assertEqual(robot.state.last_sent[motor], pos)

    def test_wave_returns_to_previous_mode(self):
        for before, after in (("start", "follow"), ("stop", "paused"), ("arms_up", "paused")):
            self.say(before)
            self.say("wave", now=10.0)
            self.say("wave", now=11.0)          # друга команда лише подовжує помах
            down = 11.0 + voice_control.WAVE_RAISE + voice_control.WAVE_TIME
            voice_control.wave_step(down - 0.1)
            self.assertEqual(voice_control.voice_state["mode"], "wave")
            self.assertLess(robot.state.last_sent["r_elbow_y"], -60)        # передпліччя вгорі
            voice_control.wave_step(down + 0.1)
            self.assertEqual(robot.state.last_sent["r_elbow_y"], 0)
            self.assertEqual(voice_control.voice_state["mode"], "wave")     # рука ще опускається
            voice_control.wave_step(down + robot.MOVE_TIME + 0.1)
            self.assertEqual(voice_control.voice_state["mode"], after)

    def test_wave_has_no_jumps(self):
        """Було: рука підкидалась на 127° за один кадр. Махає лише лікоть."""
        self.say("wave", now=10.0)
        seen = []
        for t in range(0, int((voice_control.WAVE_RAISE + voice_control.WAVE_TIME) * 30)):
            if t == 60:
                self.say("wave", now=10.0 + t / 30)     # повторна команда посеред помаху
            voice_control.wave_step(10.0 + t / 30)
            seen.append([robot.state.last_sent["r_" + j] for j in ("shoulder_x", "arm_z", "elbow_y")])
        steps = [abs(a - b) for x, y in zip(seen, seen[1:]) for a, b in zip(x, y)]
        self.assertLess(max(steps), 7)
        self.assertEqual(seen[-1][:2], [-voice_control.WAVE_OUT, -90])

    def test_interrupted_wave_untwists_the_shoulder(self):
        for cmd in ("start", "home", "arms_up", "calibrate"):
            self.say("wave", now=10.0)
            voice_control.wave_step(12.0)
            self.assertEqual(robot.state.last_sent["r_arm_z"], -90)
            self.say(cmd)
            self.assertEqual(robot.state.last_sent["r_arm_z"], 0, cmd)


class FilterTest(unittest.TestCase):
    """recognize() з підставним розпізнавачем: які проміжні тексти стають командою."""
    def setUp(self):
        voice_commands.set_language("en")
        self.addCleanup(voice_commands.set_language, "uk")

    def hear(self, *partials, final=None):
        v = voice_commands.VoiceCommands()
        v._rec = mock.Mock()
        for p in partials:
            v._rec.AcceptWaveform.return_value = False
            v._rec.PartialResult.return_value = json.dumps({"partial": p})
            v.recognize(b"")
        if final is not None:
            v._rec.AcceptWaveform.return_value = True
            v._rec.Result.return_value = json.dumps({"text": final})
            v.recognize(b"")
        return v.poll()

    def test_stable_command(self):
        n = voice_commands.STABLE_BLOCKS
        self.assertEqual(self.hear(*["home"] * n), "home")
        self.assertIsNone(self.hear(*["home"] * (n - 1)))
        self.assertIsNone(self.hear(*["home"] * (n - 1), "home the"))

    def test_final_result(self):
        self.assertEqual(self.hear("stop", final="stop"), "stop")
        self.assertEqual(self.hear("stop", final=""), "stop")       # порожній підсумок
        self.assertIsNone(self.hear("home", final="home phone"))

    def test_only_whole_phrase(self):
        for text in ("go home", "home [unk]", "[unk]", "phone", ""):
            self.assertIsNone(self.hear(*[text] * 10, final=text), text)
        self.assertEqual(self.hear(final="arms up"), "arms_up")

    def test_decoys_are_not_commands(self):
        for word in voice_commands.DECOYS_EN:
            self.assertIsNone(voice_commands.exact_command(word), word)


if __name__ == "__main__":
    unittest.main()
