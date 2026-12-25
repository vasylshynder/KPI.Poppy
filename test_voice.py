#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тести голосових режимів hand_tracker.py (без мікрофона, камери й робота).
Запуск: python -m unittest -v test_voice"""
import unittest
from unittest import mock
import hand_tracker as ht
import voice_commands


class VoiceModesTest(unittest.TestCase):
    def setUp(self):
        for d in (ht.voice_state, ht._last_sent, ht._smooth, ht._hist):
            p = mock.patch.dict(d); p.start(); self.addCleanup(p.stop)
        ht.voice_state.update(mode="follow", before_wave="follow", wave_t0=0.0, text="")
        ht._last_sent.clear()
        self.calibrator = mock.Mock()

    def say(self, cmd, now=0.0):
        ht.handle_voice(cmd, cmd, self.calibrator, now)
        return ht.voice_state["mode"]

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
        self.assertEqual(ht._last_sent["l_shoulder_y"], ht.ARM_UP)
        self.say("home")
        for motor, pos in ht.DEFAULT_POSE.items():
            self.assertEqual(ht._last_sent[motor], pos)

    def test_wave_returns_to_previous_mode(self):
        for before, after in (("start", "follow"), ("stop", "paused"), ("arms_up", "paused")):
            self.say(before)
            self.say("wave", now=10.0)
            self.say("wave", now=11.0)          # друга команда лише подовжує помах
            ht.wave_step(11.0 + ht.WAVE_TIME - 0.1)
            self.assertEqual(ht.voice_state["mode"], "wave")
            self.assertLess(ht._last_sent["r_shoulder_y"], -90)     # рука вгорі
            ht.wave_step(11.0 + ht.WAVE_TIME + 0.1)
            self.assertEqual(ht.voice_state["mode"], after)
            self.assertEqual(ht._last_sent["r_shoulder_y"], 0)


if __name__ == "__main__":
    unittest.main()
