# -*- coding: utf-8 -*-
"""Плавні рухи Poppy (robot.send зі smooth=True) на підставному роботі."""
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from movement_tracker import robot


class SmoothMoves(unittest.TestCase):
    def setUp(self):
        robot.state.reset()
        self.motor = SimpleNamespace(goal_position=-150.0)
        for p in (mock.patch.object(robot.state, "poppy", SimpleNamespace(l_shoulder_y=self.motor)),
                  mock.patch.object(robot, "MOVE_TIME", 0.4)):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(robot.state.reset)

    def test_moves_gradually_to_the_goal(self):
        robot.send("l_shoulder_y", 0, smooth=True)
        seen, t0 = [], time.monotonic()
        while time.monotonic() - t0 < 0.7:
            seen.append(self.motor.goal_position)
            time.sleep(0.01)
        self.assertEqual(seen, sorted(seen))
        self.assertGreater(len([p for p in seen if -140 < p < -10]), 3)    # не стрибком
        self.assertEqual(self.motor.goal_position, 0)
        self.assertFalse(robot.state.moves)

    def test_direct_command_cancels_the_move(self):
        robot.send("l_shoulder_y", 0, smooth=True)
        time.sleep(0.1)
        robot.send("l_shoulder_y", -90, smooth=False)
        time.sleep(0.5)
        self.assertEqual(self.motor.goal_position, -90)

    def test_following_continues_from_the_middle_of_a_move(self):
        robot.send("l_shoulder_y", 0, smooth=True)
        time.sleep(0.2)
        self.assertTrue(-149 < robot._sent("l_shoulder_y", 0) < -1)


if __name__ == "__main__":
    unittest.main()
