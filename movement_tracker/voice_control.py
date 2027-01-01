# -*- coding: utf-8 -*-
"""Що робить Poppy за голосовими командами (самі команди розпізнає voice_commands.py)."""
import math

from . import robot


# ----------------------------------------------------------------------------
# Голосові команди (--voice)
# ----------------------------------------------------------------------------
WAVE_TIME = 3.0        # скільки секунд махати
WAVE_FREQ = 1.2        # змахів на секунду
WAVE_SIDE = "r"        # якою рукою Poppy махає ('l' або 'r')

# Режими: follow — повторює ваші рухи; paused — стоїть на місці;
#         pose — тримає задану позу; wave — махає рукою
MODE_UA = {"follow": "повторює рухи", "paused": "СТОП (чекає «start»)",
           "pose": "тримає позу (скажіть «start»)", "wave": "махає рукою"}

voice_state = {"mode": "follow", "before_wave": "follow", "wave_t0": 0.0, "text": ""}


def resume_follow():
    """Повернення до повторення без ривка: забуваємо старі згладжені кути."""
    robot.state.smooth.clear()
    robot.state.hist.clear()


def handle_voice(cmd, heard, calibrator, now):
    """Виконує голосову команду. Нічого не блокує."""
    if cmd == "stop":
        voice_state["mode"] = "paused"
    elif cmd == "start":
        resume_follow()
        voice_state["mode"] = "follow"
    elif cmd == "calibrate":
        calibrator.start()
        resume_follow()
        voice_state["mode"] = "follow"
    elif cmd == "home":
        robot.set_pose(robot.DEFAULT_POSE)
        voice_state["mode"] = "paused"
    elif cmd == "arms_up":
        robot.set_pose({"l_shoulder_y": robot.ARM_UP, "r_shoulder_y": robot.ARM_UP,
                  "l_shoulder_x": 0, "r_shoulder_x": 0,
                  "l_elbow_y": 0, "r_elbow_y": 0})
        voice_state["mode"] = "pose"
    elif cmd == "wave":
        if voice_state["mode"] != "wave":
            voice_state["before_wave"] = "follow" if voice_state["mode"] == "follow" else "paused"
        voice_state["wave_t0"] = now
        voice_state["mode"] = "wave"
    voice_state["text"] = f"голос: «{heard}» -> {cmd}"


def wave_step(now):
    """Один крок помаху: рука піднята і хитається вбік. Викликається щокадру."""
    t = now - voice_state["wave_t0"]
    side = WAVE_SIDE
    side_sign = robot.L_SIDE_SIGN if side == "l" else robot.R_SIDE_SIGN
    if t > WAVE_TIME:
        robot.set_pose({f"{side}_shoulder_y": 0, f"{side}_shoulder_x": 0, f"{side}_elbow_y": 0})
        if voice_state["before_wave"] == "follow":
            resume_follow()
        voice_state["mode"] = voice_state["before_wave"]
        return
    swing = 25 + 20 * math.sin(2 * math.pi * WAVE_FREQ * t)     # 5..45° вбік
    robot.send(f"{side}_shoulder_y", round(robot.ARM_UP * 0.85, 1), smooth=False)
    robot.send(f"{side}_shoulder_x", round(side_sign * swing, 1), smooth=False)
    robot.send(f"{side}_elbow_y", round(robot.ELBOW_SIGN * 20, 1), smooth=False)
