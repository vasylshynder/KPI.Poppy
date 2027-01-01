# -*- coding: utf-8 -*-
"""Що робить Poppy за голосовими командами (самі команди розпізнає voice_commands.py)."""
import math

from . import robot


# ----------------------------------------------------------------------------
# Голосові команди (--voice)
# ----------------------------------------------------------------------------
WAVE_RAISE = 1.5       # за скільки секунд плавно підняти руку перед помахом
WAVE_TIME = 3.75       # скільки секунд махати (ціле число змахів: рука закінчує там, де почала)
WAVE_FREQ = 0.8        # змахів на секунду
WAVE_SWING = 20        # розмах передпліччя, градусів в обидва боки від WAVE_ELBOW
WAVE_ELBOW = 95        # згин ліктя під час помаху, градусів
WAVE_OUT = 60          # відведення плеча вбік, градусів
WAVE_SIDE = "r"        # якою рукою Poppy махає ('l' або 'r')

# Режими: follow — повторює ваші рухи; paused — стоїть на місці;
#         pose — тримає задану позу; wave — махає рукою
MODE_UA = {"follow": "повторює рухи", "paused": "СТОП (чекає «start»)",
           "pose": "тримає позу (скажіть «start»)", "wave": "махає рукою"}

voice_state = {"mode": "follow", "before_wave": "follow", "wave_t0": 0.0, "wave_from": {}, "text": ""}


def resume_follow():
    """Повернення до повторення без ривка: забуваємо старі згладжені кути."""
    robot.state.smooth.clear()
    robot.state.hist.clear()


def _wave_pose():
    """Плече вбік, передпліччя вгору: {мотор: кут}. Махає лише лікоть, тож рука близько до тіла
    і менше хитає Poppy, ніж пряма."""
    side = WAVE_SIDE
    side_sign = robot.L_SIDE_SIGN if side == "l" else robot.R_SIDE_SIGN
    return {f"{side}_shoulder_y": 0, f"{side}_shoulder_x": side_sign * WAVE_OUT,
            f"{side}_arm_z": side_sign * 90,           # без повороту плеча передпліччя дивилось би вперед
            f"{side}_elbow_y": robot.ELBOW_SIGN * WAVE_ELBOW}


def handle_voice(cmd, heard, calibrator, now):
    """Виконує голосову команду. Нічого не блокує."""
    if cmd in ("start", "calibrate", "arms_up", "home"):        # помах могли перервати посередині
        robot.set_pose({m: 0 for m in _wave_pose() if m.endswith("arm_z") and m in robot.state.last_sent})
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
        voice_state["wave_from"] = {m: robot._sent(m, 0) for m in _wave_pose()}
        voice_state["mode"] = "wave"
    voice_state["text"] = f"голос: «{heard}» -> {cmd}"


def wave_step(now):
    """Один крок помаху: плавно вгору, помах, плавно вниз. Викликається щокадру."""
    t = now - voice_state["wave_t0"]
    if t > WAVE_RAISE + WAVE_TIME:
        robot.set_pose({m: 0 for m in _wave_pose()})            # опускається за robot.MOVE_TIME
        if t > WAVE_RAISE + WAVE_TIME + robot.MOVE_TIME:        # лише тоді знову повторюємо людину
            if voice_state["before_wave"] == "follow":
                resume_follow()
            voice_state["mode"] = voice_state["before_wave"]
        return
    swing_t = max(0.0, t - WAVE_RAISE)
    fade = min(1.0, swing_t / 0.5, (WAVE_TIME - swing_t) / 0.5)   # розмах наростає і згасає
    swing = WAVE_SWING * fade * math.sin(2 * math.pi * WAVE_FREQ * swing_t)
    for motor, goal in _wave_pose().items():
        pos = robot._ease((voice_state["wave_from"].get(motor, 0), goal, 0.0, WAVE_RAISE), t)
        if motor.endswith("elbow_y"):
            pos += swing
        robot.send(motor, round(pos, 1), smooth=False)
