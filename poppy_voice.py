#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
poppy_voice.py — hand_tracker.py + голосові команди (окремий файл для тестування).

Бере все з hand_tracker.py (камера, кути рук, калібрування, керування моторами)
і додає голосові команди з voice_commands.py. Сам hand_tracker.py не змінюється.
Усі три файли мають лежати в одній папці.

Команди (англійською розпізнаються краще):
    stop / freeze         — Poppy завмирає, не повторює рухи
    start / begin         — знову повторює ваші рухи
    calibrate             — калібрування
    home / reset          — положення за замовчуванням, чекає "start"
    arms up / raise       — обидві руки вгору, тримає до "start" або "home"
    wave / hello          — махає рукою WAVE_TIME с, потім як було

Запуск (опції камери — ті самі, що в hand_tracker.py):
    python poppy_voice.py --camera 1 --backend msmf --voice-device 3
    python poppy_voice.py --voice-lang uk ...      # українські команди
    python poppy_voice.py --no-robot ...           # без V-REP
    python poppy_voice.py --no-sound ...           # калібрування без звукових сигналів

Вихід: q / Esc у вікні або Ctrl+C.
"""

import argparse
import math
import sys
import time

import cv2

import hand_tracker as ht
import voice_commands

# ----------------------------------------------------------------------------
# Налаштування помаху
# ----------------------------------------------------------------------------
WAVE_TIME = 3.0        # скільки секунд махати
WAVE_FREQ = 1.2        # змахів на секунду
WAVE_SIDE = "r"        # якою рукою Poppy махає ('l' або 'r')

# Режими: follow — повторює ваші рухи; paused — стоїть на місці;
#         pose — тримає задану позу; wave — махає рукою
MODE_UA = {"follow": "повторює рухи", "paused": "СТОП (чекає «start»)",
           "pose": "тримає позу (скажіть «start»)", "wave": "махає рукою"}

state = {"mode": "follow", "before_wave": "follow", "wave_t0": 0.0, "text": ""}


def resume_follow():
    """Повернення до повторення без ривка: забуваємо старі згладжені кути."""
    ht._smooth.clear()
    ht._hist.clear()


def handle_voice(cmd, heard, calibrator, now):
    """Виконує голосову команду. Нічого не блокує."""
    if cmd == "stop":
        state["mode"] = "paused"
    elif cmd == "start":
        resume_follow()
        state["mode"] = "follow"
    elif cmd == "calibrate":
        calibrator.start()
        resume_follow()
        state["mode"] = "follow"
    elif cmd == "home":
        ht.set_pose(ht.DEFAULT_POSE)
        state["mode"] = "paused"
    elif cmd == "arms_up":
        ht.set_pose({"l_shoulder_y": ht.ARM_UP, "r_shoulder_y": ht.ARM_UP,
                     "l_shoulder_x": 0, "r_shoulder_x": 0,
                     "l_elbow_y": 0, "r_elbow_y": 0})
        state["mode"] = "pose"
    elif cmd == "wave":
        if state["mode"] != "wave":
            state["before_wave"] = "follow" if state["mode"] == "follow" else "paused"
        state["wave_t0"] = now
        state["mode"] = "wave"
    state["text"] = f"голос: «{heard}» -> {cmd}"


def wave_step(now):
    """Один крок помаху: рука піднята і хитається вбік. Викликається щокадру."""
    t = now - state["wave_t0"]
    side = WAVE_SIDE
    side_sign = ht.L_SIDE_SIGN if side == "l" else ht.R_SIDE_SIGN
    if t > WAVE_TIME:
        ht.set_pose({f"{side}_shoulder_y": 0, f"{side}_shoulder_x": 0, f"{side}_elbow_y": 0})
        if state["before_wave"] == "follow":
            resume_follow()
        state["mode"] = state["before_wave"]
        return
    swing = 25 + 20 * math.sin(2 * math.pi * WAVE_FREQ * t)     # 5..45° вбік
    ht._send(f"{side}_shoulder_y", round(ht.ARM_UP * 0.85, 1), smooth=False)
    ht._send(f"{side}_shoulder_x", round(side_sign * swing, 1), smooth=False)
    ht._send(f"{side}_elbow_y", round(ht.ELBOW_SIGN * 20, 1), smooth=False)


def main():
    ap = argparse.ArgumentParser(description="Poppy: повторення рухів + голосові команди")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=["auto", "dshow", "msmf"], default="auto")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--hands", type=int, default=2)
    ap.add_argument("--interval", type=float, default=0.3, help="оновлення термінала, сек")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--no-clear", action="store_true")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--no-pose", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--no-robot", action="store_true", help="без Poppy/V-REP")
    ap.add_argument("--voice-device", type=int, default=None, help="номер мікрофона")
    ap.add_argument("--voice-lang", choices=["uk", "en"], default="en")
    ap.add_argument("--no-sound", action="store_true",
                    help="калібрування без звукових сигналів")
    args = ap.parse_args()
    ht.SOUND = not args.no_sound

    if not args.no_robot:
        from poppy_humanoid import PoppyHumanoid
        ht.poppy = PoppyHumanoid(simulator='vrep', scene='keep-existing')

    api = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[args.backend]
    cap = cv2.VideoCapture(args.camera, api)
    if not cap.isOpened():
        sys.exit(f"Не вдалося відкрити камеру {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    detector = ht.HandDetector(max_hands=args.hands)
    pose_detector = None if args.no_pose else ht.PoseDetector()
    motion = ht.MotionTracker()
    calibrator = ht.Calibrator()
    if pose_detector is not None and (args.calibrate or not ht.load_calib()):
        calibrator.start()

    voice_commands.set_language(args.voice_lang)
    voice = voice_commands.VoiceCommands(device=args.voice_device)
    voice.start()
    print("Голосові команди: " +
          ", ".join(p[0] for p in voice_commands.COMMANDS.values()))

    fps, last_t, last_print = 0.0, time.time(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Кадр не отримано з камери.")
                break
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            hands_raw = detector.process(frame)
            pose = pose_detector.process(frame) if pose_detector else None
            pose_data = ht.analyze_pose(pose) if pose is not None else None

            hands_data = []
            for raw in hands_raw:
                wx = float(raw["points"][ht.WRIST, 0])
                wy = float(raw["points"][ht.WRIST, 1])
                vx, vy, direction = motion.update(raw["label"], wx, wy, now)
                hands_data.append({"label": raw["label"], "score": raw["score"],
                                   "wrist": (wx, wy), "velocity": (vx, vy),
                                   "direction": direction})
            motion.forget_missing({h["label"] for h in hands_data})

            # --- голос ---
            cmd = voice.poll()
            if cmd:
                handle_voice(cmd, voice.last_heard, calibrator, now)

            # --- Poppy ---
            if calibrator.stage != "idle":
                raw_now = ht.analyze_pose(pose, apply_cal=False) if pose is not None else None
                calibrator.update(raw_now, now)
            elif state["mode"] == "wave":
                wave_step(now)
            elif state["mode"] == "follow":
                ht.on_frame(ht.hold_hands(hands_data, now), pose_data)
            # paused / pose: Poppy нічого не отримує і стоїть, як стоїть

            # --- вивід ---
            if now - last_print >= args.interval:
                note = " | ".join(t for t in (
                    calibrator.text,
                    f"Режим: {MODE_UA[state['mode']]}; {state['text']}") if t)
                ht.print_terminal(hands_data, fps, clear=not args.no_clear,
                                  pose_data=pose_data, note=note)
                last_print = now

            if not args.no_window:
                if pose is not None:
                    ht.draw_pose(frame, pose, pose_data)
                ht.draw_overlay(frame, hands_raw, hands_data, fps)
                vt = f"VOICE: {state['mode'].upper()}"
                color = (0, 255, 0) if state["mode"] == "follow" else (0, 200, 255)
                cv2.putText(frame, vt, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(frame, vt, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                ht.draw_calib(frame, calibrator)
                cv2.imshow("Poppy + voice", frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        detector.close()
        voice.stop()
        if pose_detector:
            pose_detector.close()
        cv2.destroyAllWindows()
        print("\nЗавершено.")


if __name__ == "__main__":
    main()
