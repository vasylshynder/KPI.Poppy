#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hand_tracker.py — повторення рухів рук людини роботом Poppy (V-REP).

Що робить програма:
  * знаходить тіло (MediaPipe Pose): плечі, лікті, зап'ястя, кути рук;
  * знаходить кисті (MediaPipe Hands) — запасний варіант, коли тіла не видно;
  * руки Poppy повторюють ваші руки (плече вперед/вбік + згин ліктя);
  * руку, яку не видно, Poppy тримає на місці; не видно лише зап'ястя - рухає саме плече;
  * нікого не видно довше 1 с -> положення за замовчуванням;
  * з --voice слухає голосові команди (voice_commands.py):
      stop / freeze — завмерти; start / begin — знову повторювати рухи;
      calibrate — калібрування; home — положення за замовчуванням, чекає start;
      arms up / raise — руки вгору, тримає до start або home; wave / hello — помахати;
  * калібрування під ваше тіло (руки вниз, потім T-поза), зберігається у poppy_calib.json.

Встановлення:
    pip install opencv-python mediapipe numpy

Запуск:
    python hand_tracker.py                  # калібрування (або 2 - збережене), далі вікно + термінал + Poppy
    python hand_tracker.py --voice --voice-device 3   # + голосові команди (мікрофон 3)
    python hand_tracker.py --voice --voice-lang uk    # українські команди
    python hand_tracker.py --no-robot       # без Poppy/V-REP, лише перевірка камери
    python hand_tracker.py --calibrate      # одразу калібрувати, без меню
    python hand_tracker.py --no-menu        # без меню, зі збереженим калібруванням
    python hand_tracker.py --camera 1       # інша камера
    python hand_tracker.py --no-window      # лише термінал
    python hand_tracker.py --no-pose        # без тіла (лише кисті, без ліктів)
    python hand_tracker.py --no-clear       # не очищати термінал, а друкувати підряд
    python hand_tracker.py --no-sound       # калібрування без звукових сигналів
    python hand_tracker.py --interval 0.2   # як часто оновлювати термінал (сек)

Цей файл - лише запуск і головний цикл; частини програми лежать у папці movement_tracker.

Вихід: клавіша  q  або  Esc  у вікні, або Ctrl+C у терміналі.
"""

import argparse
import sys
import time

import cv2

from movement_tracker import calibration, robot
from movement_tracker.angles import analyze_pose
from movement_tracker.calibration import CALIB, Calibrator, load_calib
from movement_tracker.detectors import WRIST, HandDetector, PoseDetector
from movement_tracker.hands import HandSearch, MotionTracker, hold_hands
from movement_tracker.pipeline import Pipeline
from movement_tracker.ui import (WINDOW, draw_calib, draw_overlay, draw_pose, draw_voice,
                                 print_terminal, start_menu)
from movement_tracker.voice_control import MODE_UA, handle_voice, voice_state, wave_step


# ----------------------------------------------------------------------------
# Головний цикл
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Відстеження руки та пальців (для Poppy)")
    ap.add_argument("--camera", type=int, default=0, help="номер камери (за замовч. 0)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--hands", type=int, default=2, help="скільки рук шукати (1 або 2)")
    ap.add_argument("--interval", type=float, default=0.3,
                    help="інтервал оновлення термінала, сек")
    ap.add_argument("--no-window", action="store_true", help="не показувати вікно")
    ap.add_argument("--no-clear", action="store_true", help="не очищати термінал")
    ap.add_argument("--no-mirror", action="store_true", help="не віддзеркалювати кадр")
    ap.add_argument("--no-pose", action="store_true",
                    help="не шукати тіло (лікті); руки Poppy — лише за кистю")
    ap.add_argument("--calibrate", action="store_true",
                    help="одразу калібрувати, без меню (руки вниз, потім T-поза)")
    ap.add_argument("--no-menu", action="store_true",
                    help="без меню: взяти збережене калібрування, а якщо його немає - калібрувати")
    ap.add_argument("--backend", choices=["auto", "dshow", "msmf"], default="auto",
                    help="як Windows відкриває камеру; для камери телефона спробуйте dshow")
    ap.add_argument("--no-robot", action="store_true",
                    help="не підключатися до Poppy/V-REP (перевірка камери)")
    ap.add_argument("--no-sound", action="store_true",
                    help="калібрування без звукових сигналів")
    ap.add_argument("--voice", action="store_true", help="слухати голосові команди")
    ap.add_argument("--voice-device", type=int, default=None, help="номер мікрофона")
    ap.add_argument("--voice-lang", choices=["uk", "en"], default="en", help="мова команд")
    args = ap.parse_args()
    if args.voice_device is not None and not args.voice:
        ap.error("--voice-device працює лише разом із --voice")

    calibration.SOUND = not args.no_sound
    if not args.no_robot:
        from poppy_humanoid import PoppyHumanoid
        robot.state.poppy = PoppyHumanoid(simulator='vrep', scene='keep-existing')

    api = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[args.backend]
    cap = cv2.VideoCapture(args.camera, api)
    if not cap.isOpened():
        sys.exit(f"Не вдалося відкрити камеру {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    detector = HandDetector(max_hands=args.hands)
    pose_detector = None if args.no_pose else PoseDetector()
    hand_search = HandSearch(detector)
    motion = MotionTracker()
    calibrator = Calibrator()
    voice = None

    def process(frame):
        """Моделі й кути для одного кадру; працює в потоці моделі (див. pipeline.py)."""
        pose = pose_detector.process(frame) if pose_detector else None
        pose_data = analyze_pose(pose) if pose is not None else None
        hands_raw = hand_search.process(frame, pose_data)
        return pose, pose_data, hands_raw

    pipeline = Pipeline(cap, process, mirror=not args.no_mirror)
    try:
        if pose_detector is not None:
            load_calib()
            if args.calibrate:
                choice = "calibrate"
            elif args.no_menu or args.no_window:
                choice = "saved" if CALIB else "calibrate"
            else:
                choice = start_menu(cap, mirror=not args.no_mirror)
            if choice == "quit":
                return
            if choice == "calibrate":
                calibrator.start()
            for lbl, c in CALIB.items() if choice == "saved" else ():
                print(f"Калібрування {lbl}: нуль ліктя {c['elbow_rest']:.0f}°, "
                      f"нуль вперед {c['flex_rest']:.0f}°, T-поза вбік {c['abduct_t']:.0f}°")
        if args.voice:
            from movement_tracker import voice_commands      # лише тут: без --voice Vosk і мікрофон не потрібні
            voice_commands.set_language(args.voice_lang)
            voice = voice_commands.VoiceCommands(device=args.voice_device)
            voice.start()
            print("Голосові команди: " +
                  ", ".join(p[0] for p in voice_commands.COMMANDS.values()))
        print(f"MediaPipe режим: {detector.mode}. Старт...")

        fps, last_t, last_print = 0.0, time.time(), 0.0
        pipeline.start()                     # меню вже не читає камеру
        while True:
            result = pipeline.get(timeout=0.05)
            if result is None:
                if pipeline.finished:
                    print("Кадр не отримано з камери.")
                    break
                if not args.no_window and cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break                    # кадру ще немає, але вікно відповідає
                continue
            now, frame = result.t, result.frame
            pose, pose_data, hands_raw = result.data

            dt = now - last_t
            last_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            hands_data = []
            for raw in hands_raw:
                wx = float(raw["points"][WRIST, 0])
                wy = float(raw["points"][WRIST, 1])
                vx, vy, direction = motion.update(raw["label"], wx, wy, now)
                data = {
                    "label": raw["label"],
                    "score": raw["score"],
                    "wrist": (wx, wy),
                    "velocity": (vx, vy),
                    "direction": direction,
                }
                hands_data.append(data)
                robot.on_hand_data(data)
            motion.forget_missing({h["label"] for h in hands_data})

            cmd = voice.poll() if voice else None
            if cmd:
                handle_voice(cmd, voice.last_heard, calibrator, now)

            if calibrator.stage != "idle":
                raw_now = analyze_pose(pose, apply_cal=False) if pose is not None else None
                calibrator.update(raw_now, now)     # Poppy стоїть, поки калібруємо
            elif voice_state["mode"] == "wave":
                wave_step(now)
            elif voice_state["mode"] == "follow":                    # без --voice завжди так
                robot.on_frame(hold_hands(hands_data, now), pose_data)     # уся логіка Poppy
            # paused / pose: Poppy нічого не отримує і стоїть, як стоїть

            if now - last_print >= args.interval:
                note = calibrator.text
                if voice:
                    note = " | ".join(t for t in (
                        note, f"Режим: {MODE_UA[voice_state['mode']]}; {voice_state['text']}") if t)
                print_terminal(hands_data, fps, clear=not args.no_clear,
                               pose_data=pose_data, note=note or None)
                last_print = now

            if not args.no_window:
                if pose is not None:
                    draw_pose(frame, pose, pose_data)
                draw_overlay(frame, hands_raw, hands_data, fps)
                if voice:
                    draw_voice(frame)
                draw_calib(frame, calibrator)
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        stopped = pipeline.stop()
        if stopped:                          # інакше потік ще читає камеру чи модель
            cap.release()
            detector.close()
        if voice:
            voice.stop()
        if stopped and pose_detector:
            pose_detector.close()
        cv2.destroyAllWindows()
        print("\nЗавершено.")


if __name__ == "__main__":
    main()
