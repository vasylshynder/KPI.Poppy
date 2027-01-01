# -*- coding: utf-8 -*-
"""Термінал, малювання у вікні й стартове меню."""
import math
import os
import sys
import time
from datetime import datetime

import cv2

from . import robot
from .angles import POSE_CONNECTIONS, point_ok
from .calibration import CALIB, CALIB_FILE
from .detectors import WRIST
from .hands import need_hands
from .voice_control import voice_state


# ----------------------------------------------------------------------------
# Вивід
# ----------------------------------------------------------------------------
def print_terminal(hands_data, fps, clear, pose_data=None, note=None):
    lines = []
    lines.append(f"=== Відстеження ===   FPS: {fps:5.1f}")
    lines.append(f"Poppy: {robot.state.status}")
    if note:
        lines.append(f"*** {note}")
    if pose_data:
        for label in ("Left", "Right"):
            a = pose_data[label]
            side = "Ліва " if label == "Left" else "Права"
            if a["visible"]:
                lines.append(f"  {side} рука (тіло): вперед {a['flex']:5.1f}°  "
                             f"вбік {a['abduct']:5.1f}°  лікоть {a['elbow']:5.1f}° "
                             f"(сирий {a['elbow_raw']:5.1f}°)")
            elif a["upper"]:
                lines.append(f"  {side} рука (тіло): вперед {a['flex']:5.1f}°  "
                             f"вбік {a['abduct']:5.1f}°  зап'ястя не видно, лікоть не рухаю")
            else:
                lines.append(f"  {side} рука (тіло): не видно плеча або ліктя")
    else:
        lines.append("  Тіло не знайдено (відійдіть, щоб було видно плечі й лікті)")
    if pose_data and not pose_data["Left"]["hips"]:
        lines.append("  (стегна поза кадром: кути рахуються від вертикалі)")
    if pose_data and not any(a["upper"] for a in pose_data.values()):
        lines.append("  ! Руки поза кадром: мають бути видні обидва плечі й лікті")
    if not need_hands(pose_data):
        lines.append("  Кисті не шукаю: обидві руки видно за точками тіла.")
    elif not hands_data:
        lines.append("  Кисті не знайдено.")
    for h in hands_data:
        side = "Ліва" if h["label"] == "Left" else "Права"
        lines.append(f"[{side} кисть]  впевненість {h['score']*100:.0f}%  |  "
                     f"зап'ястя x={h['wrist'][0]:.2f} y={h['wrist'][1]:.2f}  |  "
                     f"рух: {h['direction']}")
    out = "\n".join(lines)
    if clear:
        sys.stdout.write("\033[H\033[J" + out + "\n")
    else:
        sys.stdout.write(out + "\n" + "-" * 70 + "\n")
    sys.stdout.flush()


def draw_pose(frame, pose, pose_data):
    """Малює плечі, лікті, зап'ястя і кут ліктя."""
    h_img, w_img = frame.shape[:2]
    img, vis = pose["img"], pose["vis"]
    xy = [(int(x * w_img), int(y * h_img)) for x, y, _ in img]
    for a, b in POSE_CONNECTIONS:
        if point_ok(pose, a) and point_ok(pose, b):
            cv2.line(frame, xy[a], xy[b], (200, 200, 0), 3)
    for label, arm in pose_data.items():
        if not arm["visible"]:
            continue
        ex, ey = int(arm["elbow_px"][0] * w_img), int(arm["elbow_px"][1] * h_img)
        cv2.circle(frame, (ex, ey), 7, (0, 165, 255), -1)
        t = f"{label[0]} elbow {arm['elbow']:.0f} (raw {arm['elbow_raw']:.0f})"
        cv2.putText(frame, t, (ex + 10, ey), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(frame, t, (ex + 10, ey), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 1)


def draw_overlay(frame, hands_raw, hands_data, fps):
    h_img, w_img = frame.shape[:2]
    for raw, hd in zip(hands_raw, hands_data):
        cx = int(raw["points"][WRIST, 0] * w_img)
        cy = int(raw["points"][WRIST, 1] * h_img)
        cv2.circle(frame, (cx, cy), 10, (255, 120, 0), -1)
        t = f"{hd['label']} hand"
        cv2.putText(frame, t, (cx + 12, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(frame, t, (cx + 12, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

    cv2.putText(frame, f"FPS {fps:.0f}   q/Esc - exit", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    draw_motors(frame)


def draw_voice(frame):
    """Режим голосового керування: зелений - повторює рухи, жовтий - ні."""
    text = f"VOICE: {voice_state['mode'].upper()}"
    color = (0, 255, 0) if voice_state["mode"] == "follow" else (0, 200, 255)
    cv2.putText(frame, text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(frame, text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def draw_calib(frame, calibrator):
    """Підказки калібрування великими літерами вгорі вікна."""
    lines = calibrator.lines(time.time())
    if not lines:
        return
    h_img, w_img = frame.shape[:2]
    big = min(h_img // 10, w_img // 18)
    small = int(big * 0.55)
    cv2.rectangle(frame, (0, 0), (w_img, int(big * 1.5 + small * 1.5)), (0, 0, 0), -1)
    color = (0, 0, 255) if calibrator.holding else (0, 255, 255)
    font = cv2.FontFace("sans")          # шрифти Hershey (cv2.FONT_...) не мають кирилиці
    cv2.putText(frame, lines[0], (15, int(big * 1.1)), color, font, big, 700)
    cv2.putText(frame, lines[1], (15, int(big * 1.3 + small)), (255, 255, 255), font, small, 500)


def draw_motors(frame):
    """Кути, які зараз надіслано моторам Poppy (лівий нижній кут вікна)."""
    h_img = frame.shape[0]
    rows = []
    for side, name in (("l", "Poppy L"), ("r", "Poppy R")):
        vals = [robot.state.last_sent.get(f"{side}_{j}") for j in robot.ARM_MOTORS]
        txt = "  ".join(f"{lbl} {v:+5.0f}" if v is not None else f"{lbl}   --"
                        for lbl, v in zip(("sh_y", "sh_x", "elb"), vals))
        rows.append(f"{name}: {txt}")
    for k, t in enumerate(rows):
        y = h_img - 15 - (len(rows) - 1 - k) * 26
        cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)


# ----------------------------------------------------------------------------
# Стартове меню: калібруватися чи взяти збережене калібрування
# ----------------------------------------------------------------------------
WINDOW = "Hand tracker (Poppy)"
MENU_TIME = 5.0        # с: нічого не вибрали - калібрування починається само


def menu_items():
    """[(вибір, напис, пояснення)] - кнопки меню зверху вниз; клавіші 1, 2."""
    items = [("calibrate", "1  Калібрувати", "близько 30 с: руки вниз, потім Т-поза")]
    if CALIB:
        saved = ""
        if os.path.exists(CALIB_FILE):
            saved = f"від {datetime.fromtimestamp(os.path.getmtime(CALIB_FILE)):%d.%m.%Y %H:%M}; "
        items.append(("saved", "2  Взяти збережене", saved + "якщо людина й камера ті самі"))
    else:
        items.append(("none", "2  Без калібрування", "збереженого немає; кути будуть менш точні"))
    return items


def menu_rects(w, h, n):
    """Прямокутники кнопок (x0, y0, x1, y1) у пікселях кадру."""
    bh, gap = int(h * 0.22), int(h * 0.05)
    return [(int(w * 0.12), int(h * 0.28) + k * (bh + gap),
             int(w * 0.88), int(h * 0.28) + k * (bh + gap) + bh) for k in range(n)]


def menu_choice(items, rects, key, click, left=MENU_TIME):
    """Вибір за клавішею або кліком; "quit" - вихід; None - ще не вибрано.
    left - скільки секунд лишилося; коли час вийшов - калібрування."""
    if key in (ord("q"), 27):
        return "quit"
    for k, (item, (x0, y0, x1, y1)) in enumerate(zip(items, rects)):
        if key == ord("1") + k or (click and x0 <= click[0] <= x1 and y0 <= click[1] <= y1):
            return item[0]
    return "calibrate" if left <= 0 else None


def draw_menu(frame, items, rects, left=MENU_TIME):
    h, w = frame.shape[:2]
    frame[:] = frame // 3                # камеру видно, але текст читається
    font, white = cv2.FontFace("sans"), (255, 255, 255)
    big = min(h // 14, w // 24)
    small = int(big * 0.65)
    cv2.putText(frame, f"Калібрування почнеться через {max(1, math.ceil(left))}", (rects[0][0], int(h * 0.18)),
                white, font, int(big * 1.05), 700)
    for (_, title, hint), (x0, y0, x1, y1) in zip(items, rects):
        cv2.rectangle(frame, (x0, y0), (x1, y1), (90, 60, 20), -1)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 2)
        mid = (y0 + y1) // 2
        cv2.putText(frame, title, (x0 + 20, mid - small // 4), (0, 255, 255), font, big, 700)
        cv2.putText(frame, hint, (x0 + 20, mid + int(small * 1.4)), white, font, small, 500)
    cv2.putText(frame, "Натисніть 1 або 2 чи клацніть мишею.  Esc - вихід",
                (rects[0][0], int(h * 0.92)), white, font, small, 500)


def start_menu(cap, mirror=True):
    """Показує меню поверх камери; за MENU_TIME без вибору починає калібрування. Poppy тим часом стоїть.
    Повертає "calibrate", "saved", "none" або "quit"."""
    clicks, items = [], menu_items()
    print(f"Калібрування почнеться само за {MENU_TIME:.0f} с. У вікні: 1 - почати зараз, 2 - " +
          ("взяти збережене." if CALIB else "без калібрування."))
    t0 = None                            # відлік - від першого показаного кадру
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, lambda event, x, y, *_:
                         clicks.append((x, y)) if event == cv2.EVENT_LBUTTONDOWN else None)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Кадр не отримано з камери.")
                return "quit"
            if mirror:
                frame = cv2.flip(frame, 1)
            rects = menu_rects(frame.shape[1], frame.shape[0], len(items))
            t0 = t0 or time.time()
            left = MENU_TIME - (time.time() - t0)
            draw_menu(frame, items, rects, left)
            cv2.imshow(WINDOW, frame)
            choice = menu_choice(items, rects, cv2.waitKey(1) & 0xFF,
                                 clicks.pop(0) if clicks else None, left)
            if choice:
                return choice
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # закрили хрестиком
                return "quit"
    finally:
        try:
            cv2.setMouseCallback(WINDOW, lambda *_: None)
        except cv2.error:
            pass                         # вікно вже закрите
