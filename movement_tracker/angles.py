# -*- coding: utf-8 -*-
"""Кути рук людини з точок MediaPipe Pose."""
import math

import numpy as np

from .calibration import CALIB, apply_calibration, forearm_bend


# ----------------------------------------------------------------------------
# Геометрія
# ----------------------------------------------------------------------------
def angle_at(a, b, c):
    """Кут у точці b (градуси) між відрізками b->a і b->c. 180 = прямо."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-9:
        return 180.0
    cos = float(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))
    return math.degrees(math.acos(cos))


# Індекси точок MediaPipe Pose
P_NOSE = 0
P_SHOULDER = {"Left": 11, "Right": 12}
P_ELBOW = {"Left": 13, "Right": 14}
P_WRIST = {"Left": 15, "Right": 16}
P_HIP = {"Left": 23, "Right": 24}
POSE_CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
                    (11, 23), (12, 24), (23, 24)]

# У дзеркальному кадрі Pose теж плутає ліву/праву сторону тіла.
# Якщо в терміналі ліва рука показується як права — поставте False.
SWAP_POSE = True
MIN_VISIBILITY = 0.5   # нижче цього вважаємо, що точку не видно
FLEX_DEADZONE = 20     # підняття менше цього кута — це шум моделі, а не рух
ABDUCT_DEADZONE = 20   # відведення менше цього кута — теж шум
ELBOW_DEADZONE = 25    # згин ліктя менше цього кута — теж шум
CAL_DEADZONE = 8       # після калібрування нуль уже віднято, лишається лише дрібний шум
DEPTH_TRUST = 1.0      # наскільки вірити глибині (відстань до камери) від MediaPipe: 1 = повністю.
                       # Глибина з однієї камери шумна і "переводить" рухи вбік у рухи вперед. З моделлю lite
                       # тут було 0.5, але full точніша, а приглушення занижує рухи вперед.
ELBOW_2D_DEADZONE = 15 # згин за довжиною передпліччя: менше - шум (довжина майже не змінюється)
ELBOW_2D_FROM = 25     # плече підняте менше цього кута: лікоть за довжиною передпліччя в кадрі
ELBOW_2D_TO = 40       # більше цього: лікоть за 3D-точками моделі; між ними - плавний перехід
FRAME_MARGIN = 0.02    # точка ближче до краю кадру, ніж це, вважається поза кадром
UP_BLEND_FROM = 150    # рука піднята вище цього кута: "вбік" починає плавно переходити в "вгору"
UP_BLEND_TO = 175      # тут рука вже просто вгору


def _deadzone(v, dz, full=None):
    """Плавна мертва зона: до dz -> 0, від dz до 2*dz плавно наростає,
    від 2*dz — кут без змін (90° лишається 90°). Без стрибка на межі."""
    if v <= dz:
        return 0.0
    if v < 2 * dz:
        return (v - dz) * 2.0
    return v


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _in_frame(img, idx):
    x, y = float(img[idx, 0]), float(img[idx, 1])
    return FRAME_MARGIN <= x <= 1 - FRAME_MARGIN and FRAME_MARGIN <= y <= 1 - FRAME_MARGIN


def point_ok(pose, idx):
    """Точку справді видно: висока видимість І вона всередині кадру (а не вгадана за краєм)."""
    return pose["vis"][idx] >= MIN_VISIBILITY and _in_frame(pose["img"], idx)


def _forearm(pose, s, e, wr):
    """Передпліччя в кадрі (вбік, вниз, уздовж плечової кістки), у довжинах тулуба:
    так воно не залежить від відстані до камери."""
    img = np.asarray(pose["img"], dtype=float)[:, :2] * [pose.get("aspect", 4 / 3), 1.0]
    torso = float(np.linalg.norm((img[11] + img[12]) / 2 - (img[23] + img[24]) / 2))
    if torso <= 1e-6:
        return None
    fore = (img[wr] - img[e]) / torso
    return float(fore[0]), float(fore[1]), float(np.dot(fore, _unit(img[e] - img[s])))


def analyze_pose(pose, apply_cal=True):
    """
    Рахує кути рук людини в градусах.
    Повертає {'Left': {...}, 'Right': {...}}; для кожної руки:
      visible  — чи видно плече, лікоть і зап'ястя;
      upper    — чи видно плече й лікоть: цього досить, щоб рухати плече Poppy;
      flex     — підняття руки вперед: 0 = вниз, 90 = вперед, 180 = вгору;
      abduct   — відведення вбік:     0 = вниз, 90 = вбік;
      elbow    — згин ліктя:          0 = рука пряма, 90 = зігнута під прямим кутом;
      forearm  — передпліччя в кадрі (_forearm) або None, якщо не видно стегон чи зап'ястя;
      elbow_px — де лікоть у кадрі (для малювання).
    """
    w, vis = pose["world"].copy(), pose["vis"]
    w[:, 2] *= DEPTH_TRUST     # менше 1 = приглушуємо ненадійну глибину
    names = {"Left": "Right", "Right": "Left"} if SWAP_POSE else {"Left": "Left", "Right": "Right"}

    sh_mid = (w[11] + w[12]) / 2
    hip_mid = (w[23] + w[24]) / 2
    across = _unit(w[11] - w[12])
    hips_ok = all(point_ok(pose, i) for i in (23, 24))
    if hips_ok:
        down = _unit(hip_mid - sh_mid)                   # вниз уздовж тулуба
    else:
        # Стегна поза кадром: вважаємо, що людина стоїть рівно, і беремо вертикаль
        # (у світових координатах MediaPipe вісь y дивиться вниз)
        v = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        down = _unit(v - np.dot(v, across) * across)
    fwd = _unit(np.cross(down, across))                  # вперед від грудей
    if np.dot(w[P_NOSE] - sh_mid, fwd) < 0:              # ніс має бути попереду
        fwd = -fwd

    # Тулуб — опора для всіх кутів. Обидва плечі мають бути в кадрі;
    # стегна бажані, але без них використовуємо вертикаль (див. вище).
    torso_ok = all(point_ok(pose, i) for i in (11, 12))

    out = {}
    for person_side, mp_side in names.items():
        s, e, wr = P_SHOULDER[mp_side], P_ELBOW[mp_side], P_WRIST[mp_side]
        wrist_ok = point_ok(pose, wr)
        upper_ok = torso_ok and all(point_ok(pose, i) for i in (s, e))
        outward = _unit(w[s] - w[P_SHOULDER["Right" if mp_side == "Left" else "Left"]])

        upper = _unit(w[e] - w[s])                       # плечова кістка
        # загальне підняття руки (0..180) і напрямок (вперед / вбік)
        elev = math.degrees(math.acos(float(np.clip(np.dot(upper, down), -1, 1))))
        phi = math.atan2(float(np.dot(upper, outward)), float(np.dot(upper, fwd)))
        flex = elev * max(0.0, math.cos(phi))
        abduct = elev * max(0.0, math.sin(phi))
        # Біля вертикалі напрямок "вперед/вбік" стає невизначеним (рука дивиться
        # вгору), тож від UP_BLEND_FROM до UP_BLEND_TO плавно переводимо все в підняття вгору.
        if elev > UP_BLEND_FROM:
            t = min(1.0, (elev - UP_BLEND_FROM) / (UP_BLEND_TO - UP_BLEND_FROM))
            flex = flex * (1 - t) + elev * t
            abduct = abduct * (1 - t)
        elbow = 180.0 - angle_at(w[s], w[e], w[wr])
        elbow_raw = elbow
        forearm = _forearm(pose, s, e, wr) if wrist_ok and hips_ok else None

        # apply_cal=False -> сирі кути (для калібрування), без поправок
        if apply_cal:
            calibrated = person_side in CALIB
            if calibrated:
                flex, abduct, elbow = apply_calibration(person_side, flex, abduct, elbow)
            # Зап'ястя нижче стегон — рука опущена і пряма, що б не показав шум моделі
            if wrist_ok and hips_ok and float(np.dot(w[wr] - hip_mid, down)) > 0:
                flex = abduct = elbow = 0.0
            flex = _deadzone(flex, CAL_DEADZONE if calibrated else FLEX_DEADZONE)
            abduct = _deadzone(abduct, CAL_DEADZONE if calibrated else ABDUCT_DEADZONE)
            elbow = _deadzone(elbow, CAL_DEADZONE if calibrated else ELBOW_DEADZONE)
            # Опущене плече: 3D-точки майже не відрізняють пряму руку від зігнутої на 45°,
            # а передпліччя, зігнуте до камери, в кадрі помітно коротшає
            bend = forearm_bend(person_side, forearm) if calibrated else None
            if bend is not None and elev < ELBOW_2D_TO:
                k = min(1.0, (ELBOW_2D_TO - elev) / (ELBOW_2D_TO - ELBOW_2D_FROM))
                elbow = k * _deadzone(bend, ELBOW_2D_DEADZONE) + (1 - k) * elbow
        out[person_side] = {
            "visible": upper_ok and wrist_ok,
            "upper": upper_ok,
            "flex": round(flex, 1),
            "abduct": round(abduct, 1),
            "elbow": round(elbow, 1),
            "elbow_raw": round(elbow_raw, 1),
            "hips": hips_ok,
            "forearm": forearm,
            "elbow_px": (float(pose["img"][e, 0]), float(pose["img"][e, 1])),
        }
    return out
