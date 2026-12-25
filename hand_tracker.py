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

Вихід: клавіша  q  або  Esc  у вікні, або Ctrl+C у терміналі.
"""

import argparse
import math
import os
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime

import cv2
import numpy as np

poppy = None   # створюється в main(); None = працюємо без робота (--no-robot)
try:
    import mediapipe as mp
except ImportError:
    sys.exit("Не встановлено mediapipe. Виконайте:  pip install mediapipe")


# ----------------------------------------------------------------------------
# Зап'ястя (індекс 0 у MediaPipe Hands)
# ----------------------------------------------------------------------------
WRIST = 0


# MediaPipe плутає ліву/праву руку в дзеркальному кадрі — міняємо мітки місцями.
# Якщо колись знову стане навпаки, поставте False.
SWAP_HANDS = True


def fix_label(label):
    if SWAP_HANDS:
        return {"Left": "Right", "Right": "Left"}.get(label, label)
    return label


MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")


# ----------------------------------------------------------------------------
# Детектор: підтримує і старий API (mp.solutions), і новий (mp.tasks)
# ----------------------------------------------------------------------------
class HandDetector:
    """Повертає список рук: [{'points': np.array(21,3), 'label': 'Left'/'Right', 'score': float}]"""

    def __init__(self, max_hands=2, det_conf=0.4, track_conf=0.3):
        self.mode = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.mode = "solutions"
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                model_complexity=1,
                min_detection_confidence=det_conf,
                min_tracking_confidence=track_conf,
            )
        else:
            self.mode = "tasks"
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            if not os.path.exists(MODEL_FILE):
                print("Завантажую модель руки (~8 МБ)...")
                urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODEL_FILE),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=det_conf,
                min_hand_presence_confidence=det_conf,
                min_tracking_confidence=track_conf,
            )
            self._hands = vision.HandLandmarker.create_from_options(options)
            self._t0 = time.time()
            self._last_ts = -1

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        hands = []
        if self.mode == "solutions":
            res = self._hands.process(rgb)
            if res.multi_hand_landmarks:
                for lms, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    pts = np.array([[p.x, p.y, p.z] for p in lms.landmark], dtype=np.float32)
                    c = hd.classification[0]
                    hands.append({"points": pts, "label": fix_label(c.label),
                                  "score": c.score})
        else:
            ts = int((time.time() - self._t0) * 1000)
            if ts <= self._last_ts:
                ts = self._last_ts + 1
            self._last_ts = ts
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._hands.detect_for_video(image, ts)
            for lms, hd in zip(res.hand_landmarks, res.handedness):
                pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
                hands.append({"points": pts, "label": fix_label(hd[0].category_name),
                              "score": hd[0].score})
        return hands

    def close(self):
        try:
            self._hands.close()
        except Exception:
            pass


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


# ----------------------------------------------------------------------------
# Поза тіла: плечі, лікті, зап'ястя (MediaPipe Pose)
# ----------------------------------------------------------------------------
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_full/float16/1/pose_landmarker_full.task")
POSE_MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "pose_landmarker_full.task")   # full бачить глибину краще за lite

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
CAL_ELBOW_MAX = 45     # калібрування: більший згин у позі "руки вниз" = людина не в позі. Пряму руку модель
                       # full бачить зігнутою на 24-35°, а зігнуту під прямим кутом - на 65° і більше
FRAME_MARGIN = 0.02    # точка ближче до краю кадру, ніж це, вважається поза кадром
UP_BLEND_FROM = 150    # рука піднята вище цього кута: "вбік" починає плавно переходити в "вгору"
UP_BLEND_TO = 175      # тут рука вже просто вгору
ANGLE_SMOOTH_N = 5     # скільки останніх кадрів усереднювати (медіана)


class PoseDetector:
    """Повертає {'img': np.array(33,3), 'world': np.array(33,3), 'vis': np.array(33)} або None."""

    def __init__(self, det_conf=0.5, track_conf=0.5):
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            self.mode = "solutions"
            self._pose = mp.solutions.pose.Pose(
                model_complexity=0, min_detection_confidence=det_conf,
                min_tracking_confidence=track_conf)
        else:
            self.mode = "tasks"
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            if not os.path.exists(POSE_MODEL_FILE):
                print("Завантажую модель пози (~9 МБ)...")
                urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_FILE)
            options = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_FILE),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=det_conf,
                min_pose_presence_confidence=det_conf,
                min_tracking_confidence=track_conf,
            )
            self._pose = vision.PoseLandmarker.create_from_options(options)
            self._t0 = time.time()
            self._last_ts = -1

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.mode == "solutions":
            res = self._pose.process(rgb)
            if not res.pose_landmarks or not res.pose_world_landmarks:
                return None
            img_lms = res.pose_landmarks.landmark
            world_lms = res.pose_world_landmarks.landmark
        else:
            ts = int((time.time() - self._t0) * 1000)
            if ts <= self._last_ts:
                ts = self._last_ts + 1
            self._last_ts = ts
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._pose.detect_for_video(image, ts)
            if not res.pose_landmarks or not res.pose_world_landmarks:
                return None
            img_lms = res.pose_landmarks[0]
            world_lms = res.pose_world_landmarks[0]
        return {
            "img": np.array([[p.x, p.y, p.z] for p in img_lms], dtype=np.float32),
            "world": np.array([[p.x, p.y, p.z] for p in world_lms], dtype=np.float32),
            "vis": np.array([getattr(p, "visibility", 1.0) or 0.0 for p in img_lms],
                            dtype=np.float32),
        }

    def close(self):
        try:
            self._pose.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Калібрування: ваші нулі та масштаб відведення
# ----------------------------------------------------------------------------
CALIB = {}             # {"Left": {...}, "Right": {...}} — заповнюється калібруванням
CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poppy_calib.json")


def load_calib():
    import json
    if not os.path.exists(CALIB_FILE):
        return False
    with open(CALIB_FILE, encoding="utf-8") as f:
        CALIB.update(json.load(f))
    return bool(CALIB)


def save_calib():
    import json
    with open(CALIB_FILE, "w", encoding="utf-8") as f:
        json.dump(CALIB, f, ensure_ascii=False, indent=2)


def _minus_rest(angle, rest):
    """Віднімає нуль опущеної руки; поправка плавно спадає до 0 на 90°, бо там модель кут уже не завищує."""
    return angle if angle >= 90.0 else max(0.0, (angle - rest) * 90.0 / (90.0 - rest))


def _apply_cal(label, flex, abduct, elbow):
    """Віднімає ваші нулі і масштабує відведення так, щоб T-поза давала 90°.
    Вище T-пози - окремий масштаб, щоб рука вгору лишалась 180° (інакше «Y» завищується)."""
    c = CALIB[label]
    flex = _minus_rest(flex, c["flex_rest"])
    elbow = _minus_rest(elbow, c["elbow_rest"])
    span = c["abduct_t"] - c["abduct_rest"]
    if span > 20 and abduct > c["abduct_t"]:
        abduct = 90.0 + (abduct - c["abduct_t"]) * 90.0 / max(1.0, 180.0 - c["abduct_t"])
    elif span > 20:
        abduct = max(0.0, (abduct - c["abduct_rest"]) * 90.0 / span)
    else:
        abduct = max(0.0, abduct - c["abduct_rest"])
    return flex, abduct, elbow


SOUND = True   # False (--no-sound) - без сигналів, лише підказки на екрані


def _beep(times):
    """Короткі сигнали в окремому потоці, щоб не зупиняти кадри (лише Windows)."""
    if not SOUND:
        return
    try:
        import winsound
    except ImportError:
        return
    threading.Thread(target=lambda: [winsound.Beep(1000, 200) for _ in range(times)],
                     daemon=True).start()


class Calibrator:
    """Руки вниз, пауза, T-поза; рахує медіани кутів. Якщо спробу відхилено - починає знову.
    Сигнали: 1 - тримайте руки вниз, 2 - піднімайте в T-позу, 1 - тримайте, 3 - готово."""
    STAGE_TIME = 3.0
    PREP_TIME = 15.0       # час, щоб стати в кадр перед кожною спробою
    TPREP_TIME = 6.0       # час, щоб підняти руки в T-позу
    MSG_TIME = 5.0         # скільки показувати підсумкове повідомлення
    MAX_TRIES = 3

    def __init__(self):
        self.stage = "idle"    # idle / prep / rest / tprep / tpose
        self._text = ""        # підсумок для термінала й вікна
        self._done_t = None
        self._t0 = 0.0
        self._try = 0
        self._ok = False
        self._rest = {}
        self._samples = {"Left": [], "Right": []}

    @property
    def text(self):
        """Повідомлення для термінала."""
        return " - ".join(self.lines(time.time()))

    def lines(self, now):
        """[великий рядок, пояснення] для вікна; [] - показувати нічого."""
        if self.stage == "idle":
            if self._done_t is None or now - self._done_t > self.MSG_TIME:
                return []
            return ["Калібрування готове" if self._ok else "Калібрування не вдалося", self._text]
        length = {"prep": self.PREP_TIME, "tprep": self.TPREP_TIME}.get(self.stage, self.STAGE_TIME)
        left = max(0, math.ceil(length - (now - self._t0)))
        if self.stage == "prep":
            return [f"Руки ВНИЗ, приготуйтесь: {left}",
                    self._text or "мають бути видні голова, стегна й витягнуті руки"]
        if self.stage == "rest":
            return [f"ТРИМАЙТЕ руки ВНИЗ: {left}", "руки прямі, стійте рівно"]
        if self.stage == "tprep":
            return [f"Піднімайте руки В СТОРОНИ: {left}", "прямі руки на рівні плечей (Т-поза)"]
        return [f"ТРИМАЙТЕ Т-позу: {left}", "прямі руки на рівні плечей"]

    @property
    def holding(self):
        return self.stage in ("rest", "tpose")

    def start(self):
        self._try, self._text, self._done_t = 0, "", None
        self._enter("prep", time.time())

    def _enter(self, stage, now, beeps=0):
        self.stage, self._t0 = stage, now
        self._samples = {"Left": [], "Right": []}
        if beeps:
            _beep(beeps)

    def update(self, raw, now):
        """raw — analyze_pose(pose, apply_cal=False) або None, якщо тіла немає."""
        passed = now - self._t0
        if self.stage == "prep" and passed >= self.PREP_TIME:
            self._enter("rest", now, 1)
        elif self.stage == "rest" and passed >= self.STAGE_TIME:
            self._rest = self._medians()
            self._enter("tprep", now, 2)
        elif self.stage == "tprep" and passed >= self.TPREP_TIME:
            self._enter("tpose", now, 1)
        elif self.stage == "tpose" and passed >= self.STAGE_TIME:
            self._finish(now)
        if self.holding and raw:
            for label in ("Left", "Right"):
                a = raw[label]
                if a["visible"]:
                    self._samples[label].append((a["flex"], a["abduct"], a["elbow"]))

    def _medians(self):
        out = {}
        for label, rows in self._samples.items():
            if rows:
                out[label] = np.median(np.array(rows), axis=0)
        return out

    def _finish(self, now):
        names = {"Left": "ліва", "Right": "права"}
        tpose = self._medians()
        good, bad = {}, []
        for label in ("Left", "Right"):
            if label not in self._rest or label not in tpose:
                bad.append(f"{names[label]}: не видно")
                continue
            rf, ra, re_ = self._rest[label]
            _, ta, _ = tpose[label]
            if re_ > CAL_ELBOW_MAX or rf > 35:
                bad.append(f"{names[label]}: не внизу")
            elif ta - ra < 40:
                bad.append(f"{names[label]}: не Т-поза")
            else:
                good[label] = {"flex_rest": float(rf), "abduct_rest": float(ra),
                               "elbow_rest": float(re_), "abduct_t": float(ta)}
                continue
            print(f"\nКалібрування, {names[label]}: руки вниз лікоть {re_:.0f}°, вперед {rf:.0f}°; "
                  f"T-поза вбік {ta:.0f}°")
        self._try += 1
        if bad and self._try < self.MAX_TRIES:
            self._text = "Ще раз. " + "; ".join(bad)
            self._enter("prep", now)
            return
        # остання спроба: зберігаємо те, що вдалося, хоча б для однієї руки
        self._ok, self._text = not bad, "; ".join(bad)
        if good:
            CALIB.update(good)
            save_calib()
            if bad:
                self._text = f"збережено лише {names[next(iter(good))]}; " + self._text
        self._enter("idle", now, 3)
        self._done_t = now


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


def _point_ok(pose, idx):
    """Точку справді видно: висока видимість І вона всередині кадру (а не вгадана за краєм)."""
    return pose["vis"][idx] >= MIN_VISIBILITY and _in_frame(pose["img"], idx)


def analyze_pose(pose, apply_cal=True):
    """
    Рахує кути рук людини в градусах.
    Повертає {'Left': {...}, 'Right': {...}}; для кожної руки:
      visible  — чи видно плече, лікоть і зап'ястя;
      upper    — чи видно плече й лікоть: цього досить, щоб рухати плече Poppy;
      flex     — підняття руки вперед: 0 = вниз, 90 = вперед, 180 = вгору;
      abduct   — відведення вбік:     0 = вниз, 90 = вбік;
      elbow    — згин ліктя:          0 = рука пряма, 90 = зігнута під прямим кутом;
      elbow_px — де лікоть у кадрі (для малювання).
    """
    w, vis = pose["world"].copy(), pose["vis"]
    w[:, 2] *= DEPTH_TRUST     # менше 1 = приглушуємо ненадійну глибину
    names = {"Left": "Right", "Right": "Left"} if SWAP_POSE else {"Left": "Left", "Right": "Right"}

    sh_mid = (w[11] + w[12]) / 2
    hip_mid = (w[23] + w[24]) / 2
    across = _unit(w[11] - w[12])
    hips_ok = all(_point_ok(pose, i) for i in (23, 24))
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
    torso_ok = all(_point_ok(pose, i) for i in (11, 12))

    out = {}
    for person_side, mp_side in names.items():
        s, e, wr = P_SHOULDER[mp_side], P_ELBOW[mp_side], P_WRIST[mp_side]
        wrist_ok = _point_ok(pose, wr)
        upper_ok = torso_ok and all(_point_ok(pose, i) for i in (s, e))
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

        # apply_cal=False -> сирі кути (для калібрування), без поправок
        if apply_cal:
            calibrated = person_side in CALIB
            if calibrated:
                flex, abduct, elbow = _apply_cal(person_side, flex, abduct, elbow)
            # Зап'ястя нижче стегон — рука опущена і пряма, що б не показав шум моделі
            if wrist_ok and hips_ok and float(np.dot(w[wr] - hip_mid, down)) > 0:
                flex = abduct = elbow = 0.0
            flex = _deadzone(flex, CAL_DEADZONE if calibrated else FLEX_DEADZONE)
            abduct = _deadzone(abduct, CAL_DEADZONE if calibrated else ABDUCT_DEADZONE)
            elbow = _deadzone(elbow, CAL_DEADZONE if calibrated else ELBOW_DEADZONE)
        out[person_side] = {
            "visible": upper_ok and wrist_ok,
            "upper": upper_ok,
            "flex": round(flex, 1),
            "abduct": round(abduct, 1),
            "elbow": round(elbow, 1),
            "elbow_raw": round(elbow_raw, 1),
            "hips": hips_ok,
            "elbow_px": (float(pose["img"][e, 0]), float(pose["img"][e, 1])),
        }
    return out


# ----------------------------------------------------------------------------
# Відстеження руху зап'ястя
# ----------------------------------------------------------------------------
class MotionTracker:
    def __init__(self, window=0.25):
        self.window = window               # сек, за який рахуємо швидкість
        self.hist = {}                     # label -> deque[(t, x, y)]

    def update(self, label, x, y, t):
        d = self.hist.setdefault(label, deque())
        d.append((t, x, y))
        while d and t - d[0][0] > self.window:
            d.popleft()
        if len(d) < 2:
            return 0.0, 0.0, "стоїть"
        t0, x0, y0 = d[0]
        dt = max(t - t0, 1e-3)
        vx, vy = (x - x0) / dt, (y - y0) / dt   # частки кадру за секунду
        speed = math.hypot(vx, vy)
        if speed < 0.15:
            return vx, vy, "стоїть"
        dirs = []
        if abs(vy) > 0.5 * speed:
            dirs.append("вгору" if vy < 0 else "вниз")
        if abs(vx) > 0.5 * speed:
            dirs.append("вліво" if vx < 0 else "вправо")
        return vx, vy, " і ".join(dirs)

    def forget_missing(self, present_labels):
        for k in list(self.hist):
            if k not in present_labels:
                del self.hist[k]


# ----------------------------------------------------------------------------
# Керування Poppy
# ----------------------------------------------------------------------------
# Правила (перевіряються щокадру, зверху вниз):
#   1. Ні рук, ні тіла немає довше NO_HANDS_TIME -> Poppy у DEFAULT_POSE.
#   2. Інакше -> руки Poppy повторюють ваші:
#        * видно плече, лікоть і зап'ястя (Pose) -> плече вперед/вбік + згин ліктя;
#        * видно лише кисть                      -> плече за висотою кисті, лікоть прямий.
#
# УСІ КУТИ ТА ЗНАКИ ПЕРЕВІРТЕ У V-REP — у різних версій Poppy вони можуть
# відрізнятися. Почніть з малих значень.

DEFAULT_POSE = {                 # положення "за замовчуванням" (градуси)
    "head_y": 0, "head_z": 0,
    "l_shoulder_y": 0, "r_shoulder_y": 0,
    "l_shoulder_x": 0, "r_shoulder_x": 0,
    "l_elbow_y": 0, "r_elbow_y": 0,
}
ARM_UP = -150          # shoulder_y, рука вгору (якщо йде назад — поставте +150)
SHOULDER_Y_SIGN = -1   # знак shoulder_y для підняття вперед (узгоджений з ARM_UP)
SIDE_MAX = 135         # shoulder_x, максимум відведення вбік. Було 90 — лише програмне обмеження:
                       # перевірка в V-REP показала, що shoulder_x фізично доходить до 135°
                       # (межі суглоба від -20° до 195°)
L_SIDE_SIGN = 1        # знак "вбік" для лівого плеча Poppy
R_SIDE_SIGN = -1       # знак "вбік" для правого плеча Poppy
ELBOW_SIGN = -1        # знак згину ліктя (якщо лікоть гнеться назад — поставте 1)
ELBOW_MAX = 130        # максимальний згин ліктя Poppy, градуси

MIRROR = True          # True: ваша ліва рука -> права рука Poppy (як дзеркало)
                       # False: ваша ліва -> ліва рука Poppy

# Запасний режим (тіла не видно, лише кисть): висота кисті -> кут плеча
FOLLOW_Y_DOWN = 0.85   # зап'ястя тут (низ кадру)  -> рука Poppy опущена
FOLLOW_Y_UP = 0.20     # зап'ястя тут (верх кадру) -> рука Poppy вгорі
FOLLOW_X_RANGE = 0.40  # на скільки (частка кадру) відвести руку від центру для SIDE_MAX

SMOOTH = 0.3           # згладжування 0..1 (менше = плавніше, але повільніше)
SEND_EVERY = 0.05      # не частіше ніж раз на 50 мс надсилати команди
MIN_STEP = 2.0         # не надсилати зміни менші за 2°
MOVE_TIME = 1.0        # тривалість плавних рухів (default), сек
NO_HANDS_TIME = 1.0    # скільки секунд без рук/тіла до переходу в default
ARM_HOLD_MAX = 2.0     # скільки секунд тримати невидиму руку; потім вона плавно опускається

ARM_MOTORS = ("shoulder_y", "shoulder_x", "elbow_y")

_mode = None           # "default" / "follow"
_status = "очікування"  # текст для термінала
_last_seen = 0.0       # коли востаннє бачили руку або тіло
_smooth = {}           # згладжені кути для режиму повторення
_hist = {}             # останні цілі для кожного мотора (для медіани)
_last_sent = {}        # останній надісланий кут для кожного мотора
_last_send_t = 0.0
_arm_seen_t = {}       # мотор -> коли востаннє бачили відповідну частину руки


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _send(motor, pos, smooth):
    """smooth=True — плавний рух за MOVE_TIME; False — одразу (для повторення)."""
    _last_sent[motor] = pos
    if poppy is None:          # режим без робота: лише запам'ятовуємо кут
        return
    m = getattr(poppy, motor)
    if smooth:
        m.goto_position(pos, MOVE_TIME, wait=False)
    else:
        m.goal_position = pos


def set_pose(pose):
    """Плавно ставить мотори в позицію; надсилає лише те, що змінилось."""
    for motor, pos in pose.items():
        if _last_sent.get(motor) != pos:
            _send(motor, pos, smooth=True)


def _set_mode(mode, status):
    global _mode, _status
    if mode != _mode:
        _smooth.clear()
    _mode, _status = mode, status


def _arm_side(label):
    """Яким плечем Poppy керує ця рука людини: 'l' або 'r'."""
    if MIRROR:
        return "r" if label == "Left" else "l"
    return "l" if label == "Left" else "r"


def _targets_from_pose(arm, side):
    """Кути Poppy з кутів руки людини (Pose)."""
    side_sign = L_SIDE_SIGN if side == "l" else R_SIDE_SIGN
    return {
        f"{side}_shoulder_y": SHOULDER_Y_SIGN * _clamp(arm["flex"], 0, abs(ARM_UP)),
        f"{side}_shoulder_x": side_sign * _clamp(arm["abduct"], 0, SIDE_MAX),
        f"{side}_elbow_y": ELBOW_SIGN * _clamp(arm["elbow"], 0, ELBOW_MAX),
    }


def _targets_from_hand(h, side):
    """Запасний варіант: кути Poppy з положення кисті в кадрі."""
    x, y = h["wrist"]
    up = _clamp((FOLLOW_Y_DOWN - y) / (FOLLOW_Y_DOWN - FOLLOW_Y_UP), 0, 1)
    out = (0.5 - x) if h["label"] == "Left" else (x - 0.5)
    out = _clamp(out / FOLLOW_X_RANGE, 0, 1)
    side_sign = L_SIDE_SIGN if side == "l" else R_SIDE_SIGN
    return {
        f"{side}_shoulder_y": ARM_UP * up,
        f"{side}_shoulder_x": side_sign * SIDE_MAX * out,
        f"{side}_elbow_y": DEFAULT_POSE[f"{side}_elbow_y"],
    }


def need_hands(pose_data):
    """Чи шукати кисті: вони лише запасний варіант для руки, якої не видно за точками тіла.
    Пошук кистей забирає близько половини часу на кадр."""
    return not pose_data or not all(a["upper"] for a in pose_data.values())


def follow_arms(hands_data, pose_data, now):
    """Руки Poppy повторюють руки людини, які видно на камері.
    Руку, яку не видно, Poppy не рухає: мотори тримають її останнє положення.
    Не видно лише зап'ястя - плече рухається далі, а лікоть тримається."""
    global _last_send_t
    targets, sources, held = {}, [], set()

    for label in ("Left", "Right"):
        side = _arm_side(label)
        name_ua = "ліва" if label == "Left" else "права"
        arm = pose_data.get(label) if pose_data else None
        hand = next((h for h in hands_data if h["label"] == label), None)
        if arm and arm["upper"]:
            both = _targets_from_pose(arm, side)
            if not arm["visible"]:
                del both[f"{side}_elbow_y"]      # без зап'ястя згин ліктя невідомий
            targets.update(both)
            sources.append(f"{name_ua}: тіло" + ("" if arm["visible"] else " (без зап'ястя)"))
        elif hand is not None:
            targets.update(_targets_from_hand(hand, side))
            sources.append(f"{name_ua}: кисть")
        else:
            held_for = now - _arm_seen_t.get(f"{side}_shoulder_y", now)
            sources.append(f"{name_ua}: не видно, " +
                           ("опускаю" if held_for > ARM_HOLD_MAX else "тримаю"))

    # Рука (або лише лікоть) не видна: спершу тримаємо її на місці ARM_HOLD_MAX с,
    # потім плавно опускаємо в default (щоб не залишалась піднятою назавжди)
    for side in ("l", "r"):
        for joint in ARM_MOTORS:
            name = f"{side}_{joint}"
            if name in targets:
                _arm_seen_t[name] = now
                continue
            if now - _arm_seen_t.get(name, now) > ARM_HOLD_MAX:
                targets[name] = DEFAULT_POSE[name]
            else:
                targets[name] = _smooth.get(name, _last_sent.get(name, DEFAULT_POSE[name]))
            held.add(name)
            _hist.pop(name, None)      # стара історія не змішається з новими кутами

    # медіана за останні кадри прибирає одиничні стрибки моделі (лише для видимих рук)
    for motor in list(targets):
        if motor in held:
            continue
        h = _hist.setdefault(motor, deque(maxlen=ANGLE_SMOOTH_N))
        h.append(targets[motor])
        targets[motor] = float(np.median(h))

    # згладжування, щоб робот не тремтів
    for motor, target in targets.items():
        prev = _smooth.get(motor, _last_sent.get(motor, target))
        _smooth[motor] = prev + SMOOTH * (target - prev)

    # надсилаємо не надто часто і лише помітні зміни
    if now - _last_send_t >= SEND_EVERY:
        for motor, value in _smooth.items():
            if abs(value - _last_sent.get(motor, float("inf"))) >= MIN_STEP:
                _send(motor, round(value, 1), smooth=False)
        _last_send_t = now
    return ", ".join(sources)


def on_hand_data(hand):
    """Викликається для кожної руки окремо. Зараз усе керування — в on_frame()."""
    pass


def on_frame(hands_data, pose_data=None):
    """Викликається ОДИН раз на кадр з усіма руками і позою. Уся логіка Poppy тут."""
    global _last_seen
    now = time.time()
    body_visible = bool(pose_data) and any(a["upper"] for a in pose_data.values())

    # 1. Нічого немає -> default
    if not hands_data and not body_visible:
        if now - _last_seen >= NO_HANDS_TIME and _mode != "default":
            set_pose(DEFAULT_POSE)
            _set_mode("default", "нікого немає -> положення за замовчуванням")
        return
    _last_seen = now

    # Повторення рук; голова завжди прямо
    set_pose({"head_y": DEFAULT_POSE["head_y"], "head_z": DEFAULT_POSE["head_z"]})
    _set_mode("follow", "повторює ваші руки")
    src = follow_arms(hands_data, pose_data, now)
    _set_mode("follow", f"повторює ваші руки ({src})")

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
    _smooth.clear()
    _hist.clear()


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
        set_pose(DEFAULT_POSE)
        voice_state["mode"] = "paused"
    elif cmd == "arms_up":
        set_pose({"l_shoulder_y": ARM_UP, "r_shoulder_y": ARM_UP,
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
    side_sign = L_SIDE_SIGN if side == "l" else R_SIDE_SIGN
    if t > WAVE_TIME:
        set_pose({f"{side}_shoulder_y": 0, f"{side}_shoulder_x": 0, f"{side}_elbow_y": 0})
        if voice_state["before_wave"] == "follow":
            resume_follow()
        voice_state["mode"] = voice_state["before_wave"]
        return
    swing = 25 + 20 * math.sin(2 * math.pi * WAVE_FREQ * t)     # 5..45° вбік
    _send(f"{side}_shoulder_y", round(ARM_UP * 0.85, 1), smooth=False)
    _send(f"{side}_shoulder_x", round(side_sign * swing, 1), smooth=False)
    _send(f"{side}_elbow_y", round(ELBOW_SIGN * 20, 1), smooth=False)


# ----------------------------------------------------------------------------
# Вивід
# ----------------------------------------------------------------------------
def print_terminal(hands_data, fps, clear, pose_data=None, note=None):
    lines = []
    lines.append(f"=== Відстеження ===   FPS: {fps:5.1f}")
    lines.append(f"Poppy: {_status}")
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
        if _point_ok(pose, a) and _point_ok(pose, b):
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
        vals = [_last_sent.get(f"{side}_{j}") for j in ARM_MOTORS]
        txt = "  ".join(f"{lbl} {v:+5.0f}" if v is not None else f"{lbl}   --"
                        for lbl, v in zip(("sh_y", "sh_x", "elb"), vals))
        rows.append(f"{name}: {txt}")
    for k, t in enumerate(rows):
        y = h_img - 15 - (len(rows) - 1 - k) * 26
        cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)


# ----------------------------------------------------------------------------
# Утримання кисті: короткі втрати детектора не вимикають рух руки
# ----------------------------------------------------------------------------
HAND_HOLD_TIME = 0.3   # скільки секунд тримати останню кисть, якщо детектор її втратив
_last_hands = {}       # label -> (час останнього бачення, дані руки)


def hold_hands(hands_data, now):
    """Повертає кисті для Poppy: видимі зараз + недавно втрачені (до HAND_HOLD_TIME)."""
    seen = {h["label"]: h for h in hands_data}
    for label, h in seen.items():
        _last_hands[label] = (now, h)
    out = list(hands_data)
    for label, (t, h) in list(_last_hands.items()):
        if label in seen:
            continue
        if now - t <= HAND_HOLD_TIME:
            out.append(h)
        else:
            del _last_hands[label]
    return out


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

    global poppy, SOUND
    SOUND = not args.no_sound
    if not args.no_robot:
        from poppy_humanoid import PoppyHumanoid
        poppy = PoppyHumanoid(simulator='vrep', scene='keep-existing')

    api = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[args.backend]
    cap = cv2.VideoCapture(args.camera, api)
    if not cap.isOpened():
        sys.exit(f"Не вдалося відкрити камеру {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    detector = HandDetector(max_hands=args.hands)
    pose_detector = None if args.no_pose else PoseDetector()
    motion = MotionTracker()
    calibrator = Calibrator()
    voice = None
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
            import voice_commands      # лише тут: без --voice Vosk і мікрофон не потрібні
            voice_commands.set_language(args.voice_lang)
            voice = voice_commands.VoiceCommands(device=args.voice_device)
            voice.start()
            print("Голосові команди: " +
                  ", ".join(p[0] for p in voice_commands.COMMANDS.values()))
        print(f"MediaPipe режим: {detector.mode}. Старт...")

        fps, last_t, last_print = 0.0, time.time(), 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Кадр не отримано з камери.")
                break
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)   # як у дзеркалі — зручніше керувати

            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            h_img, w_img = frame.shape[:2]
            pose = pose_detector.process(frame) if pose_detector else None
            pose_data = analyze_pose(pose) if pose is not None else None
            hands_raw = detector.process(frame) if need_hands(pose_data) else []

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
                on_hand_data(data)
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
                on_frame(hold_hands(hands_data, now), pose_data)     # уся логіка Poppy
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
        cap.release()
        detector.close()
        if voice:
            voice.stop()
        if pose_detector:
            pose_detector.close()
        cv2.destroyAllWindows()
        print("\nЗавершено.")


if __name__ == "__main__":
    main()
