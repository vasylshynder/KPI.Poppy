# -*- coding: utf-8 -*-
"""Детектори MediaPipe: кисті (HandDetector) і тіло (PoseDetector)."""
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    sys.exit("Не встановлено mediapipe. Виконайте:  pip install mediapipe")

from .paths import MODELS_DIR, model_path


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
MODEL_FILE = model_path("hand_landmarker.task")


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
                os.makedirs(MODELS_DIR, exist_ok=True)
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
# Поза тіла: плечі, лікті, зап'ястя (MediaPipe Pose)
# ----------------------------------------------------------------------------
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_full/float16/1/pose_landmarker_full.task")
POSE_MODEL_FILE = model_path("pose_landmarker_full.task")   # full бачить глибину краще за lite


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
                os.makedirs(MODELS_DIR, exist_ok=True)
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
            "aspect": frame_bgr.shape[1] / frame_bgr.shape[0],     # ширина / висота кадру
        }

    def close(self):
        try:
            self._pose.close()
        except Exception:
            pass
