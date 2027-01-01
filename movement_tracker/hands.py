# -*- coding: utf-8 -*-
"""Кисті - запасний варіант, коли руки не видно за точками тіла: рух зап'ястя, утримання."""
import math
from collections import deque


def need_hands(pose_data):
    """Чи шукати кисті: вони лише запасний варіант для руки, якої не видно за точками тіла.
    Пошук кистей забирає близько половини часу на кадр."""
    return not pose_data or not all(a["upper"] for a in pose_data.values())


HANDS_EVERY = 2        # шукати кисті в кожному N-му кадрі (1 = у кожному); між пошуками - останні знайдені


class HandSearch:
    """Пошук кистей не в кожному кадрі: він довший за пошук тіла і вдвічі знижує FPS."""

    def __init__(self, detector):
        self._detector = detector
        self._last = []
        self._skipped = None       # скільки кадрів минуло від пошуку; None - ще не шукали

    def process(self, frame, pose_data):
        if not need_hands(pose_data):
            self._last, self._skipped = [], None     # знову знадобляться - шукаємо одразу
            return []
        if self._skipped is None or self._skipped + 1 >= HANDS_EVERY:
            self._last, self._skipped = self._detector.process(frame), 0
        else:
            self._skipped += 1
        return self._last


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
