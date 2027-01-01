# -*- coding: utf-8 -*-
"""Калібрування під тіло людини: нулі й масштаб відведення, збереження у poppy_calib.json."""
import json
import math
import os
import threading
import time

import numpy as np

from .paths import ROOT


# ----------------------------------------------------------------------------
# Калібрування: ваші нулі та масштаб відведення
# ----------------------------------------------------------------------------
CALIB = {}             # {"Left": {...}, "Right": {...}} — заповнюється калібруванням
CALIB_FILE = os.path.join(ROOT, "poppy_calib.json")
CAL_ELBOW_MAX = 45     # калібрування: більший згин у позі "руки вниз" = людина не в позі. Пряму руку модель
                       # full бачить зігнутою на 24-35°, а зігнуту під прямим кутом - на 65° і більше


def load_calib():
    if not os.path.exists(CALIB_FILE):
        return False
    with open(CALIB_FILE, encoding="utf-8") as f:
        CALIB.update(json.load(f))
    return bool(CALIB)


def save_calib():
    with open(CALIB_FILE, "w", encoding="utf-8") as f:
        json.dump(CALIB, f, ensure_ascii=False, indent=2)


def _minus_rest(angle, rest):
    """Віднімає нуль опущеної руки; поправка плавно спадає до 0 на 90°, бо там модель кут уже не завищує."""
    return angle if angle >= 90.0 else max(0.0, (angle - rest) * 90.0 / (90.0 - rest))


def apply_calibration(label, flex, abduct, elbow):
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


def forearm_length(samples):
    """Медіана довжини передпліччя за утримання пози; None - стегон не було видно."""
    v = [math.hypot(f[0], f[1]) for f in samples if f is not None]
    return float(np.median(v)) if v else None


def forearm_bend(label, forearm):
    """Згин ліктя опущеної руки за тим, наскільки коротшим стало передпліччя в кадрі.
    Кисть вище ліктя (уздовж плеча - від'ємне) дає більше 90°.
    None - немає даних (не видно стегон або калібрування збережене старою версією)."""
    c = CALIB[label]
    if forearm is None or not c.get("fore_rest") or not c.get("fore_t"):
        return None
    length = math.hypot(forearm[0], forearm[1])
    vert = (forearm[1] / length) ** 2 if length > 1e-6 else 1.0     # 1 = униз, 0 = убік (Т-поза)
    full = c["fore_rest"] * vert + c["fore_t"] * (1 - vert)
    return math.degrees(math.acos(max(-1.0, min(1.0, forearm[2] / max(full, length)))))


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
        self._fore = {"Left": [], "Right": []}
        self._fore_rest = {}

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
        self._fore = {"Left": [], "Right": []}
        if beeps:
            _beep(beeps)

    def update(self, raw, now):
        """raw — analyze_pose(pose, apply_cal=False) або None, якщо тіла немає."""
        passed = now - self._t0
        if self.stage == "prep" and passed >= self.PREP_TIME:
            self._enter("rest", now, 1)
        elif self.stage == "rest" and passed >= self.STAGE_TIME:
            self._rest = self._medians()
            self._fore_rest = {s: forearm_length(v) for s, v in self._fore.items()}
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
                    self._fore[label].append(a.get("forearm"))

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
                               "elbow_rest": float(re_), "abduct_t": float(ta),
                               "fore_rest": self._fore_rest.get(label),
                               "fore_t": forearm_length(self._fore[label])}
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
