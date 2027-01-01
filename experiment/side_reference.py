#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Еталонні кути з бічного відео: телефон знімає учасника збоку одночасно з session.py.
Запуск: python experiment/side_reference.py p1 light1_2m --video side.mp4

Синхронізація за сигналом ноутбука (1000 Гц), який чути на звуку телефонного відео.
Якщо сигнал не знайдено, вкажіть вручну, на якій секунді відео він лунає: --beep-at 4.25.

Збоку видно рух руки вперед (flex) і згин ліктя, а відведення вбік - ні. Тому еталон
рахується лише для rest, front*, elbow*; для side* лишається номінальний (measurable=0).

Вихід у data/<participant>/<condition>/:
  reference.csv       - медіанні кути за кожне утримання
  reference_meta.json - відео, момент сигналу, рука, перевірка ракурсу
  side_check.jpg      - середній кадр кожного утримання з кістками й кутами, щоб перевірити очима
replay.py підхоплює reference.csv сам."""
import argparse, csv, json, os, re, subprocess, sys
import cv2
import numpy as np
from scipy import signal
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # папка software
from movement_tracker import detectors

BEEP_HZ = 1000          # частота сигналу session.beep_now
AUDIO_SR = 16000
BEEP_MIN_S = 0.1        # тон має тривати хоча б стільки (сигнал - 0,3 с)
TRIM_S = 0.5            # відкидаємо з країв утримання: людина ще доводить руку
MIN_VIS = 0.5           # мінімальна видимість точок MediaPipe
SIDE_RATIO_MAX = 0.5    # ширина плечей / довжина тулуба на кадрі; більше - камера не збоку
# точки MediaPipe Pose: плече, лікоть, зап'ястя, стегно
ARMS = {"Left": (11, 13, 15, 23), "Right": (12, 14, 16, 24)}
REF_FIELDS = ["pose", "repeat", "arm", "measurable", "ref_flex", "ref_elbow",
              "flex_iqr", "elbow_iqr", "frames", "side_ratio"]


def measurable(pose):
    return bool(re.fullmatch(r"rest|front\d+|elbow\d+", pose))


def read_audio(path):
    """Моно 16 кГц float32 зі звукової доріжки відео (через ffmpeg з imageio-ffmpeg)."""
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", path, "-vn", "-ac", "1",
           "-ar", str(AUDIO_SR), "-f", "s16le", "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0 or not out.stdout:
        return None
    return np.frombuffer(out.stdout, np.int16).astype(np.float32) / 32768


def find_beep(audio, sr=AUDIO_SR, search_s=180.0):
    """Секунда від початку відео, коли почався тон BEEP_HZ, або None.
    Тон має бути набагато гучнішим за свій фон і гучнішим за всі інші частоти разом."""
    x = audio[:int(search_s * sr)]
    if len(x) < sr:
        return None
    nper, hop = 512, 128
    f, t, z = signal.stft(x, sr, nperseg=nper, noverlap=nper - hop, boundary=None)
    power = np.abs(z) ** 2
    band = power[np.abs(f - BEEP_HZ) <= 60].sum(0)
    other = power.sum(0) - band
    hits = (band > 30 * (np.median(band) + 1e-12)) & (band > other)
    need = max(1, int(BEEP_MIN_S * sr / hop))
    run = np.convolve(hits.astype(int), np.ones(need, int), "valid")
    first = np.flatnonzero(run == need)
    if not len(first):
        return None
    return float(t[first[0]] - nper / 2 / sr)   # t - центр вікна, нам потрібен його початок


def hold_windows(rows):
    """{(поза, повтор): (t_mono початку, кінця)} для чинних утримань (valid=1, phase=hold)."""
    win = {}
    for r in rows:
        if r["phase"] == "hold" and r["valid"] == "1" and r["pose"]:
            key = (r["pose"], int(r["repeat"]))
            t = float(r["t_mono"])
            lo, hi = win.get(key, (t, t))
            win[key] = (min(lo, t), max(hi, t))
    return win


def angle(a, b):
    """Кут між 2D-векторами, градуси (0..180)."""
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def arm_angles(img_xy, vis, arm):
    """(flex, elbow) у площині кадру або None, якщо точки погано видно.
    flex - кут між лінією тулуба вниз і плечовою кісткою (0 = рука вниз, 90 = вперед);
    elbow - згин ліктя (0 = рука пряма), як у hand_tracker.analyze_pose."""
    sh, el, wr, hip = ARMS[arm]
    if min(vis[[sh, el, wr, hip]]) < MIN_VIS:
        return None
    upper = img_xy[el] - img_xy[sh]
    return angle(img_xy[hip] - img_xy[sh], upper), angle(upper, img_xy[wr] - img_xy[el])


def side_ratio(img_xy):
    """Ширина плечей / довжина тулуба на кадрі: збоку плечі майже збігаються (~0),
    спереду ширина плечей порівнянна з тулубом (~0.7 і більше)."""
    shoulders = abs(img_xy[11, 0] - img_xy[12, 0])
    torso = np.linalg.norm((img_xy[23] + img_xy[24]) / 2 - (img_xy[11] + img_xy[12]) / 2)
    return float(shoulders / (torso + 1e-9))


def summarize(samples, arm):
    """Медіана й IQR кутів однієї руки за утримання."""
    vals = [s["angles"][arm] for s in samples if s["angles"].get(arm)]
    if not vals:
        return None
    flex, elbow = np.array(vals).T
    iqr = lambda v: float(np.subtract(*np.percentile(v, [75, 25])))
    return {"ref_flex": float(np.median(flex)), "ref_elbow": float(np.median(elbow)),
            "flex_iqr": iqr(flex), "elbow_iqr": iqr(elbow), "frames": len(vals)}


def draw(frame, det, arm, text):
    view = frame.copy()
    h, w = view.shape[:2]
    if det is not None:
        xy = det["img"][:, :2] * [w, h]
        sh, el, wr, hip = ARMS[arm]
        for a, b in ((hip, sh), (sh, el), (el, wr)):
            cv2.line(view, tuple(map(int, xy[a])), tuple(map(int, xy[b])), (0, 255, 0), 4)
    view = cv2.resize(view, (480, int(480 * h / w)))
    cv2.rectangle(view, (0, 0), (480, 30), (0, 0, 0), -1)
    cv2.putText(view, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return view


def main():
    ap = argparse.ArgumentParser(description="Еталонні кути з бічного відео")
    ap.add_argument("participant"); ap.add_argument("condition")
    ap.add_argument("--video", required=True, help="бічне відео з телефона")
    ap.add_argument("--beep-at", type=float, help="секунда бічного відео, коли лунає сигнал")
    ap.add_argument("--arm", choices=["auto", "Left", "Right"], default="auto",
                    help="рука, ближча до телефона (auto - краще видима)")
    a = ap.parse_args()

    folder = os.path.join("data", a.participant, a.condition)
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(folder, "session_frames.csv"), encoding="utf-8", newline="") as f:
        windows = hold_windows(csv.DictReader(f))
    if meta.get("sync_t_mono") is None or not windows:
        sys.exit("У сесії немає моменту сигналу або жодного завершеного утримання")

    beep = a.beep_at
    if beep is None:
        audio = read_audio(a.video)
        if audio is None:
            sys.exit("У відео немає звуку. Вкажіть момент сигналу вручну: --beep-at СЕКУНДИ")
        beep = find_beep(audio)
        if beep is None:
            sys.exit("Сигнал 1000 Гц не знайдено. Знайдіть його у відео і вкажіть: --beep-at СЕКУНДИ")
        print(f"Сигнал у бічному відео на {beep:.3f} с")
    # секунда бічного відео = beep + (t_mono сесії - sync_t_mono)
    to_side = lambda t_mono: beep + t_mono - meta["sync_t_mono"]
    side_win = sorted((to_side(lo) + TRIM_S, to_side(hi) - TRIM_S, key)
                      for key, (lo, hi) in windows.items() if hi - lo > 2 * TRIM_S)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"Не вдалося відкрити {a.video}")
    det = detectors.PoseDetector()
    samples = {key: [] for *_, key in side_win}
    mid = {}                              # кадр із середини утримання для side_check.jpg
    i = 0
    while i < len(side_win):
        if not cap.grab():
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        while i < len(side_win) and t > side_win[i][1]:
            i += 1
        if i == len(side_win) or t < side_win[i][0]:
            continue
        lo, hi, key = side_win[i]
        ok, frame = cap.retrieve()
        if not ok:
            break
        p = det.process(frame)
        if p is None:
            continue
        h, w = frame.shape[:2]
        xy = p["img"][:, :2] * [w, h]
        samples[key].append({"angles": {arm: arm_angles(xy, p["vis"], arm) for arm in ARMS},
                             "vis": {arm: float(p["vis"][list(ARMS[arm])].mean()) for arm in ARMS},
                             "ratio": side_ratio(xy)})
        if key not in mid and t >= (lo + hi) / 2:
            mid[key] = (frame, p)
    det.close(); cap.release()

    found = [s for v in samples.values() for s in v]
    if not found:
        sys.exit("На бічному відео в утриманнях не знайдено людини. Перевірте відео і --beep-at")
    arm = a.arm
    if arm == "auto":
        arm = max(ARMS, key=lambda m: np.mean([s["vis"][m] for s in found]))
    ratio = float(np.median([s["ratio"] for s in found]))
    print(f"Рука ближче до телефона: {arm}; ширина плечей / тулуб = {ratio:.2f}")
    if ratio > SIDE_RATIO_MAX:
        print(f"УВАГА: камера, схоже, не збоку (> {SIDE_RATIO_MAX}): еталон буде хибний.")

    table, tiles = [], []
    for key in sorted(samples, key=lambda k: windows[k][0]):
        pose, rep = key
        s = summarize(samples[key], arm)
        row = {"pose": pose, "repeat": rep, "arm": arm, "measurable": int(measurable(pose)),
               "side_ratio": round(float(np.median([x["ratio"] for x in samples[key]])), 3)
               if samples[key] else ""}
        if s is None:
            print(f"УВАГА: {pose}_r{rep}: руку {arm} не видно, еталону немає")
            row.update({k: "" for k in REF_FIELDS if k not in row})
            row["frames"] = 0
        else:
            row.update({k: round(v, 2) if isinstance(v, float) else v for k, v in s.items()})
            print(f"{pose}_r{rep}: flex {s['ref_flex']:.0f}°, лікоть {s['ref_elbow']:.0f}° "
                  f"({s['frames']} кадрів){'' if row['measurable'] else ' - збоку не вимірюється'}")
        table.append(row)
        if key in mid:
            frame, p = mid[key]
            text = (f"{pose}_r{rep} flex {row['ref_flex']:.0f} elbow {row['ref_elbow']:.0f}"
                    if s else f"{pose}_r{rep}: no arm")
            tiles.append(draw(frame, p, arm, text))

    with open(os.path.join(folder, "reference.csv"), "w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, REF_FIELDS)
        out.writeheader(); out.writerows(table)
    with open(os.path.join(folder, "reference_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"video": os.path.abspath(a.video), "beep_at_s": beep,
                   "beep_source": "manual" if a.beep_at is not None else "audio",
                   "arm": arm, "side_ratio_median": round(ratio, 3), "trim_s": TRIM_S,
                   "min_vis": MIN_VIS}, f, ensure_ascii=False, indent=2)
    if tiles:
        cols = 4
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        cv2.imwrite(os.path.join(folder, "side_check.jpg"), grid)
    print(f"Готово: {os.path.join(folder, 'reference.csv')}; перевірте очима side_check.jpg")


if __name__ == "__main__":
    main()
