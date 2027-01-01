#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Еталон із бічного відео, коли side_reference.py сам не впорається: сигналу не чути, відео з уривків або з паузою.
Запуск: python experiment/side_sync.py U1 3m_norm --video raw/a.mov raw/b.mov [--arm Left]
Відео - шляхи відносно data/<participant>/<condition>/ або повні.

Зсув кожного відео шукаємо, зіставляючи висоту зап'ястя на ньому й на raw/session.avi: рух той самий.
Збіг має бути однозначним (кореляція >= 0.9), інакше програма зупиняється. У темряві зап'ястя видно погано,
тоді вкажіть секунду сигналу самі: raw/a.mov=4.5 (від'ємна, якщо телефон увімкнули після сигналу).
Якщо телефон ставили на паузу, розділіть відео в місці розриву: raw/a.mov@0-293.8 raw/a.mov@293.8-

Кути рахує side_reference.py. Вихід: reference.csv, reference_meta.json, side_check_<n>.jpg."""
import argparse, csv, json, os, re, shutil, subprocess, sys, tempfile
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # папка software
from movement_tracker import detectors
import side_reference as sr

HERE = os.path.dirname(os.path.abspath(__file__))
EVERY = 4               # беремо кожен 4-й кадр: для синхронізації досить
STEP = 0.05             # крок пошуку зсуву, с
MIN_CORR = 0.9          # найменша кореляція
MIN_LEAD = 3.0          # у скільки разів розбіжність (1 - кореляція) іншого можливого зсуву має бути більша
MIN_OVERLAP = 20.0      # с, найменший спільний відрізок
MIN_HOLD = 2.0          # с утримання, що мають потрапити у відео, щоб узяти з нього позу
WINDOW = 30.0           # с: такими шматками перевіряємо, чи зсув правильний протягом усього відео
MIN_LOCAL = 0.6         # найменша кореляція в шматку; менша - телефон, схоже, ставили на паузу
MAX_PAUSE = 60.0        # с, найдовша пауза між частинами одного файлу


def parse_video(text):
    """'a.mov@0-293.8=4.5' -> (шлях, від, до, секунда сигналу); усе, крім шляху, необов'язкове."""
    m = re.fullmatch(r"(.+?)(?:@([\d.]*)-([\d.]*))?(?:=(-?[\d.]+))?", text)
    return (m[1], float(m[2] or 0), float(m[3]) if m[3] else float("inf"),
            float(m[4]) if m[4] is not None else None)


def wrist_trace(path, arm, start=0.0, end=float("inf")):
    """[(час відео, номер кадру, висота зап'ястя над стегном у довжинах тулуба)]."""
    sh, _, wr, hip = sr.ARMS[arm]
    cap, det, out = cv2.VideoCapture(path), detectors.PoseDetector(), []
    i = 0
    while cap.grab():
        t, n = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, i
        i += 1
        if t > end:
            break
        if t < start or n % EVERY:
            continue
        ok, frame = cap.retrieve()
        p = det.process(frame) if ok else None
        if p is not None:
            h, w = frame.shape[:2]
            xy = p["img"][:, :2] * [w, h]
            out.append((t, n, (xy[hip, 1] - xy[wr, 1]) / (np.linalg.norm(xy[hip] - xy[sh]) + 1e-9)))
    det.close(); cap.release()
    return np.array(out).reshape(-1, 3)


def find_offset(front_t, front_y, side_t, side_y, low=-float("inf"), high=float("inf")):
    """(зсув, кореляція, відрив): час сесії = час бічного відео + зсув. None, якщо спільного замало.
    low, high - межі пошуку зсуву."""
    if len(side_t) < 2 or len(front_t) < 2:
        return None
    x = np.arange(side_t[0], side_t[-1], STEP)
    y = np.interp(x, side_t, side_y)
    need = max(MIN_OVERLAP, 0.6 * min(x[-1] - x[0], front_t[-1] - front_t[0])) / STEP
    found = []
    for lag in np.arange(max(low, front_t[0] - x[-1]), min(high, front_t[-1] - x[0]), STEP):
        k = (x + lag >= front_t[0]) & (x + lag <= front_t[-1])
        if k.sum() >= need:
            a, b = np.interp(x[k] + lag, front_t, front_y), y[k]
            if a.std() > 1e-6 and b.std() > 1e-6:
                found.append((float(np.corrcoef(a, b)[0, 1]), float(lag)))
    if not found:
        return None
    corr, lag = max(found)
    other = max((c for c, l in found if abs(l - lag) > 3), default=-1.0)
    return lag, corr, (1 - other) / (1 - corr + 1e-9)


def local_match(front_t, front_y, side_t, side_y, offset):
    """[(середина шматка у відео, кореляція)] для знайденого зсуву; шматки без рухів пропускаємо."""
    out = []
    for a in np.arange(side_t[0], max(side_t[0] + STEP, side_t[-1] - WINDOW + STEP), WINDOW / 3):
        x = np.arange(a, min(a + WINDOW, side_t[-1]), STEP)
        x = x[(x + offset >= front_t[0]) & (x + offset <= front_t[-1])]
        if len(x) * STEP < WINDOW / 2:
            continue
        p, q = np.interp(x + offset, front_t, front_y), np.interp(x, side_t, side_y)
        if max(p.std(), q.std()) > 0.15:
            corr = float(np.corrcoef(p, q)[0, 1]) if min(p.std(), q.std()) > 1e-6 else 0.0
            out.append((float(x.mean()), corr))
    return out


def reliable(got):
    return got is not None and got[1] >= MIN_CORR and got[2] >= MIN_LEAD


def main():
    ap = argparse.ArgumentParser(description="Синхронізація бічного відео за рухом зап'ястя")
    ap.add_argument("participant"); ap.add_argument("condition")
    ap.add_argument("--video", nargs="+", required=True, help="файл[@від-до][=секунда сигналу]")
    ap.add_argument("--arm", choices=["Left", "Right"], default="Left", help="рука, ближча до телефона")
    ap.add_argument("--overwrite", action="store_true", help="замінити наявний reference.csv")
    a = ap.parse_args()

    folder = os.path.abspath(os.path.join("data", a.participant, a.condition))
    target = os.path.join(folder, "reference.csv")
    if os.path.exists(target) and not a.overwrite:
        sys.exit(f"{target} уже є. Щоб замінити, додайте --overwrite")
    with open(os.path.join(folder, "session_frames.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        sync = json.load(f)["sync_t_mono"]
    videos = [parse_video(v) for v in a.video]
    videos = [(p if os.path.isabs(p) else os.path.join(folder, p), *rest) for p, *rest in videos]
    for path, *_ in videos:
        if not os.path.exists(path):
            sys.exit(f"Немає файлу {path}")

    pieces, front, last = [], None, {}     # last: зсув попередньої частини того самого файлу
    for path, start, end, beep in videos:
        name, corr = os.path.basename(path), None
        if beep is None:
            if front is None:
                print("Шукаю зап'ястя на session.avi ...")
                tr = wrist_trace(os.path.join(folder, "raw", "session.avi"), a.arm)
                times = np.array([float(r["t_mono"]) - sync for r in rows])
                front = times[np.minimum(tr[:, 1].astype(int), len(times) - 1)], tr[:, 2]
            side = wrist_trace(path, a.arm, start, end)
            low = last.get(path, -float("inf"))        # пауза може лише збільшити зсув
            got = find_offset(*front, side[:, 0], side[:, 2], low, low + MAX_PAUSE if path in last else float("inf"))
            if not reliable(got):
                sys.exit(f"{name}: зсув не визначено надійно ({got}). Вкажіть секунду сигналу: {name}=СЕКУНДИ, "
                         "або розділіть відео в місці паузи: @від-до")
            beep, corr = -got[0], got[1]
            bad = [f"{t:.0f}" for t, c in local_match(*front, side[:, 0], side[:, 2], got[0]) if c < MIN_LOCAL]
            if bad:
                sys.exit(f"{name}: рухи не збігаються близько {', '.join(bad)} с відео - схоже, телефон ставили на паузу. "
                         f"Знайдіть розрив і розділіть відео: {name}@0-РОЗРИВ {name}@РОЗРИВ-")
        last[path] = -beep
        cap = cv2.VideoCapture(path)
        end = min(end, cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        print(f"{name}: сигнал на {beep:.2f} с" + (f", кореляція {corr:.3f}" if corr else " (задано вручну)"))
        pieces.append((path, start, end, beep, corr))

    windows, best = sr.hold_windows(rows), {}
    for key, (lo, hi) in windows.items():          # позу беремо з відео, де утримання видно найдовше
        seen = [min(end, hi - sync + beep - sr.TRIM_S) - max(start, lo - sync + beep + sr.TRIM_S)
                for _, start, end, beep, _ in pieces]
        if max(seen) >= MIN_HOLD:
            best[key] = int(np.argmax(seen))

    out, meta = [], []
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for i, (path, start, end, beep, corr) in enumerate(pieces):
            keys = [k for k in windows if best.get(k) == i]
            meta.append({"video": os.path.basename(path), "beep_at_s": round(beep, 3),
                         "beep_source": "wrist" if corr else "manual", "corr": corr and round(corr, 3),
                         "poses": [f"{p}_r{r}" for p, r in keys]})
            if not keys:
                continue
            part = os.path.join(tmp, "data", "sync", str(i))
            os.makedirs(part)
            shutil.copy(os.path.join(folder, "meta.json"), part)
            with open(os.path.join(part, "session_frames.csv"), "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, rows[0].keys())
                w.writeheader()
                w.writerows(r for r in rows if r["pose"] and (r["pose"], int(r["repeat"])) in keys)
            log = open(os.path.join(part, "log.txt"), "w", encoding="utf-8")
            jobs.append((i, part, log, subprocess.Popen(
                [sys.executable, os.path.join(HERE, "side_reference.py"), "sync", str(i), "--video", path,
                 f"--beep-at={beep}", "--arm", a.arm], cwd=tmp, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONPATH": HERE, "PYTHONIOENCODING": "utf-8"})))
        codes = [job[3].wait() for job in jobs]
        for (i, part, log, _), code in zip(jobs, codes):
            log.close()
            if code:
                with open(os.path.join(part, "log.txt"), encoding="utf-8") as f:
                    sys.exit(f"{meta[i]['video']}: side_reference.py не спрацював\n{f.read()[-1500:]}")
        if not jobs:
            sys.exit("Жодне утримання не потрапило у відео")
        for i, part, *_ in jobs:
            with open(os.path.join(part, "reference.csv"), encoding="utf-8-sig", newline="") as f:
                out += list(csv.DictReader(f))
        with open(target, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, sr.REF_FIELDS)
            w.writeheader(); w.writerows(out)
        for i, part, *_ in jobs:
            shutil.copy(os.path.join(part, "side_check.jpg"), os.path.join(folder, f"side_check_{i + 1}.jpg"))
    with open(os.path.join(folder, "reference_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"arm": a.arm, "pieces": meta}, f, ensure_ascii=False, indent=2)
    lost = [f"{p}_r{r}" for p, r in windows if (p, r) not in best]
    if lost:
        print("УВАГА: немає на відео:", ", ".join(lost))
    print(f"Готово: {target}, поз: {len(out)}. Перевірте очима side_check_*.jpg")


if __name__ == "__main__":
    main()
