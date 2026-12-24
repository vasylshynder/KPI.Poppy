#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ріже запис record_session2.py на кліпи <pose>_r<repeat>.avi + _time.csv для replay.py.
Запуск: python split_session.py p1 light1_2m [--overwrite]
Кліп = transition + hold однієї спроби, лише valid=1. raw/session.avi лишається."""
import argparse, csv, glob, json, os, sys
import cv2


def attempts(rows):
    """{назва кліпу: рядки його кадрів}. Після r чинна (valid=1) лише одна спроба на (поза, повтор)."""
    clips = {}
    for row in rows:
        if row["pose"] and row["valid"] == "1":
            clips.setdefault(f"{row['pose']}_r{row['repeat']}", []).append(row)
    return clips


def check_holds(clips, hold_s):
    """Прибирає спроби без утримання і попереджає про обірвані (можливі лише після збою запису)."""
    for name in list(clips):
        held = [float(r["t_mono"]) for r in clips[name] if r["phase"] == "hold"]
        if not held:
            print(f"УВАГА: {name} без фази hold, пропускаю")
            del clips[name]
        elif held[-1] - held[0] < hold_s - 0.5:
            print(f"УВАГА: {name}: утримання лише {held[-1] - held[0]:.1f} с із {hold_s:g}")


def write_times(path, rows):
    t0 = float(rows[0]["t_mono"])
    with open(path, "w", newline="") as f:
        out = csv.writer(f); out.writerow(["frame", "t", "phase", "t_mono"])
        for i, r in enumerate(rows):
            out.writerow([i, f"{float(r['t_mono']) - t0:.6f}", r["phase"], r["t_mono"]])


def main():
    ap = argparse.ArgumentParser(description="Нарізка суцільного запису на кліпи для replay.py")
    ap.add_argument("participant"); ap.add_argument("condition")
    ap.add_argument("--overwrite", action="store_true", help="перезаписати наявні кліпи")
    a = ap.parse_args()
    folder = os.path.join("data", a.participant, a.condition)
    raw = os.path.join(folder, "raw")
    with open(os.path.join(folder, "session_frames.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        hold_s = json.load(f)["hold_s"]
    clips = attempts(rows)
    check_holds(clips, hold_s)
    for name in list(clips):
        base = os.path.join(folder, name)
        if not a.overwrite and (os.path.exists(base + ".avi") or os.path.exists(base + "_time.csv")):
            print(f"{name}: уже є, пропускаю (--overwrite, щоб перезаписати)")
            del clips[name]
    if not clips:
        print("Нових кліпів немає.")
        return

    cap = cv2.VideoCapture(os.path.join(raw, "session.avi"))
    if not cap.isOpened():
        sys.exit(f"Не вдалося відкрити {os.path.join(raw, 'session.avi')}")
    pos, done = 0, 0                      # pos - frame_id наступного кадру у відео
    for name, part in clips.items():      # у порядку запису, тож відео читаємо один раз
        base, tmp = os.path.join(folder, name), os.path.join(raw, "_clip.avi")
        times = [float(r["t_mono"]) for r in part]
        # як у record_session.py: у кліпі справжній середній FPS, точний час - у _time.csv
        fps = (len(times) - 1) / (times[-1] - times[0])
        writer, ok = None, True
        for r in part:
            frame_id = int(r["frame_id"])
            while ok and pos <= frame_id:
                ok, frame = cap.read()
                pos += 1
            if not ok:
                break
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
                if not writer.isOpened():
                    sys.exit(f"Не вдалося створити {tmp}")
            writer.write(frame)
        if writer is not None:
            writer.release()
        if not ok:
            if os.path.exists(tmp):
                os.remove(tmp)
            print(f"УВАГА: session.avi коротший за session_frames.csv; {name} і далі не нарізано")
            break
        # replay.py кешує результат MediaPipe у <кліп>_<модель>_raw.npy: для нового кліпу старий кеш хибний
        for old in glob.glob(glob.escape(base) + "_*raw.npy"):
            os.remove(old)
            print(f"{name}: видалено застарілий кеш {os.path.basename(old)}")
        write_times(base + "_time.csv", part)
        os.replace(tmp, base + ".avi")    # готовий кліп з'являється одразу цілим
        done += 1
        print(f"{base}: {len(part)} кадрів, {fps:.1f} FPS")
    cap.release()
    print(f"Готово: {done} з {len(clips)} кліпів")
    if done < len(clips):
        sys.exit(1)


if __name__ == "__main__":
    main()
