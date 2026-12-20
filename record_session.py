#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Запис еталонних поз: відео (без обробки) + час кожного кадру.
Запуск: python record_session.py p1 light1_2m --camera 1 --backend msmf
Клавіші: Пробіл - записати позу, s - пропустити, q - вийти."""
import argparse, csv, os, sys, time
import cv2

POSES = ["calib_rest", "calib_t", "rest", "front45", "front90", "front135",
         "side45", "side90", "side135", "elbow45", "elbow90"]
PREP, DURATION = 3.0, 5.0

def show(frame, text, color=(0, 255, 255)):
    view = cv2.flip(frame, 1)          # дзеркально лише на екрані, у файл пишемо як є
    cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
    cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.imshow("record", view)
    return cv2.waitKey(1) & 0xFF

def read(cap):
    ok, frame = cap.read()
    if not ok:
        sys.exit("Кадр не отримано з камери")
    return frame

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("person"); ap.add_argument("condition")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=["auto", "dshow", "msmf"], default="auto")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    api = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[a.backend]
    cap = cv2.VideoCapture(a.camera, api)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    folder = os.path.join("data", a.person, a.condition)
    os.makedirs(folder, exist_ok=True)

    for pose in POSES:
        reps = 1 if pose.startswith("calib") else a.repeats
        for r in range(1, reps + 1):
            name = os.path.join(folder, f"{pose}_r{r}")
            if os.path.exists(name + ".avi"):
                continue                  # уже записано; щоб перезняти, видаліть файл
            while True:
                key = show(read(cap), f"{pose} {r}/{reps}: SPACE")
                if key in (ord(" "), ord("s"), ord("q")):
                    break
            if key == ord("q"):
                return
            if key == ord("s"):
                continue
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < PREP:
                show(read(cap), f"{pose}: {PREP - (time.perf_counter() - t0):.0f}")
            frames, times, t0 = [], [], time.perf_counter()
            while time.perf_counter() - t0 < DURATION:
                frame = read(cap)
                times.append(time.perf_counter() - t0); frames.append(frame)
                show(frame, f"REC {pose}", (0, 0, 255))
            h, w = frames[0].shape[:2]
            fps = len(frames) / DURATION
            video = cv2.VideoWriter(name + ".avi", cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            for f in frames:
                video.write(f)
            video.release()
            with open(name + "_time.csv", "w", newline="") as f:
                out = csv.writer(f); out.writerow(["frame", "t"])
                out.writerows(enumerate(times))
            print(f"{name}: {len(frames)} кадрів, {fps:.1f} FPS")
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
