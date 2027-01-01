#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Проганяє записи через логіку hand_tracker.py (файл не змінюється).
  python experiment/replay.py                 # усі варіанти абляції -> results.csv, без V-REP
  python experiment/replay.py --robot         # лише повна система, з V-REP -> results_robot.csv
Запускайте з папки software: data/ і results.csv шукаються в поточній папці."""
import argparse, csv, glob, json, os, re, sys, time as real_time
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # папка software
from movement_tracker import angles, detectors, hands, robot
from movement_tracker.calibration import CAL_ELBOW_MAX, CALIB, forearm_length

class Clock:                      # hand_tracker бачить час запису, а не поточний
    now = 0.0
    def time(self):
        return self.now
clock = Clock()
detectors.time = robot.time = clock

VARIANTS = {
    "full": {},
    "depth0.3": {"DEPTH_TRUST": 0.3}, "depth0.5": {"DEPTH_TRUST": 0.5}, "depth0.7": {"DEPTH_TRUST": 0.7},
    "no_calib": {},                # без калібрування; мертва зона 20/20/25° (як у програмі)
    "no_calib_dz8": {              # без калібрування, але мертва зона та сама, що в full
        "FLEX_DEADZONE": angles.CAL_DEADZONE, "ABDUCT_DEADZONE": angles.CAL_DEADZONE,
        "ELBOW_DEADZONE": angles.CAL_DEADZONE},
    "no_median": {"ANGLE_SMOOTH_N": 1},
    "no_deadzone": {"FLEX_DEADZONE": 0, "ABDUCT_DEADZONE": 0,
                    "ELBOW_DEADZONE": 0, "CAL_DEADZONE": 0},
    "k0.5": {"SMOOTH": 0.5}, "k0.7": {"SMOOTH": 0.7}, "k1.0": {"SMOOTH": 1.0},
}
OWNER = {k: robot if k in ("SMOOTH", "ANGLE_SMOOTH_N") else angles      # модуль, де живе параметр
         for v in VARIANTS.values() for k in v}
DEFAULTS = {k: getattr(m, k) for k, m in OWNER.items()}
JOINTS = ("shoulder_y", "shoulder_x", "elbow_y")

def cache_path(name):
    """Кеш точок окремий для кожної моделі: p/rest_r1 -> p/rest_r1_full_raw.npy."""
    model = os.path.basename(detectors.POSE_MODEL_FILE).removesuffix(".task").removeprefix("pose_landmarker_")
    return f"{name}_{model}_raw.npy"

def detect(name, live_fps):
    """MediaPipe по відео; результат кешується, щоб не рахувати вдруге."""
    cache = cache_path(name)
    if os.path.exists(cache):
        frames = np.load(cache, allow_pickle=True).tolist()
        if any(fr["pose"] is not None and "aspect" not in fr["pose"] for fr in frames):    # старий кеш
            cap = cv2.VideoCapture(name + ".avi")
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            cap.release()
            for fr in frames:
                if fr["pose"] is not None and w and h:
                    fr["pose"]["aspect"] = w / h
        return frames
    with open(name + "_time.csv") as f:
        times = [float(r["t"]) for r in csv.DictReader(f)]
    pose_det, hand_det = None, None
    cap = cv2.VideoCapture(name + ".avi")
    frames, due = [], 0.0
    for i, t in enumerate(times):
        ok, frame = cap.read()
        if not ok:
            break
        if t < due:                 # жива програма встигає лише ~21 кадр/с
            continue
        due = max(due + 1.0 / live_fps, t)
        if pose_det is None:
            clock.now = 0.0
            pose_det, hand_det = detectors.PoseDetector(), detectors.HandDetector()
        clock.now = t
        frame = cv2.flip(frame, 1)  # як у hand_tracker.py
        frames.append({"frame": i, "t": t, "pose": pose_det.process(frame),
                       "hands": hand_det.process(frame)})
    if pose_det:
        pose_det.close(); hand_det.close()
    np.save(cache, np.array(frames, dtype=object), allow_pickle=True)
    with open(name + "_landmarks.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "t", "point", "x", "y", "z", "wx", "wy", "wz", "visibility"])
        for fr in frames:
            p = fr["pose"]
            if p is None:
                out.writerow([fr["frame"], fr["t"]])
                continue
            for j in range(33):
                out.writerow([fr["frame"], fr["t"], j, *p["img"][j], *p["world"][j], p["vis"][j]])
    return frames

def phases(name):
    """{номер кадру: фаза} з <кліп>_time.csv; {} - якщо файлу немає."""
    if not os.path.exists(name + "_time.csv"):
        return {}
    with open(name + "_time.csv", newline="") as f:
        return {int(r["frame"]): r.get("phase", "") for r in csv.DictReader(f)}

def calibration(folder, live_fps):
    """Калібрування учасника з утримання поз calib_rest і calib_t (без переходу, як у програмі).
    Рахується з поточним angles.DEPTH_TRUST: для іншої глибини нулі інші."""
    med, fore = {}, {}
    for stage in ("calib_rest", "calib_t"):
        rows, lens = {"Left": [], "Right": []}, {"Left": [], "Right": []}
        name = os.path.join(folder, stage + "_r1")
        phase = phases(name)
        for fr in detect(name, live_fps):
            if fr["pose"] is None or (phase and phase.get(fr["frame"]) != "hold"):
                continue
            raw = angles.analyze_pose(fr["pose"], apply_cal=False)
            for side, a in raw.items():
                if a["visible"]:
                    rows[side].append((a["flex"], a["abduct"], a["elbow"]))
                    lens[side].append(a.get("forearm"))
        fore[stage] = {s: forearm_length(v) for s, v in lens.items()}
        med[stage] = {s: np.median(v, axis=0) for s, v in rows.items() if v}
    calib = {}
    for side, (rf, ra, re_) in med["calib_rest"].items():
        if side not in med["calib_t"]:
            continue
        ta = med["calib_t"][side][1]
        if re_ > CAL_ELBOW_MAX or rf > 35 or ta - ra < 40:      # ті самі перевірки, що в програмі
            print(f"  УВАГА: калібрування {side} відхилено у {folder}")
            continue
        calib[side] = {"flex_rest": float(rf), "abduct_rest": float(ra),
                       "elbow_rest": float(re_), "abduct_t": float(ta),
                       "fore_rest": fore["calib_rest"][side], "fore_t": fore["calib_t"][side]}
    if angles.DEPTH_TRUST == DEFAULTS["DEPTH_TRUST"]:
        with open(os.path.join(folder, "calib.json"), "w") as f:
            json.dump(calib, f, indent=2)
    return calib

def reset():
    robot.state.reset()
    hands._last_hands.clear()

def nominal(pose):
    """Номінальний еталон з назви пози: [flex, abduct, elbow]."""
    m = re.match(r"(front|side|elbow)(\d+)", pose)
    ref = {"front": 0, "side": 0, "elbow": 0}
    if m:
        ref[m[1]] = int(m[2])
    return [ref["front"], ref["side"], ref["elbow"]]

def load_reference(folder):
    """{(поза, повтор): (flex, elbow)} з reference.csv (side_reference.py), якщо він є.
    Беремо лише пози, які видно збоку (measurable=1)."""
    path = os.path.join(folder, "reference.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["pose"], r["repeat"]): (float(r["ref_flex"]), float(r["ref_elbow"]))
                for r in csv.DictReader(f) if r["measurable"] == "1" and r["ref_flex"] != ""}

def load_pose_ok(folder):
    """{(поза, повтор, рука): "1"/"0"} з pose_check.csv, якщо він є."""
    path = os.path.join(folder, "pose_check.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["pose"], r["repeat"], r["side"]): r["ok"] for r in csv.DictReader(f)}

def reference(pose, rep, refs):
    """[flex, abduct, elbow, джерело]: виміряний збоку, а без нього - номінальний.
    Відведення збоку не видно, тож воно завжди номінальне (для цих поз 0).
    Бічна камера бачить одну руку; для обох рук беремо її кути (пози симетричні)."""
    if (pose, rep) in refs:
        flex, elbow = refs[(pose, rep)]
        return [round(flex, 2), nominal(pose)[1], round(elbow, 2), "side"]
    return [*nominal(pose), "nominal"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--fps", type=float, default=21.0, help="FPS живої програми")
    ap.add_argument("--robot", action="store_true")
    a = ap.parse_args()
    if a.robot:
        from poppy_humanoid import PoppyHumanoid
        robot.state.poppy = PoppyHumanoid(simulator="vrep", scene="keep-existing")
    names = sorted(p[:-4] for p in glob.glob(os.path.join(a.data, "*", "*", "*.avi")))
    calibs = {}
    out_name = "results_robot.csv" if a.robot else "results.csv"
    with open(out_name, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["variant", "person", "condition", "pose", "rep", "frame", "t", "side",
                      "visible", "ref_flex", "ref_abduct", "ref_elbow",
                      "raw_flex", "raw_abduct", "raw_elbow", "flex", "abduct", "elbow",
                      *["cmd_" + j for j in JOINTS], *["present_" + j for j in JOINTS],
                      "ref_source", "pose_ok", "phase"])
        for name in names:
            folder, rec = os.path.split(name)
            pose, rep = rec.rsplit("_r", 1)
            if pose.startswith("calib"):
                continue
            person, condition = os.path.normpath(folder).split(os.sep)[-2:]
            frames, phase = detect(name, a.fps), phases(name)
            ref = reference(pose, rep, load_reference(folder))
            pose_ok = load_pose_ok(folder)
            print(name, len(frames))
            for variant, changes in VARIANTS.items():
                if a.robot and variant != "full":
                    continue
                for k, v in DEFAULTS.items():
                    setattr(OWNER[k], k, changes.get(k, v))
                key = (folder, angles.DEPTH_TRUST)       # нулі залежать від глибини
                if key not in calibs:
                    calibs[key] = calibration(folder, a.fps)
                CALIB.clear()
                if not variant.startswith("no_calib"):
                    CALIB.update(calibs[key])
                reset()
                if a.robot:
                    robot.set_pose(robot.DEFAULT_POSE)       # плавно, інакше Poppy падає
                    real_time.sleep(robot.MOVE_TIME + 0.5)
                    robot.state.reset()
                start = real_time.perf_counter()
                for fr in frames:
                    if a.robot:          # відтворюємо в реальному часі
                        real_time.sleep(max(0, fr["t"] - (real_time.perf_counter() - start)))
                    clock.now = 1000.0 + fr["t"]
                    p = fr["pose"]
                    data = angles.analyze_pose(p) if p is not None else None
                    raw = angles.analyze_pose(p, apply_cal=False) if p is not None else None
                    hands_data = [{"label": h["label"],
                                   "wrist": (float(h["points"][0, 0]), float(h["points"][0, 1]))}
                                  for h in fr["hands"]]
                    robot.on_frame(hands.hold_hands(hands_data, clock.now), data)
                    for side in ("Left", "Right"):
                        m = robot.arm_side(side)
                        r, d = (raw or {}).get(side), (data or {}).get(side)
                        out.writerow([variant, person, condition, pose, rep, fr["frame"], fr["t"],
                            side, int(bool(d and d["visible"])), *ref[:3],
                            *([r["flex"], r["abduct"], r["elbow"]] if r else ["", "", ""]),
                            *([d["flex"], d["abduct"], d["elbow"]] if d else ["", "", ""]),
                            *[robot.state.last_sent.get(f"{m}_{j}", "") for j in JOINTS],
                            *[getattr(robot.state.poppy, f"{m}_{j}").present_position if a.robot else ""
                              for j in JOINTS], ref[3],
                            pose_ok.get((pose, rep, side), ""), phase.get(fr["frame"], "")])
    print("Готово:", out_name)

if __name__ == "__main__":
    main()
