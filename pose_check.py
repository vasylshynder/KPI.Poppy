#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Чи правильно учасник показав позу - за однією камерою спереду. Запускати після split_session.py:
  python pose_check.py p1 light1_2m

Глибина MediaPipe тут не використовується, лише положення точок на кадрі:
  side*   - кут руки в площині кадру, його видно прямо (kind=measured);
  front*  - оцінка за висотою зап'ястя: пряма рука довжиною L під кутом a опускає його на L*cos(a);
  elbow*  - те саме для передпліччя відносно ліктя (обидві - kind=estimate, перспективу не враховано).
Довжини беруться з calib_rest і calib_t цього ж учасника.

Точки ті самі, що й у системи, тож це перевірка пози, а НЕ незалежний еталон точності.

Вихід у data/<participant>/<condition>/: pose_check.csv і pose_check.jpg (перевірте очима).
replay.py переносить ok у стовпець pose_ok."""
import argparse, csv, glob, os, re, sys
import cv2
import numpy as np
import hand_tracker as ht
import replay

TOL = {"rest": 20, "side": 15, "front": 20, "elbow": 20}   # допуск, градуси
MIN_REACH = 0.6      # side*: довжина руки на кадрі / у Т-позі; менше - рука йде на камеру або зігнута
MAX_BEND = 35        # side*: найбільший згин ліктя на кадрі
MAX_SPREAD = 0.4     # front*: зап'ястя вбік від плеча, у довжинах тулуба
MAX_UPPER = 35       # elbow*: плече має висіти вздовж тіла
MIN_FRAMES = 5
FIELDS = ["pose", "repeat", "side", "kind", "target", "angle", "ok", "reason", "frames"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def arm_geometry(xy, person_side):
    """Геометрія руки на кадрі; xy - точки в пікселях. Довжини - у довжинах тулуба."""
    mp_side = {"Left": "Right", "Right": "Left"}[person_side] if ht.SWAP_POSE else person_side
    other = "Right" if mp_side == "Left" else "Left"
    s, e, w = (xy[d[mp_side]] for d in (ht.P_SHOULDER, ht.P_ELBOW, ht.P_WRIST))
    torso = (xy[23] + xy[24]) / 2 - (xy[11] + xy[12]) / 2
    size, down = np.linalg.norm(torso) + 1e-9, unit(torso)
    out = np.array([-down[1], down[0]])
    if np.dot(out, s - xy[ht.P_SHOULDER[other]]) < 0:
        out = -out
    deg = lambda v: float(np.degrees(np.arctan2(np.dot(v, out), np.dot(v, down))))
    bend = np.degrees(np.arccos(np.clip(np.dot(unit(e - s), unit(w - e)), -1, 1)))
    return {"angle": deg(w - s) % 360 if deg(w - s) < -90 else deg(w - s),
            "upper": abs(deg(e - s)), "bend": float(bend),
            "reach": float(np.linalg.norm(w - s) / size),
            "drop": float(np.dot(w - s, down) / size),
            "fore_drop": float(np.dot(w - e, down) / size),
            "spread": float(np.dot(w - s, out) / size)}


def acos_deg(x):
    return float(np.degrees(np.arccos(np.clip(x, -1, 1))))


def check(pose, g, rest=None, tpose=None):
    """(kind, target, angle, причина); порожня причина - поза правильна.
    rest, tpose - геометрія цієї ж руки в calib_rest і calib_t."""
    if pose in ("rest", "calib_rest"):
        bad = "" if abs(g["angle"]) <= TOL["rest"] else "рука не вздовж тіла"
        if not bad and rest and g["drop"] < 0.85 * rest["drop"]:
            bad = "рука зігнута або винесена вперед"
        return "measured", 0, abs(g["angle"]), bad
    m = re.fullmatch(r"(front|side|elbow)(\d+)", "side90" if pose == "calib_t" else pose)
    if not m:
        raise ValueError(f"Невідома поза: {pose}")
    kind, target = m[1], int(m[2])
    if kind == "side":
        angle, bad = g["angle"], ""
        if tpose and g["reach"] < MIN_REACH * tpose["reach"]:
            bad = "рука йде на камеру або зігнута, а не вбік"
        elif g["bend"] > MAX_BEND:
            bad = "лікоть зігнутий"
    elif kind == "front":
        angle = acos_deg(g["drop"] / rest["drop"])
        bad = "рука відведена вбік" if g["spread"] > MAX_SPREAD else ""
    else:
        angle = acos_deg(g["fore_drop"] / rest["fore_drop"])
        bad = "лікоть не біля тіла" if g["upper"] > MAX_UPPER else ""
    if not bad and abs(angle - target) > TOL[kind]:
        what = "згин" if kind == "elbow" else "рука"
        less, more = ("замалий", "завеликий") if kind == "elbow" else ("занизько", "зависоко")
        bad = f"{what} {less if angle < target else more}"
    return "measured" if kind == "side" else "estimate", target, angle, bad


def hold_geometry(base, fps):
    """({рука: (медіанна геометрія, кадрів)}, кадр із середини утримання, його точки в пікселях)."""
    with open(base + "_time.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # record_session.py фази не пише: там увесь кліп - утримання
    hold = {int(r["frame"]) for r in rows if r.get("phase", "hold") == "hold"}
    frames = [f for f in replay.detect(base, fps) if f["frame"] in hold and f["pose"] is not None]
    middle = sorted(hold)[len(hold) // 2]
    cap = cv2.VideoCapture(base + ".avi")
    image = None
    for _ in range(middle + 1):
        ok, got = cap.read()
        if not ok:
            break
        image = got
    cap.release()
    if image is None:
        sys.exit(f"Не вдалося прочитати {base}.avi")
    image = cv2.flip(image, 1)            # точки в кеші пораховано для дзеркального кадру
    h, w = image.shape[:2]
    pixels = lambda f: f["pose"]["img"][:, :2] * [w, h]
    result = {}
    for side in ("Left", "Right"):
        mp_side = {"Left": "Right", "Right": "Left"}[side] if ht.SWAP_POSE else side
        need = (11, 12, 23, 24, ht.P_ELBOW[mp_side], ht.P_WRIST[mp_side])
        geo = [arm_geometry(pixels(f), side) for f in frames
               if all(ht._point_ok(f["pose"], i) for i in need)]
        if len(geo) >= MIN_FRAMES:
            result[side] = ({k: float(np.median([g[k] for g in geo])) for k in geo[0]}, len(geo))
    near = min(frames, key=lambda f: abs(f["frame"] - middle), default=None)
    return result, image, None if near is None else pixels(near)


def draw(image, xy, title, good):
    color = (0, 200, 0) if good else (0, 0, 255)
    view = image.copy()
    if xy is not None:
        for a, b in ((11, 12), (23, 24), (11, 23), (12, 24), (11, 13), (13, 15), (12, 14), (14, 16)):
            cv2.line(view, tuple(map(int, xy[a])), tuple(map(int, xy[b])), color, 3)
    view = cv2.resize(view, (480, 360))
    cv2.rectangle(view, (0, 0), (480, 30), (0, 0, 0), -1)
    cv2.putText(view, title, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return view


def main():
    ap = argparse.ArgumentParser(description="Перевірка поз за однією камерою спереду")
    ap.add_argument("participant"); ap.add_argument("condition")
    ap.add_argument("--fps", type=float, default=21.0, help="як у replay.py (спільний кеш)")
    a = ap.parse_args()
    folder = os.path.join("data", a.participant, a.condition)
    names = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(folder, "*_r*.avi"))}
    calib = ["calib_rest_r1", "calib_t_r1"]
    if not names.issuperset(calib):
        sys.exit(f"У {folder} немає кліпів calib_rest_r1 і calib_t_r1. Спершу split_session.py")
    base_geo, table, tiles, wrong = {}, [], [], []
    for name in calib + sorted(names - set(calib)):
        pose, rep = name.rsplit("_r", 1)
        geo, image, xy = hold_geometry(os.path.join(folder, name), a.fps)
        if name in calib:
            base_geo[name] = geo
        notes, angles = [], []
        for side in ("Left", "Right"):
            row = {"pose": pose, "repeat": rep, "side": side, "kind": "", "target": "",
                   "angle": "", "ok": 0, "frames": 0}
            ref = [base_geo.get(c, {}).get(side, (None,))[0] for c in calib]
            if side not in geo:
                row["reason"] = "руку, плечі або стегна не видно"
            elif name not in calib and None in ref:
                row["reason"] = "немає калібрувальної пози для цієї руки"
            else:
                g, row["frames"] = geo[side]
                row["kind"], row["target"], angle, row["reason"] = check(
                    pose, g, *(ref if name not in calib else (None, None)))
                row["angle"], row["ok"] = round(angle, 1), int(not row["reason"])
            table.append(row)
            angles.append("-" if row["angle"] == "" else f"{row['angle']:.0f}")
            if row["reason"]:
                notes.append(f"{'ліва' if side == 'Left' else 'права'}: {row['reason']}")
        print(f"{'ТАК' if not notes else 'НІ '} {name:14} ліва {angles[0]:>3}°, права {angles[1]:>3}°"
              f"{'  ' if notes else ''}{'; '.join(notes)}")
        if notes:
            wrong.append(name)
        tiles.append(draw(image, xy, f"{name} L{angles[0]} R{angles[1]} "
                                    f"{'BAD' if notes else 'OK'}", not notes))
    with open(os.path.join(folder, "pose_check.csv"), "w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader(); out.writerows(table)
    cols = 4
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    cv2.imwrite(os.path.join(folder, "pose_check.jpg"),
                np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    print(f"\nПравильно: {len(names) - len(wrong)} з {len(names)}. "
          f"Перевірте очима {os.path.join(folder, 'pose_check.jpg')}")
    if set(wrong) & set(calib):
        print("УВАГА: калібрувальна поза хибна, тож решті оцінок довіряти не можна.")


if __name__ == "__main__":
    main()
