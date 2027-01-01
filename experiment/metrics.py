#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Числа для таблиці експерименту з results.csv (спершу запустіть replay.py).
  python experiment/metrics.py                                   # -> measurements.csv
  python experiment/metrics.py --reference заміри.csv умови.csv  # ще й похибка кожного варіанта -> ablation.csv
--reference - аркуші «Заміри» й «Умови», завантажені з таблиці як CSV (потрібні «Еталон, °» і «Файл CSV»).

Рахуються лише кадри утримання пози (phase = hold), де руку видно; за замовчуванням права рука.
  system - медіана кута за утримання (після калібрування й мертвої зони);
  jitter - стандартне відхилення того самого кута;
  raw_*  - те саме для кута до калібрування й мертвої зони;
  cmd_*  - те саме для кута, надісланого мотору (після медіани й згладжування).
Поза rest дає три рядки: flex0, abduct0, elbow0. Рядки йдуть у порядку таблиці.
Біля 0° мертва зона обнуляє кут, тож там system і jitter часто рівно 0: дивіться ще й raw_*."""
import argparse, csv, os, re, statistics as st

MOVES = {"front": "flex", "side": "abduct", "elbow": "elbow"}
CMD = {"flex": "cmd_shoulder_y", "abduct": "cmd_shoulder_x", "elbow": "cmd_elbow_y"}
BASE = "2m_norm"                       # умови аркуша «Заміри»: у назві файлу їх немає
CONDITIONS = [BASE, "15dm_norm", "3m_norm", "15dm_dim", "2m_dim", "3m_dim"]
FIELDS = ["file", "person", "condition", "move", "angle", "repeat", "system", "jitter",
          "raw_system", "raw_jitter", "cmd_system", "cmd_jitter", "frames", "visible_pct", "pose_ok"]


def targets(pose):
    """front90 -> [("flex", 90)]; rest -> нуль для всіх трьох рухів."""
    if pose == "rest":
        return [(m, 0) for m in MOVES.values()]
    m = re.fullmatch(r"(front|side|elbow)(\d+)", pose)
    return [(MOVES[m[1]], int(m[2]))] if m else []


def file_name(person, condition, move, angle, rep):
    middle = "" if condition == BASE else condition + "_"
    return f"{person}_{middle}{move}{angle}_r{rep}.csv"


def order(row):
    cond = row["condition"]
    return (row["variant"], CONDITIONS.index(cond) if cond in CONDITIONS else len(CONDITIONS), cond,
            row["person"], list(MOVES.values()).index(row["move"]), row["angle"], int(row["repeat"]))


def spread(values):
    """(медіана, стандартне відхилення)."""
    if not values:
        return "", ""
    return round(st.median(values), 1), round(st.stdev(values), 2) if len(values) > 1 else 0.0


def measure(path, side="Right"):
    """Рядок для кожного варіанта, кліпу й руху. Файл великий, тому читаємо потоком."""
    groups = {}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "phase" not in reader.fieldnames:
            raise SystemExit(f"{path} створено старою версією replay.py. Запустіть replay.py ще раз.")
        for r in reader:
            if r["side"] != side or r["phase"] != "hold":
                continue
            for move, angle in targets(r["pose"]):
                key = (r["variant"], r["person"], r["condition"], move, angle, r["rep"])
                g = groups.setdefault(key, {"n": 0, "ok": r["pose_ok"], "a": [], "raw": [], "cmd": []})
                g["n"] += 1
                if r["visible"] != "1":
                    continue
                g["a"].append(float(r[move])); g["raw"].append(float(r["raw_" + move]))
                if r[CMD[move]] != "":
                    g["cmd"].append(abs(float(r[CMD[move]])))
    rows = []
    for (variant, person, cond, move, angle, rep), g in groups.items():
        row = {"variant": variant, "file": file_name(person, cond, move, angle, rep),
               "person": person, "condition": cond, "move": move, "angle": angle, "repeat": rep,
               "frames": len(g["a"]), "visible_pct": round(100 * len(g["a"]) / g["n"]), "pose_ok": g["ok"]}
        for name, key in (("", "a"), ("raw_", "raw"), ("cmd_", "cmd")):
            row[name + "system"], row[name + "jitter"] = spread(g[key])
        rows.append(row)
    return sorted(rows, key=order)


def load_reference(path):
    """{файл: виміряний кут} з аркуша, збереженого як CSV (роздільник , або ; - дробова кома теж)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    for sep in ",;\t":
        rows = list(csv.reader(text.splitlines(), delimiter=sep))
        head = next((i for i, r in enumerate(rows) if "Еталон, °" in r and "Файл CSV" in r), None)
        if head is not None:
            ref, name = rows[head].index("Еталон, °"), rows[head].index("Файл CSV")
            return {r[name]: float(r[ref].replace(",", ".")) for r in rows[head + 1:]
                    if len(r) > max(ref, name) and r[ref].strip()}
    raise SystemExit(f"{path}: немає стовпців «Еталон, °» і «Файл CSV»")


def ablation(rows, refs):
    """MAE й дрижання кожного варіанта за замірами, для яких є еталон."""
    out = []
    for variant in dict.fromkeys(r["variant"] for r in rows):
        for move in ("all", *MOVES.values()):
            part = [r for r in rows if r["variant"] == variant and move in ("all", r["move"])
                    and r["file"] in refs and r["cmd_system"] != ""]
            if part:
                mean = lambda f: round(st.mean(f(r) for r in part), 2)
                out.append({"variant": variant, "move": move, "n": len(part),
                            "mae": mean(lambda r: abs(r["system"] - refs[r["file"]])),
                            "bias": mean(lambda r: r["system"] - refs[r["file"]]),
                            "jitter": mean(lambda r: r["jitter"]),
                            "cmd_mae": mean(lambda r: abs(r["cmd_system"] - refs[r["file"]])),
                            "cmd_jitter": mean(lambda r: r["cmd_jitter"])})
    return out


def save(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:     # -sig: щоб Excel бачив кирилицю
        out = csv.DictWriter(f, fields, extrasaction="ignore")
        out.writeheader(); out.writerows(rows)
    print(f"{path}: {len(rows)} рядків")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Медіана й дрижання кутів для таблиці експерименту")
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--side", choices=["Left", "Right"], default="Right", help="рука людини")
    ap.add_argument("--reference", nargs="+", metavar="CSV", help="аркуші з виміряним еталоном")
    a = ap.parse_args(argv)
    rows = measure(a.results, a.side)
    full = [r for r in rows if r["variant"] == "full"]
    save("measurements.csv", FIELDS, full)
    for r in full:
        if r["visible_pct"] < 80:
            print(f"  УВАГА: {r['file']}: руку видно лише у {r['visible_pct']}% кадрів")
        if r["pose_ok"] == "0":
            print(f"  УВАГА: {r['file']}: перевірка пози не пройдена")
    if a.reference:
        refs = {}
        for path in a.reference:
            refs.update(load_reference(path))
        missing = sorted(set(refs) - {r["file"] for r in full})
        if missing:
            print(f"  УВАГА: для {len(missing)} еталонів немає запису, напр. {missing[0]}")
        save("ablation.csv", ["variant", "move", "n", "mae", "bias", "jitter", "cmd_mae", "cmd_jitter"],
             ablation(rows, refs))


if __name__ == "__main__":
    main()
