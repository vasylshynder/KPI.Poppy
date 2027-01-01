#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тести metrics.py (без камери й MediaPipe). Запуск: python -m unittest -v tests.test_metrics"""
import csv, os, tempfile, unittest
import metrics

HEAD = ["variant", "person", "condition", "pose", "rep", "side", "visible", "phase", "pose_ok",
        "raw_flex", "raw_abduct", "raw_elbow", "flex", "abduct", "elbow",
        "cmd_shoulder_y", "cmd_shoulder_x", "cmd_elbow_y"]


def row(pose, flex, phase="hold", side="Right", visible=1, variant="full", cond="2m_norm"):
    return [variant, "U1", cond, pose, 1, side, visible, phase, 1,
            flex + 5, 1, 2, flex, 0, 0, -flex, 0, 0]


class MetricsTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        self.dir = d.name

    def path(self, name, rows):
        p = os.path.join(self.dir, name)
        with open(p, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        return p

    def test_only_visible_hold_frames_of_right_arm(self):
        rows = [row("front90", v) for v in (80, 82, 84)]
        rows += [row("front90", 10, phase="transition"), row("front90", 20, side="Left"),
                 row("front90", 30, visible=0)]
        out, = metrics.measure(self.path("r.csv", [HEAD] + rows))
        self.assertEqual((out["file"], out["system"], out["jitter"]), ("U1_flex90_r1.csv", 82, 2.0))
        self.assertEqual((out["raw_system"], out["cmd_system"]), (87, 82))      # знак мотора прибрано
        self.assertEqual((out["frames"], out["visible_pct"]), (3, 75))

    def test_names_and_order_as_in_the_sheet(self):
        rows = [row("rest", 0, cond="15dm_norm"), row("elbow45", 0), row("side45", 0),
                row("front135", 130), row("front45", 40), row("rest", 0)]
        names = [r["file"] for r in metrics.measure(self.path("r.csv", [HEAD] + rows))]
        self.assertEqual(names, [f"U1_{n}_r1.csv" for n in (
            "flex0", "flex45", "flex135", "abduct0", "abduct45", "elbow0", "elbow45",
            "15dm_norm_flex0", "15dm_norm_abduct0", "15dm_norm_elbow0")])

    def test_ablation_against_measured_reference(self):
        rows = [row("front90", 80), row("front90", 95, variant="depth0.5")]
        measured = metrics.measure(self.path("r.csv", [HEAD] + rows))
        for name, text in (("a.csv", 'Еталон, °,Файл CSV\n"88,5",U1_flex90_r1.csv\n,U1_flex45_r1.csv\n'),
                           ("b.csv", 'Учасник;У3\n;\nЕталон, °;Файл CSV\n88,5;U1_flex90_r1.csv\n')):
            if name == "a.csv":
                text = text.replace("Еталон, °,", '"Еталон, °",')
            p = os.path.join(self.dir, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            refs = metrics.load_reference(p)
            self.assertEqual(refs, {"U1_flex90_r1.csv": 88.5})
        mae = {r["variant"]: (r["mae"], r["bias"]) for r in metrics.ablation(measured, refs) if r["move"] == "all"}
        self.assertEqual(mae, {"full": (8.5, -8.5), "depth0.5": (6.5, 6.5)})


if __name__ == "__main__":
    unittest.main()
