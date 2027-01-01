#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_joint_limits.py — перевірка, до якого кута Poppy у V-REP реально доходить рукою.

Надсилає по черзі кути відведення вбік (shoulder_x), підняття вперед (shoulder_y)
і згину ліктя (elbow_y) з тими самими знаками, що в hand_tracker.py,
і порівнює команду з present_position. hand_tracker.py не змінюється.

Запуск (з папки software, V-REP зі сценою Poppy має бути відкритий):
    .\\.venv\\Scripts\\python.exe tools\\check_joint_limits.py
    .\\.venv\\Scripts\\python.exe tools\\check_joint_limits.py --hold 3    # довше тримати кожну позу
    .\\.venv\\Scripts\\python.exe tools\\check_joint_limits.py --only side # лише відведення вбік
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # папка software
from movement_tracker import robot   # лише константи знаків; камера не відкривається

TOLERANCE = 3.0   # °: більша різниця між командою і положенням = рука не дійшла

# (назва, суглоб без l_/r_, знак для лівого, знак для правого, кути людини)
TESTS = {
    "side": ("shoulder_x", robot.L_SIDE_SIGN, robot.R_SIDE_SIGN, [45, 90, 105, 110, 120, 135]),
    "fwd": ("shoulder_y", robot.SHOULDER_Y_SIGN, robot.SHOULDER_Y_SIGN, [45, 90, 135, 150]),
    "elbow": ("elbow_y", robot.ELBOW_SIGN, robot.ELBOW_SIGN, [45, 90, 130, 145]),
}


def go_home(poppy, move_time):
    for motor, pos in robot.DEFAULT_POSE.items():
        getattr(poppy, motor).goto_position(pos, move_time, wait=False)
    time.sleep(move_time + 0.5)


def main():
    ap = argparse.ArgumentParser(description="Перевірка меж суглобів Poppy у V-REP")
    ap.add_argument("--hold", type=float, default=2.0, help="скільки секунд чекати в позі")
    ap.add_argument("--move", type=float, default=1.5, help="тривалість руху, сек")
    ap.add_argument("--only", choices=list(TESTS), help="перевірити лише одну групу")
    args = ap.parse_args()

    from poppy_humanoid import PoppyHumanoid
    poppy = PoppyHumanoid(simulator="vrep", scene="keep-existing")

    print("Межі з конфігурації Poppy (angle_limit):")
    for side in ("l", "r"):
        for joint in ("shoulder_x", "shoulder_y", "elbow_y"):
            m = getattr(poppy, f"{side}_{joint}")
            print(f"  {side}_{joint:11s} {getattr(m, 'angle_limit', '?')}")
    print(f"У movement_tracker/robot.py: SIDE_MAX={robot.SIDE_MAX}, ARM_UP={robot.ARM_UP}, "
          f"ELBOW_MAX={robot.ELBOW_MAX}\n")

    go_home(poppy, args.move)
    rows = []
    groups = [args.only] if args.only else list(TESTS)
    try:
        for group in groups:
            joint, l_sign, r_sign, angles = TESTS[group]
            print(f"=== {group}: {joint} ===")
            for human in angles:
                goals = {f"l_{joint}": l_sign * human, f"r_{joint}": r_sign * human}
                for motor, goal in goals.items():
                    getattr(poppy, motor).goto_position(goal, args.move, wait=False)
                time.sleep(args.move + args.hold)
                for motor, goal in goals.items():
                    present = getattr(poppy, motor).present_position
                    diff = present - goal
                    ok = abs(diff) <= TOLERANCE
                    rows.append((motor, human, goal, present, diff, ok))
                    print(f"  {motor:13s} людина {human:4d}°  команда {goal:+7.1f}  "
                          f"факт {present:+7.1f}  різниця {diff:+6.1f}  "
                          f"{'OK' if ok else 'НЕ ДІЙШЛА'}")
                # подивіться у V-REP: рука йде в правильний бік (назовні / вперед)?
            go_home(poppy, args.move)
    except KeyboardInterrupt:
        print("\nПерервано.")
    finally:
        go_home(poppy, args.move)

    print("\nПідсумок: найбільший кут, до якого рука дійшла (±%.0f°):" % TOLERANCE)
    for motor in sorted({r[0] for r in rows}):
        reached = [r[1] for r in rows if r[0] == motor and r[5]]
        failed = [r[1] for r in rows if r[0] == motor and not r[5]]
        print(f"  {motor:13s} дійшла до {max(reached) if reached else '—'}°"
              + (f"; не дійшла: {failed}" if failed else ""))
    print("\nВручну перевірте у V-REP: чи рука не проходить крізь тулуб/голову "
          "і чи рухається в правильний бік.")


if __name__ == "__main__":
    main()
