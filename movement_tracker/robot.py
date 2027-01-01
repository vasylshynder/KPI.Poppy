# -*- coding: utf-8 -*-
"""Керування Poppy: кути людини -> мотори, згладжування, положення за замовчуванням."""
import threading
import time
from collections import deque
from time import monotonic, sleep     # справжній час: replay.py підміняє time у цьому модулі

import numpy as np


# ----------------------------------------------------------------------------
# Керування Poppy
# ----------------------------------------------------------------------------
# Правила (перевіряються щокадру, зверху вниз):
#   1. Ні рук, ні тіла немає довше NO_HANDS_TIME -> Poppy у DEFAULT_POSE.
#   2. Інакше -> руки Poppy повторюють ваші:
#        * видно плече, лікоть і зап'ястя (Pose) -> плече вперед/вбік + згин ліктя;
#        * видно лише кисть                      -> плече за висотою кисті, лікоть прямий.
#
# УСІ КУТИ ТА ЗНАКИ ПЕРЕВІРТЕ У V-REP — у різних версій Poppy вони можуть
# відрізнятися. Почніть з малих значень.

DEFAULT_POSE = {                 # положення "за замовчуванням" (градуси)
    "head_y": 0, "head_z": 0,
    "l_shoulder_y": 0, "r_shoulder_y": 0,
    "l_shoulder_x": 0, "r_shoulder_x": 0,
    "l_elbow_y": 0, "r_elbow_y": 0,
}
ARM_UP = -150          # shoulder_y, рука вгору (якщо йде назад — поставте +150)
SHOULDER_Y_SIGN = -1   # знак shoulder_y для підняття вперед (узгоджений з ARM_UP)
SIDE_MAX = 135         # shoulder_x, максимум відведення вбік. Було 90 — лише програмне обмеження:
                       # перевірка в V-REP показала, що shoulder_x фізично доходить до 135°
                       # (межі суглоба від -20° до 195°)
L_SIDE_SIGN = 1        # знак "вбік" для лівого плеча Poppy
R_SIDE_SIGN = -1       # знак "вбік" для правого плеча Poppy
ELBOW_SIGN = -1        # знак згину ліктя (якщо лікоть гнеться назад — поставте 1)
ELBOW_MAX = 130        # максимальний згин ліктя Poppy, градуси

MIRROR = True          # True: ваша ліва рука -> права рука Poppy (як дзеркало)
                       # False: ваша ліва -> ліва рука Poppy

# Запасний режим (тіла не видно, лише кисть): висота кисті -> кут плеча
FOLLOW_Y_DOWN = 0.85   # зап'ястя тут (низ кадру)  -> рука Poppy опущена
FOLLOW_Y_UP = 0.20     # зап'ястя тут (верх кадру) -> рука Poppy вгорі
FOLLOW_X_RANGE = 0.40  # на скільки (частка кадру) відвести руку від центру для SIDE_MAX

SMOOTH = 0.3           # згладжування 0..1 (менше = плавніше, але повільніше)
SEND_EVERY = 0.05      # не частіше ніж раз на 50 мс надсилати команди
MIN_STEP = 2.0         # не надсилати зміни менші за 2°
MOVE_TIME = 2.0        # тривалість плавних рухів (home, arms up, default), сек
MOVE_STEP = 0.02       # як часто плавний рух оновлює кут мотора, сек
NO_HANDS_TIME = 1.0    # скільки секунд без рук/тіла до переходу в default
ARM_HOLD_MAX = 2.0     # скільки секунд тримати невидиму руку; потім вона плавно опускається

ARM_MOTORS = ("shoulder_y", "shoulder_x", "elbow_y")
ANGLE_SMOOTH_N = 5     # скільки останніх кадрів усереднювати (медіана)


_moves_lock = threading.Lock()


class RobotState:
    """Усе, що змінюється під час роботи. Один об'єкт `state` на програму."""

    def __init__(self):
        self.poppy = None        # створюється в main(); None = працюємо без робота (--no-robot)
        self.status = "очікування"  # текст для термінала
        self.smooth = {}         # згладжені кути для режиму повторення
        self.hist = {}           # останні цілі для кожного мотора (для медіани)
        self.last_sent = {}      # останній надісланий кут для кожного мотора
        self.moves = {}          # мотор -> (звідки, куди, коли почали, тривалість) плавного руху
        self.arm_seen_t = {}     # мотор -> коли востаннє бачили відповідну частину руки
        self.reset()

    def reset(self):
        """Забуває рухи (робот і напис лишаються): replay.py викликає перед кожним кліпом."""
        self.mode = None         # "default" / "follow"
        self.last_seen = 0.0     # коли востаннє бачили руку або тіло
        self.last_send_t = 0.0
        for d in (self.smooth, self.hist, self.last_sent, self.arm_seen_t):
            d.clear()
        with _moves_lock:
            self.moves.clear()


state = RobotState()


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _ease(move, now):
    """Кут плавного руху в момент now: повільний початок і кінець (minimum jerk)."""
    start, goal, t0, duration = move
    u = _clamp((now - t0) / duration, 0, 1)
    return start + (goal - start) * u ** 3 * (10 - 15 * u + 6 * u * u)


def _run_moves():
    """Потік плавних рухів: живе, доки є що рухати."""
    while True:
        with _moves_lock:
            now = monotonic()
            for motor, move in list(state.moves.items()):
                getattr(state.poppy, motor).goal_position = round(_ease(move, now), 1)
                if now - move[2] >= move[3]:
                    del state.moves[motor]
            if not state.moves:
                return
        sleep(MOVE_STEP)


def send(motor, pos, smooth):
    """smooth=True — плавний рух за MOVE_TIME; False — одразу (для повторення).

    goto_position() з pypot тут не годиться: у V-REP рука проходила 150° за 0.2 с
    за будь-якої тривалості, і Poppy падав."""
    state.last_sent[motor] = pos
    if state.poppy is None:          # режим без робота: лише запам'ятовуємо кут
        return
    m = getattr(state.poppy, motor)
    with _moves_lock:
        if smooth:
            idle = not state.moves
            state.moves[motor] = (m.goal_position, pos, monotonic(), MOVE_TIME)
            if idle:
                threading.Thread(target=_run_moves, daemon=True).start()
        else:
            state.moves.pop(motor, None)
            m.goal_position = pos


def _sent(motor, default):
    """Де мотор зараз: посеред плавного руху - проміжний кут, інакше останній надісланий."""
    with _moves_lock:
        move = state.moves.get(motor)
    return _ease(move, monotonic()) if move else state.last_sent.get(motor, default)


def set_pose(pose):
    """Плавно ставить мотори в позицію; надсилає лише те, що змінилось."""
    for motor, pos in pose.items():
        if state.last_sent.get(motor) != pos:
            send(motor, pos, smooth=True)


def _set_mode(mode, status):
    if mode != state.mode:
        state.smooth.clear()
    state.mode, state.status = mode, status


def arm_side(label):
    """Яким плечем Poppy керує ця рука людини: 'l' або 'r'."""
    if MIRROR:
        return "r" if label == "Left" else "l"
    return "l" if label == "Left" else "r"


def _targets_from_pose(arm, side):
    """Кути Poppy з кутів руки людини (Pose)."""
    side_sign = L_SIDE_SIGN if side == "l" else R_SIDE_SIGN
    return {
        f"{side}_shoulder_y": SHOULDER_Y_SIGN * _clamp(arm["flex"], 0, abs(ARM_UP)),
        f"{side}_shoulder_x": side_sign * _clamp(arm["abduct"], 0, SIDE_MAX),
        f"{side}_elbow_y": ELBOW_SIGN * _clamp(arm["elbow"], 0, ELBOW_MAX),
    }


def _targets_from_hand(h, side):
    """Запасний варіант: кути Poppy з положення кисті в кадрі."""
    x, y = h["wrist"]
    up = _clamp((FOLLOW_Y_DOWN - y) / (FOLLOW_Y_DOWN - FOLLOW_Y_UP), 0, 1)
    out = (0.5 - x) if h["label"] == "Left" else (x - 0.5)
    out = _clamp(out / FOLLOW_X_RANGE, 0, 1)
    side_sign = L_SIDE_SIGN if side == "l" else R_SIDE_SIGN
    return {
        f"{side}_shoulder_y": ARM_UP * up,
        f"{side}_shoulder_x": side_sign * SIDE_MAX * out,
        f"{side}_elbow_y": DEFAULT_POSE[f"{side}_elbow_y"],
    }


def follow_arms(hands_data, pose_data, now):
    """Руки Poppy повторюють руки людини, які видно на камері.
    Руку, яку не видно, Poppy не рухає: мотори тримають її останнє положення.
    Не видно лише зап'ястя - плече рухається далі, а лікоть тримається."""
    targets, sources, held = {}, [], set()

    for label in ("Left", "Right"):
        side = arm_side(label)
        name_ua = "ліва" if label == "Left" else "права"
        arm = pose_data.get(label) if pose_data else None
        hand = next((h for h in hands_data if h["label"] == label), None)
        if arm and arm["upper"]:
            both = _targets_from_pose(arm, side)
            if not arm["visible"]:
                del both[f"{side}_elbow_y"]      # без зап'ястя згин ліктя невідомий
            targets.update(both)
            sources.append(f"{name_ua}: тіло" + ("" if arm["visible"] else " (без зап'ястя)"))
        elif hand is not None:
            targets.update(_targets_from_hand(hand, side))
            sources.append(f"{name_ua}: кисть")
        else:
            held_for = now - state.arm_seen_t.get(f"{side}_shoulder_y", now)
            sources.append(f"{name_ua}: не видно, " +
                           ("опускаю" if held_for > ARM_HOLD_MAX else "тримаю"))

    # Рука (або лише лікоть) не видна: спершу тримаємо її на місці ARM_HOLD_MAX с,
    # потім плавно опускаємо в default (щоб не залишалась піднятою назавжди)
    for side in ("l", "r"):
        for joint in ARM_MOTORS:
            name = f"{side}_{joint}"
            if name in targets:
                state.arm_seen_t[name] = now
                continue
            if now - state.arm_seen_t.get(name, now) > ARM_HOLD_MAX:
                targets[name] = DEFAULT_POSE[name]
            else:
                targets[name] = state.smooth.get(name, _sent(name, DEFAULT_POSE[name]))
            held.add(name)
            state.hist.pop(name, None)      # стара історія не змішається з новими кутами

    # медіана за останні кадри прибирає одиничні стрибки моделі (лише для видимих рук)
    for motor in list(targets):
        if motor in held:
            continue
        h = state.hist.setdefault(motor, deque(maxlen=ANGLE_SMOOTH_N))
        h.append(targets[motor])
        targets[motor] = float(np.median(h))

    # згладжування, щоб робот не тремтів
    for motor, target in targets.items():
        prev = state.smooth.get(motor, _sent(motor, target))
        state.smooth[motor] = prev + SMOOTH * (target - prev)

    # надсилаємо не надто часто і лише помітні зміни
    if now - state.last_send_t >= SEND_EVERY:
        for motor, value in state.smooth.items():
            if abs(value - state.last_sent.get(motor, float("inf"))) >= MIN_STEP:
                send(motor, round(value, 1), smooth=False)
        state.last_send_t = now
    return ", ".join(sources)


def on_hand_data(hand):
    """Викликається для кожної руки окремо. Зараз усе керування — в on_frame()."""
    pass


def on_frame(hands_data, pose_data=None):
    """Викликається ОДИН раз на кадр з усіма руками і позою. Уся логіка Poppy тут."""
    now = time.time()
    body_visible = bool(pose_data) and any(a["upper"] for a in pose_data.values())

    # 1. Нічого немає -> default
    if not hands_data and not body_visible:
        if now - state.last_seen >= NO_HANDS_TIME and state.mode != "default":
            set_pose(DEFAULT_POSE)
            _set_mode("default", "нікого немає -> положення за замовчуванням")
        return
    state.last_seen = now

    # Повторення рук; голова завжди прямо
    set_pose({"head_y": DEFAULT_POSE["head_y"], "head_z": DEFAULT_POSE["head_z"]})
    _set_mode("follow", "повторює ваші руки")
    src = follow_arms(hands_data, pose_data, now)
    _set_mode("follow", f"повторює ваші руки ({src})")
