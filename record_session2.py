#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Суцільний запис сесії разом із переходами між позами (для часу встановлення й затримки).
Запуск: python record_session2.py p1 light1_2m --camera 1 --backend msmf --seed 1
Без камери: python record_session2.py p1 test --dry-run video.avi
Після кожної пози запис чекає: Enter або пробіл - далі, R або Backspace - ще раз цю позу,
Q або Esc - зберегти й вийти. R / Backspace посеред пози - почати її заново.
Клавіші працюють, лише коли активне вікно "record" (клацніть по ньому мишкою).

Вихід у data/<participant>/<condition>/:
  raw/session.avi     - увесь запис. Саме в raw/, бо replay.py бере всі data/*/*/*.avi
                        і падає на імені без "_r<номер>"; на рівень глибше його glob не заходить
  session_frames.csv  - час і мітки кожного кадру
  meta.json           - умови запису й версії
Далі split_session.py ріже запис на кліпи для replay.py."""
import argparse, csv, hashlib, json, os, platform, random, re, subprocess, sys, threading, time
from datetime import datetime, timedelta
from importlib import metadata
import cv2
import numpy as np
from record_session import POSES

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["frame_id", "t_mono", "t_wall", "pose", "repeat", "phase", "valid"]
FLUSH_EVERY = 30      # кадрів: при збої губиться не більше секунди міток
SYNC_SEC = 3.0        # скільки секунд після сигналу чекаємо на оплеск (фаза "sync", поза порожня)
NAMES_UA = {"calib_rest": "Руки вниз", "calib_t": "Т-поза 90°", "rest": "Руки вниз",
            "front": "Вперед", "side": "Вбік", "elbow": "Лікоть"}
HINTS = {"calib_rest": "руки прямо вздовж тіла", "rest": "руки прямо вздовж тіла",
         "calib_t": "прямі руки в сторони на рівні плечей",
         "front45": "прямі руки вперед, кисті на рівні пупка",
         "front90": "прямі руки вперед на рівні плечей",
         "front135": "прямі руки вперед-вгору, вище голови",
         "side45": "прямі руки в сторони, між «вниз» і Т-позою",
         "side90": "прямі руки в сторони на рівні плечей (Т)",
         "side135": "прямі руки в сторони-вгору (літера Y)",
         "elbow45": "лікті притиснуті до тіла, кисті вперед-вниз",
         "elbow90": "лікті біля тіла, передпліччя вперед (таця)"}
YELLOW, RED, GREEN = (0, 255, 255), (0, 0, 255), (0, 255, 0)
# Коди cv2.waitKey. Enter, Backspace і Esc не залежать від розкладки; к / й - це r / q
# на українській розкладці (Windows віддає їх у cp1251, а & 0xFF лишає молодший байт).
CONTINUE = {ord(" "), 13}
RETRY = {ord("r"), ord("R"), 8, 0xEA, 0xCA}
QUIT = {ord("q"), ord("Q"), 27, 0xE9, 0xC9}


def pose_ua(pose):
    """front90 -> «Вперед 90°»."""
    m = re.fullmatch(r"(front|side|elbow)(\d+)", pose)
    return f"{NAMES_UA[m[1]]} {m[2]}°" if m else NAMES_UA[pose]


def make_plan(repeats, seed):
    """[(поза, повтор)]: калібрувальні по разу, далі в кожному повторі свій випадковий порядок."""
    rng = random.Random(seed)
    plan = [(p, 1) for p in POSES if p.startswith("calib")]
    for r in range(1, repeats + 1):
        order = [p for p in POSES if not p.startswith("calib")]
        rng.shuffle(order)
        plan += [(p, r) for p in order]
    return plan


class FrameLog:
    """session_frames.csv. Мітки (не кадри) тримаємо і в пам'яті, щоб r міг змінити valid."""

    def __init__(self, path):
        self.path, self.rows = path, []
        self._open("w")
        self._csv.writerow(FIELDS)
        self._f.flush()

    def _open(self, mode):
        self._f = open(self.path, mode, newline="", encoding="utf-8")
        self._csv = csv.writer(self._f)

    def add(self, t_mono, t_wall, pose, repeat, phase):
        row = [len(self.rows), f"{t_mono:.6f}", t_wall, pose, repeat, phase, 1]
        self.rows.append(row)
        self._csv.writerow(row)
        if len(self.rows) % FLUSH_EVERY == 0:
            self._f.flush()

    def invalidate(self, start, end=None):
        """valid=0 для кадрів start..end-1 (до кінця, якщо end не задано). Файл замінюється цілком через тимчасовий,
        тож при збої лишається або стара, або нова версія."""
        for row in self.rows[start:end]:
            row[-1] = 0
        self._f.close()
        with open(self.path + ".tmp", "w", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            out.writerow(FIELDS)
            out.writerows(self.rows)
        os.replace(self.path + ".tmp", self.path)
        self._open("a")

    def close(self):
        self._f.close()


def run_session(read, write, log, plan, transition, hold, show, beep):
    """Головний цикл. read() -> (кадр, t_mono, t_wall) або None; show(кадр, текст, колір) -> клавіша.
    Фази: sync (оплеск) -> wait -> [transition -> hold -> wait] для кожної пози.
    У wait запис триває, а програма чекає на клавішу: далі / ще раз / вийти.
    Повертає (момент сигналу, чи пройдено всі пози)."""
    sync_t = None
    step, phase = 0, "sync"               # step - номер пози в plan
    phase_t = None                        # t_mono першого кадру фази
    start = end = None                    # frame_id першого кадру спроби і кадру після hold
    finished = False                      # спробу пози step завершено (hold відстояно)
    length = {"sync": SYNC_SEC, "transition": transition, "hold": hold}
    try:
        while True:
            got = read()
            if got is None:
                print("УВАГА: кадри закінчилися раніше, ніж пози.")
                break
            frame, t, wall = got
            if sync_t is None:
                sync_t = beep(t)
            if phase_t is None:
                phase_t = t
            if phase in length and t - phase_t >= length[phase]:   # кадр уже наступної фази
                if phase == "transition":
                    phase = "hold"
                else:
                    if phase == "hold":
                        finished, end = True, len(log.rows)
                    phase = "wait"
                phase_t = t
            pose, repeat = plan[step] if phase in ("transition", "hold") else ("", 0)
            # Спершу кадр, потім рядок: рядок i завжди відповідає кадру i у відео
            write(frame)
            log.add(t, wall, pose, repeat, phase)

            name, n = pose_ua(plan[step][0]), f"{step + 1}/{len(plan)}"
            left = length.get(phase, 0) - (t - phase_t)
            if phase == "sync":
                key = show(frame, f"Плесніть у долоні! {left:.0f}", YELLOW)
            elif phase == "transition":
                key = show(frame, f"{name}: {left:.0f}\n{HINTS[plan[step][0]]}", YELLOW)
            elif phase == "hold":
                key = show(frame, f"{name} ТРИМАЙТЕ {left:.0f}\n{HINTS[plan[step][0]]}", RED)
            elif finished:
                last = step + 1 == len(plan)
                nxt = "завершити" if last else f"далі: {pose_ua(plan[step + 1][0])}"
                key = show(frame, f"{name} готово ({n})\nEnter - {nxt}\nR - ще раз, Q - вийти",
                           GREEN)
            else:
                key = show(frame, f"Поза {n}: {name}\n{HINTS[plan[step][0]]}\n"
                                  "Enter - почати, Q - вийти", YELLOW)

            if key in QUIT:
                break
            if phase == "wait" and key in CONTINUE:
                if finished:
                    if step + 1 == len(plan):
                        break
                    step += 1
                phase, phase_t, start, finished = "transition", None, len(log.rows), False
            elif key in RETRY and (phase in ("transition", "hold") or finished):
                log.invalidate(start, end if finished else None)
                phase, phase_t, start, finished = "transition", None, len(log.rows), False
    finally:
        # q, кінець відео або збій посеред пози: незавершена спроба не придатна для вимірювань
        if not finished and start is not None:
            log.invalidate(start)
    return sync_t, finished and step + 1 == len(plan)


def git_hash():
    """Короткий хеш коміту; "-dirty", якщо є незакомічені зміни (зокрема нові файли)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                              encoding="utf-8", check=True).stdout.strip()
    try:
        code = git("rev-parse", "--short", "HEAD")
        dirty = git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        print("УВАГА: не вдалося дізнатися версію коду з git.")
        return None
    if dirty:
        print("УВАГА: є незакомічені зміни, версія коду в meta.json матиме позначку -dirty.")
        code += "-dirty"
    return code


def calib_hash():
    path = os.path.join(HERE, "poppy_calib.json")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def make_show(font):
    def show(frame, text, color):
        """Перший рядок великий, решта (підказки й клавіші) дрібніші."""
        view = cv2.flip(frame, 1)         # дзеркально лише на екрані, у файл пишемо як є
        big = min(view.shape[0] // 10, view.shape[1] // 18)   # щоб найдовший підпис уліз
        small = int(big * 0.6)
        lines = text.split("\n")
        height = int(big * 1.4 + small * 1.3 * (len(lines) - 1) + small * 0.4)
        cv2.rectangle(view, (0, 0), (view.shape[1], height), (0, 0, 0), -1)
        # FontFace, бо шрифти Hershey (cv2.FONT_...) не мають кирилиці
        y = int(big * 1.1)
        cv2.putText(view, lines[0], (15, y), color, font, big, 700)
        for line in lines[1:]:
            y += int(small * 1.3)
            cv2.putText(view, line, (15, y), (255, 255, 255), font, small, 500)
        cv2.imshow("record", view)
        return cv2.waitKey(1) & 0xFF
    return show


def beep_now(_t):
    """Сигнал в окремому потоці: Beep блокує, а кадри мають читатися без паузи."""
    t = time.perf_counter()
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(1000, 300), daemon=True).start()
    except ImportError:
        print("УВАГА: winsound є лише на Windows, сигналу не буде.")
    return t


def main():
    ap = argparse.ArgumentParser(description="Суцільний запис сесії з переходами між позами")
    ap.add_argument("participant"); ap.add_argument("condition")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=["auto", "dshow", "msmf"], default="auto")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0, help="порядок поз (той самий seed = той самий порядок)")
    ap.add_argument("--hold", type=float, default=5.0, help="утримання пози, с")
    ap.add_argument("--transition", type=float, default=3.0, help="перехід у позу, с")
    ap.add_argument("--lux", type=float, help="освітленість на рівні грудей, лк")
    ap.add_argument("--distance-m", type=float)
    ap.add_argument("--camera-height-cm", type=float)
    ap.add_argument("--dry-run", metavar="ВІДЕО", help="кадри з файлу замість камери, без вікна")
    a = ap.parse_args()
    if a.hold <= 0 or a.transition <= 0 or a.repeats < 1:
        ap.error("--hold і --transition мають бути більші за 0, --repeats - не менше 1")

    folder = os.path.join("data", a.participant, a.condition)
    video_path = os.path.join(folder, "raw", "session.avi")
    frames_path = os.path.join(folder, "session_frames.csv")
    meta_path = os.path.join(folder, "meta.json")
    for p in (video_path, frames_path, meta_path):
        if os.path.exists(p):
            sys.exit(f"{p} уже існує. Видаліть попередню сесію або вкажіть інший condition.")

    if a.dry_run:
        cap = cv2.VideoCapture(a.dry_run)
    else:
        api = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[a.backend]
        cap = cv2.VideoCapture(a.camera, api)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    if not cap.isOpened():
        sys.exit(f"Не вдалося відкрити {a.dry_run or f'камеру {a.camera}'}")
    ok, first = cap.read()
    if not ok:
        sys.exit("Кадр не отримано")
    h, w = first.shape[:2]

    # VideoWriter вимагає FPS наперед, а справжній стане відомий лише після запису (і він
    # нерівномірний). Тому пишемо з номінальним FPS камери, а справжній час кожного кадру -
    # лише в session_frames.csv; на тривалість session.avi у програвачі не покладайтеся.
    nominal = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= nominal <= 240:           # деякі драйвери повертають 0 або сміття
        nominal = 30.0

    if a.dry_run:
        pending, n = [first], 0
        mono0, wall0 = time.perf_counter(), datetime.now()

        def read():
            """Час - за FPS файлу: інакше 60 с відео промайнули б за кілька секунд."""
            nonlocal n
            good, frame = (True, pending.pop()) if pending else cap.read()
            if not good:
                return None
            dt, n = n / nominal, n + 1
            return (frame, mono0 + dt,
                    (wall0 + timedelta(seconds=dt)).isoformat(timespec="milliseconds"))

        def show(*_):
            return ord(" ")               # без людини: після кожної пози одразу далі

        def beep(t):
            return t                      # без звуку: моментом сигналу вважаємо перший кадр
    else:
        show, beep = make_show(cv2.FontFace("sans")), beep_now

        def read():
            good, frame = cap.read()
            t = time.perf_counter()       # момент отримання кадру, а не його зйомки
            if not good:
                return None
            if frame.shape[:2] != (h, w):  # VideoWriter мовчки викинув би такий кадр
                print("УВАГА: камера змінила роздільну здатність, запис зупинено.")
                return None
            return frame, t, datetime.now().isoformat(timespec="milliseconds")

        while True:                       # до старту нічого не пишемо
            good, frame = cap.read()
            if not good:
                sys.exit("Кадр не отримано з камери")
            key = show(frame, "Enter - старт запису\nпісля сигналу плесніть у долоні", YELLOW)
            if key in QUIT:
                return
            if key in CONTINUE:
                break

    plan = make_plan(a.repeats, a.seed)
    meta = {
        "participant": a.participant, "condition": a.condition, "seed": a.seed,
        "repeats": a.repeats, "pose_order": [{"pose": p, "repeat": r} for p, r in plan],
        "hold_s": a.hold, "transition_s": a.transition,
        "sync_t_mono": None, "fps_measured": None, "fps_nominal": nominal,
        "frames": None, "completed": False, "dry_run": a.dry_run,
        "resolution": [w, h], "lux_chest": a.lux, "distance_m": a.distance_m,
        "camera_height_cm": a.camera_height_cm,
        "python": platform.python_version(), "opencv": cv2.__version__,
        "mediapipe": metadata.version("mediapipe"), "numpy": np.__version__,
        "os": platform.platform(), "code_git_hash": git_hash(),
        "calib_sha256_12": calib_hash(),
    }
    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"MJPG"), nominal, (w, h))
    if not writer.isOpened():
        sys.exit(f"Не вдалося створити {video_path}")
    save_json(meta_path, meta)            # одразу, щоб умови запису не зникли при збої
    log = FrameLog(frames_path)
    try:
        meta["sync_t_mono"], meta["completed"] = run_session(
            read, writer.write, log, plan, a.transition, a.hold, show, beep)
    finally:
        writer.release(); log.close(); cap.release()
        if not a.dry_run:
            cv2.destroyAllWindows()
        times = [float(row[1]) for row in log.rows]
        meta["frames"] = len(times)
        if len(times) > 1:
            meta["fps_measured"] = round((len(times) - 1) / (times[-1] - times[0]), 3)
        save_json(meta_path, meta)

    check = cv2.VideoCapture(video_path)
    in_video = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
    check.release()
    if in_video != len(log.rows):
        print(f"УВАГА: у відео {in_video} кадрів, а в session_frames.csv {len(log.rows)}!")
    print(f"{folder}: {len(log.rows)} кадрів, {meta['fps_measured']} FPS, "
          f"{'усі пози пройдено' if meta['completed'] else 'сесію не завершено'}")


if __name__ == "__main__":
    main()
