#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Сесія вимірювань одного учасника: запис -> нарізка на кліпи -> перевірка поз, однією командою.
Запуск: python experiment/session.py p1 light1_2m --camera 1 --backend msmf --seed 1
Окремий крок ще раз, для вже записаної сесії:
  python experiment/session.py p1 light1_2m --only split --overwrite    # нарізати заново
  python experiment/session.py p1 light1_2m --only check                # лише перевірка поз
Без звукового сигналу на старті: додайте --no-sound (плескати за підказкою на екрані).
Без камери: python experiment/session.py p1 test --dry-run video.avi

1. record - суцільний запис разом із переходами між позами (для часу встановлення й затримки).
Після кожної пози запис чекає: Enter або пробіл - далі, R або Backspace - ще раз цю позу,
Q або Esc - зберегти й вийти. R / Backspace посеред пози - почати її заново.
Клавіші працюють, лише коли активне вікно "record" (клацніть по ньому мишкою).
З --auto 8 наступна поза починається сама через 8 с; P - зупинити відлік (далі - Enter).

2. split - ріже запис на кліпи <pose>_r<repeat>.avi + _time.csv для replay.py.
Кліп = transition + hold однієї спроби, лише valid=1. raw/session.avi лишається.

3. check - чи правильно учасник показав позу, за однією камерою спереду.
Глибина MediaPipe тут не використовується, лише положення точок на кадрі:
  side*   - кут руки в площині кадру, його видно прямо (kind=measured);
  front*  - оцінка за висотою зап'ястя: пряма рука довжиною L під кутом a опускає його на L*cos(a);
  elbow*  - те саме для передпліччя відносно ліктя (обидві - kind=estimate, перспективу не враховано).
Довжини беруться з calib_rest і calib_t цього ж учасника.

Точки ті самі, що й у системи, тож це перевірка пози, а НЕ незалежний еталон точності.

Вихід у data/<participant>/<condition>/:
  raw/session.avi     - увесь запис. Саме в raw/, бо replay.py бере всі data/*/*/*.avi
                        і падає на імені без "_r<номер>"; на рівень глибше його glob не заходить
  session_frames.csv  - час і мітки кожного кадру
  meta.json           - умови запису й версії
  <pose>_r<n>.avi, <pose>_r<n>_time.csv  - кліпи
  pose_check.csv, pose_check.jpg         - перевірка поз (jpg перегляньте очима);
                        replay.py переносить ok у стовпець pose_ok
Після всіх учасників - replay.py."""
import argparse, csv, glob, hashlib, json, os, platform, random, re, subprocess, sys, threading, time
from datetime import datetime, timedelta
from importlib import metadata
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # папка software
from movement_tracker import angles
from movement_tracker.paths import ROOT
import replay

POSES = ["calib_rest", "calib_t", "rest", "front45", "front90", "front135",
         "side45", "side90", "side135", "elbow45", "elbow90"]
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
# Другий рядок пояснення: лише на екрані підготовки, де часу читати досить
DETAILS = {"calib_rest": "стійте рівно, плечі розслаблені, дивіться в камеру",
           "rest": "стійте рівно, плечі розслаблені, дивіться в камеру",
           "calib_t": "лікті прямі, кисті не нижче й не вище плечей",
           "front45": "долоні вниз, лікті не згинати; між «вниз» і «вперед»",
           "front90": "лікті прямі, кисті не вище плечей",
           "front135": "лікті прямі; посередині між «вперед» і «вгору»",
           "side45": "лікті прямі, кисті на рівні пупка, не вперед",
           "side90": "лікті прямі, кисті не нижче й не вище плечей",
           "side135": "лікті прямі; посередині між Т-позою і «вгору»",
           "elbow45": "долоні вгору, плечі не рухати; між «вниз» і «таця»",
           "elbow90": "плечі не рухати, передпліччя паралельно підлозі"}
YELLOW, RED, GREEN = (0, 255, 255), (0, 0, 255), (0, 255, 0)
# Коди cv2.waitKey. Enter, Backspace і Esc не залежать від розкладки; к / й - це r / q
# на українській розкладці (Windows віддає їх у cp1251, а & 0xFF лишає молодший байт).
CONTINUE = {ord(" "), 13}
RETRY = {ord("r"), ord("R"), 8, 0xEA, 0xCA}
QUIT = {ord("q"), ord("Q"), 27, 0xE9, 0xC9}
PAUSE = {ord("p"), ord("P"), 0xE7, 0xC7}      # p / з: зупинити відлік --auto


def pose_ua(pose):
    """front90 -> «Вперед 90°»."""
    m = re.fullmatch(r"(front|side|elbow)(\d+)", pose)
    return f"{NAMES_UA[m[1]]} {m[2]}°" if m else NAMES_UA[pose]


def prepare_text(step, plan, word="Поза"):
    """Екран підготовки: яка поза буде і як її зробити."""
    pose = plan[step][0]
    return f"{word} {step + 1}/{len(plan)}: {pose_ua(pose)}\n{HINTS[pose]}\n{DETAILS[pose]}\n"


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


def run_session(read, write, log, plan, transition, hold, show, beep, auto=None):
    """Головний цикл. read() -> (кадр, t_mono, t_wall) або None; show(кадр, текст, колір) -> клавіша.
    Фази: sync (оплеск) -> wait -> [transition -> hold -> wait] для кожної пози.
    У wait запис триває, а програма чекає на клавішу: далі / ще раз / вийти.
    auto - через скільки секунд wait продовжується сам, ніби натиснули Enter (None - лише за клавішею).
    Повертає (момент сигналу, чи пройдено всі пози)."""
    sync_t = None
    step, phase = 0, "sync"               # step - номер пози в plan
    phase_t = None                        # t_mono першого кадру фази
    start = end = None                    # frame_id першого кадру спроби і кадру після hold
    paused = False                        # P: відлік auto зупинено до кінця цього wait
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
            timer = ""                    # рядок із відліком замість звичайних підказок
            if auto is not None and not paused:
                timer = f"Старт через {max(0, auto - (t - phase_t)):.0f} с. P - пауза, "
            if phase == "sync":
                key = show(frame, f"Плесніть у долоні! {left:.0f}", YELLOW)
            elif phase == "transition":
                key = show(frame, f"{name}: {left:.0f}\n{HINTS[plan[step][0]]}", YELLOW)
            elif phase == "hold":
                key = show(frame, f"{name} ТРИМАЙТЕ {left:.0f}\n{HINTS[plan[step][0]]}", RED)
            elif finished:
                if step + 1 == len(plan):
                    text = f"{name} готово ({n})\n{timer and timer.replace('Старт', 'Кінець')}Enter - завершити, R - ще раз"
                else:
                    text = prepare_text(step + 1, plan, "Далі") + (
                        timer + "R - ще раз, Q - вийти" if timer else
                        f"Enter - почати, R - ще раз «{name}», Q - вийти")
                key = show(frame, text, GREEN)
            else:
                key = show(frame, prepare_text(step, plan) + (timer or "Enter - почати, ") + "Q - вийти", YELLOW)

            if key in QUIT:
                break
            if phase == "wait" and key in PAUSE:
                paused = True
            timeout = auto is not None and not paused and phase == "wait" and t - phase_t >= auto
            if phase == "wait" and key not in RETRY and (key in CONTINUE or timeout):
                paused = False
                if finished:
                    if step + 1 == len(plan):
                        break
                    step += 1
                phase, phase_t, start, finished = "transition", None, len(log.rows), False
            elif key in RETRY and (phase in ("transition", "hold") or finished):
                log.invalidate(start, end if finished else None)
                paused = False
                phase, phase_t, start, finished = "transition", None, len(log.rows), False
    finally:
        # q, кінець відео або збій посеред пози: незавершена спроба не придатна для вимірювань
        if not finished and start is not None:
            log.invalidate(start)
    return sync_t, finished and step + 1 == len(plan)


def git_hash():
    """Короткий хеш коміту; "-dirty", якщо є незакомічені зміни (зокрема нові файли)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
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
    path = os.path.join(ROOT, "poppy_calib.json")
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


def no_beep(_t):
    """--no-sound: лише момент, коли на екрані з'являється «Плесніть у долоні!»."""
    return time.perf_counter()


def beep_now(_t):
    """Сигнал в окремому потоці: Beep блокує, а кадри мають читатися без паузи."""
    t = time.perf_counter()
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(1000, 300), daemon=True).start()
    except ImportError:
        print("УВАГА: winsound є лише на Windows, сигналу не буде.")
    return t


def record(a):
    """Крок 1. False - вийшли ще до початку запису."""
    folder = os.path.join("data", a.participant, a.condition)
    video_path = os.path.join(folder, "raw", "session.avi")
    frames_path = os.path.join(folder, "session_frames.csv")
    meta_path = os.path.join(folder, "meta.json")
    for p in (video_path, frames_path, meta_path):
        if os.path.exists(p):
            sys.exit(f"{p} уже існує. Видаліть попередню сесію або вкажіть інший condition.\n"
                     "Щоб лише нарізати або перевірити її, додайте --only split чи --only check.")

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
        show, beep = make_show(cv2.FontFace("sans")), no_beep if a.no_sound else beep_now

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
            key = show(frame, "Enter - старт запису\nпотім плесніть у долоні, коли скаже екран", YELLOW)
            if key in QUIT:
                return False
            if key in CONTINUE:
                break

    plan = make_plan(a.repeats, a.seed)
    meta = {
        "participant": a.participant, "condition": a.condition, "seed": a.seed,
        "repeats": a.repeats, "pose_order": [{"pose": p, "repeat": r} for p, r in plan],
        "hold_s": a.hold, "transition_s": a.transition, "auto_s": a.auto,
        "sync_t_mono": None, "fps_measured": None, "fps_nominal": nominal,
        "frames": None, "completed": False, "dry_run": a.dry_run,
        "sound": not (a.no_sound or a.dry_run),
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
            read, writer.write, log, plan, a.transition, a.hold, show, beep, a.auto)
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
    return True


# ----------------------------------------------------------------------------
# 2. Нарізка на кліпи
# ----------------------------------------------------------------------------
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


def split(a):
    """Крок 2."""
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
        # у кліпі справжній середній FPS, точний час - у _time.csv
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


# ----------------------------------------------------------------------------
# 3. Перевірка поз
# ----------------------------------------------------------------------------
TOL = {"rest": 20, "side": 15, "front": 20, "elbow": 20}   # допуск, градуси
MIN_REACH = 0.6      # side*: довжина руки на кадрі / у Т-позі; менше - рука йде на камеру або зігнута
MAX_BEND = 35        # side*: найбільший згин ліктя на кадрі
MAX_SPREAD = 0.4     # front*: зап'ястя вбік від плеча, у довжинах тулуба
MAX_UPPER = 35       # elbow*: плече має висіти вздовж тіла
MIN_FRAMES = 5
CHECK_FIELDS = ["pose", "repeat", "side", "kind", "target", "angle", "ok", "reason", "frames"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def arm_geometry(xy, person_side):
    """Геометрія руки на кадрі; xy - точки в пікселях. Довжини - у довжинах тулуба."""
    mp_side = {"Left": "Right", "Right": "Left"}[person_side] if angles.SWAP_POSE else person_side
    other = "Right" if mp_side == "Left" else "Left"
    s, e, w = (xy[d[mp_side]] for d in (angles.P_SHOULDER, angles.P_ELBOW, angles.P_WRIST))
    torso = (xy[23] + xy[24]) / 2 - (xy[11] + xy[12]) / 2
    size, down = np.linalg.norm(torso) + 1e-9, unit(torso)
    out = np.array([-down[1], down[0]])
    if np.dot(out, s - xy[angles.P_SHOULDER[other]]) < 0:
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
    # у старих записах окремими кліпами фази немає: там увесь кліп - утримання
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
        mp_side = {"Left": "Right", "Right": "Left"}[side] if angles.SWAP_POSE else side
        need = (11, 12, 23, 24, angles.P_ELBOW[mp_side], angles.P_WRIST[mp_side])
        geo = [arm_geometry(pixels(f), side) for f in frames
               if all(angles.point_ok(f["pose"], i) for i in need)]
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


def check_session(a):
    """Крок 3."""
    folder = os.path.join("data", a.participant, a.condition)
    names = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(folder, "*_r*.avi"))}
    calib = ["calib_rest_r1", "calib_t_r1"]
    if not names.issuperset(calib):
        sys.exit(f"У {folder} немає кліпів calib_rest_r1 і calib_t_r1. Їх треба записати й нарізати (--only split)")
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
        out = csv.DictWriter(f, CHECK_FIELDS)
        out.writeheader(); out.writerows(table)
    cols = 4
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    cv2.imwrite(os.path.join(folder, "pose_check.jpg"),
                np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    print(f"\nПравильно: {len(names) - len(wrong)} з {len(names)}. "
          f"Перевірте очима {os.path.join(folder, 'pose_check.jpg')}")
    if set(wrong) & set(calib):
        print("УВАГА: калібрувальна поза хибна, тож решті оцінок довіряти не можна.")
    lost = {"Left": "ліва", "Right": "права"}
    for side in replay.calibration(folder, a.fps):      # ті самі перевірки, що й під час обробки
        del lost[side]
    if lost:
        print(f"УВАГА: КАЛІБРУВАННЯ НЕ ПРИЙНЯТО ({', '.join(lost.values())} рука): запишіть сесію ще раз.")
    else:
        print("Калібрування прийнято для обох рук.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Запис сесії, нарізка на кліпи й перевірка поз")
    ap.add_argument("participant"); ap.add_argument("condition")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=["auto", "dshow", "msmf"], default="auto")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0, help="порядок поз (той самий seed = той самий порядок)")
    ap.add_argument("--hold", type=float, default=5.0, help="утримання пози, с")
    ap.add_argument("--transition", type=float, default=3.0, help="перехід у позу, с")
    ap.add_argument("--auto", type=float, metavar="СЕКУНДИ",
                    help="починати наступну позу самостійно через стільки секунд, без Enter")
    ap.add_argument("--lux", type=float, help="освітленість на рівні грудей, лк")
    ap.add_argument("--distance-m", type=float)
    ap.add_argument("--camera-height-cm", type=float)
    ap.add_argument("--dry-run", metavar="ВІДЕО", help="кадри з файлу замість камери, без вікна")
    ap.add_argument("--no-sound", action="store_true", help="без звукового сигналу на старті запису")
    ap.add_argument("--only", choices=["record", "split", "check"],
                    help="лише один крок (за замовчуванням усі три поспіль)")
    ap.add_argument("--overwrite", action="store_true", help="split: перезаписати наявні кліпи")
    ap.add_argument("--fps", type=float, default=21.0,
                    help="check: FPS живої програми, як у replay.py (спільний кеш)")
    a = ap.parse_args(argv)
    if a.hold <= 0 or a.transition <= 0 or a.repeats < 1:
        ap.error("--hold і --transition мають бути більші за 0, --repeats - не менше 1")

    if a.auto is not None and a.auto <= 0:
        ap.error("--auto має бути більше за 0")

    if a.only in (None, "record") and not record(a):
        return
    if a.only in (None, "split"):
        split(a)
    if a.only in (None, "check"):
        check_session(a)


if __name__ == "__main__":
    main()
