#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
voice_commands.py — голосові команди для Poppy (окремий файл для тестування).

Слухає мікрофон, розпізнає короткі українські команди БЕЗ інтернету (Vosk)
і поки що лише друкує їх у термінал. Poppy не чіпає.
Клас VoiceCommands використовує hand_tracker.py з опцією --voice.

Встановлення:
    pip install vosk sounddevice

Модель української мови (~75 МБ) скрипт спробує завантажити сам при першому
запуску. Якщо не вийде — завантажте вручну vosk-model-small-uk-v3-nano.zip з
https://alphacephei.com/vosk/models і розпакуйте, щоб вийшла
папка models/vosk-model-small-uk-v3-nano.

Запуск:
    python -m movement_tracker.voice_commands                 # слухати мікрофон
    python -m movement_tracker.voice_commands --list-devices  # показати мікрофони
    python -m movement_tracker.voice_commands --device 2      # вибрати мікрофон за номером
    python -m movement_tracker.voice_commands --keyboard      # без мікрофона: вводите текст руками
    python -m movement_tracker.voice_commands --lang en       # англійські команди (stop, start, wave...)
    python -m movement_tracker.voice_commands --debug         # також показувати почуте, що не є командою
    python -m movement_tracker.voice_commands --levels        # показувати гучність (перевірка мікрофона)

Вихід: Ctrl+C.
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
import urllib.request
import zipfile

from .paths import MODELS_DIR, model_path as find_model

MODELS = {   # мова -> назва моделі Vosk (завантажується з alphacephei.com/vosk/models)
    "uk": "vosk-model-small-uk-v3-nano",
    "en": "vosk-model-small-en-us-0.15",
}
MODEL_NAME = MODELS["uk"]
SAMPLE_RATE = 16000

# Команда -> фрази, які її викликають. Короткі й несхожі між собою слова
# розпізнаються найнадійніше. Можна додавати свої варіанти.
COMMANDS_UK = {
    "stop":      ["стоп", "стій", "зупинись"],
    "start":     ["старт", "почати", "поїхали"],
    "calibrate": ["калібрування"],
    "home":      ["додому", "на місце"],
    "wave":      ["помахай", "привіт"],
    "arms_up":   ["руки вгору", "вгору", "підняти"],
}
COMMANDS_EN = {
    "stop":      ["stop", "freeze"],
    "start":     ["start", "begin"],
    "calibrate": ["calibrate", "calibration"],
    "home":      ["home"],
    "wave":      ["wave", "hello"],
    "arms_up":   ["arms up", "raise"],
}
# Слова-приманки: не команди, але схожі на них або часті в розмові. Без них Vosk змушений
# підганяти будь-який звук під команду, і «hold on» чи «hmm» стають «home».
DECOYS_EN = ["phone", "whole", "own", "hum", "come", "no", "know", "go", "who", "on", "one", "the",
             "a", "and", "is", "to", "you", "hold", "good", "yes", "what", "this", "that", "it",
             "we", "he", "oh", "okay", "hello there", "stand", "some", "room", "more",
             "reset"]   # reset чувся зі звичайної розмови (25.12), тому він приманка, а не команда
DECOYS = []              # для української поки немає; перемикається в set_language()
COMMANDS = COMMANDS_UK   # активний словник; перемикається в set_language()
COMMAND_UA = {
    "stop": "СТОП — заморозити Poppy",
    "start": "СТАРТ — повторювати рухи",
    "calibrate": "КАЛІБРУВАННЯ",
    "home": "ДОДОМУ — положення за замовчуванням",
    "wave": "ПОМАХАТИ рукою",
    "arms_up": "РУКИ ВГОРУ",
}
BLOCK_SEC = 0.1  # розмір шматка звуку: менше = швидша реакція
MAX_LAG_SEC = 1.5  # якщо розпізнавання відстає більше, старий звук відкидається
STABLE_BLOCKS = 5  # команда має протриматися стільки шматків звуку поспіль (0,5 с), щоб спрацювати
COOLDOWN = 1.5   # с: та сама команда не спрацює двічі поспіль швидше за це


def match_command(text):
    """Повертає назву команди для розпізнаного тексту або None."""
    text = " " + text.lower().strip() + " "
    # спершу довші фрази, щоб "руки вгору" не перехопила коротша
    pairs = sorted(((p, c) for c, ps in COMMANDS.items() for p in ps),
                   key=lambda pc: -len(pc[0]))
    for phrase, cmd in pairs:
        if f" {phrase} " in text:
            return cmd
    return None


def exact_command(text):
    """Команда, лише якщо почуто саме її і нічого більше: «home» - так, «go home» - ні."""
    text = text.lower().strip()
    return next((cmd for cmd, phrases in COMMANDS.items() if text in phrases), None)


def set_language(lang):
    """Перемикає словник команд і модель: 'uk' або 'en'."""
    global COMMANDS, DECOYS, MODEL_NAME
    MODEL_NAME = MODELS[lang]
    COMMANDS = COMMANDS_EN if lang == "en" else COMMANDS_UK
    DECOYS = DECOYS_EN if lang == "en" else []


def ensure_model(path):
    """Перевіряє, що модель є; якщо ні — пробує завантажити."""
    if os.path.isdir(path):
        return path
    name = os.path.basename(path.rstrip("/\\"))
    url = f"https://alphacephei.com/vosk/models/{name}.zip"
    zip_path = path + ".zip"
    print(f"Моделі немає. Завантажую {url} ...")
    try:
        os.makedirs(MODELS_DIR, exist_ok=True)
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(MODELS_DIR)
        os.remove(zip_path)
    except Exception as e:
        sys.exit(f"Не вдалося завантажити модель ({e}).\n"
                 f"Завантажте {name}.zip вручну з https://alphacephei.com/vosk/models\n"
                 f"і розпакуйте в {MODELS_DIR}")
    if not os.path.isdir(path):
        sys.exit(f"Після розпакування немає папки {path}. Перевірте назву папки моделі.")
    return path


def make_word_checker(model, model_path):
    """
    Повертає функцію known(word) -> True/False/None (None = перевірити не вдалося).
    Різні версії Vosk дають різні способи, тож пробуємо по черзі.
    """
    if hasattr(model, "find_word"):
        return lambda w: model.find_word(w) >= 0
    try:
        import vosk
        lib, handle = getattr(vosk, "_c", None), getattr(model, "_handle", None)
        if lib is not None and handle is not None:
            return lambda w: lib.vosk_model_find_word(handle, w.encode("utf-8")) >= 0
    except Exception:
        pass
    for rel in ("graph/words.txt", "words.txt", "graph/lang/words.txt"):
        path = os.path.join(model_path, rel)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                words = {line.split()[0] for line in f if line.strip()}
            return lambda w: w in words
    return lambda w: None


class VoiceCommands:
    """
    Слухає мікрофон в окремому потоці й кладе команди в чергу.
    Головна програма не блокується: вона просто раз на кадр викликає poll().

        vc = VoiceCommands()
        vc.start()
        ...
        cmd = vc.poll()      # "stop" / "start" / ... або None
        vc.stop()
    """

    def __init__(self, model_path=None, device=None, debug=False, levels=False):
        self.model_path = model_path or find_model(MODEL_NAME)
        self.device = device
        self.debug = debug          # друкувати почуті слова
        self.levels = levels        # друкувати гучність (діагностика мікрофона)
        self.commands = queue.Queue()
        self._audio = queue.Queue()
        self._running = False
        self._last = {}            # команда -> час останнього спрацювання
        self._partial, self._stable = "", 0   # проміжний текст і скільки шматків він тримається
        self.last_heard = ""       # які саме слова почуто для останньої команди

    def start(self):
        import sounddevice as sd
        from vosk import KaldiRecognizer, Model, SetLogLevel
        SetLogLevel(-1)            # прибрати технічні повідомлення Vosk
        model_dir = ensure_model(self.model_path)
        model = Model(model_dir)
        # Відкриваємо мікрофон: спершу на 16 кГц, якщо не вийде — на його рідній частоті
        # (Vosk сам перерахує звук під модель)
        self._stream, rate = None, SAMPLE_RATE
        native = None
        try:
            native = int(sd.query_devices(self.device, "input")["default_samplerate"])
        except Exception as e:
            sys.exit(f"Мікрофон {self.device} не знайдено або це не вхідний пристрій ({e}).\n"
                     "Подивіться список: python -m movement_tracker.voice_commands --list-devices")
        last_err = None
        for rate in (SAMPLE_RATE, native):
            try:
                self._stream = sd.RawInputStream(samplerate=rate, blocksize=int(rate * BLOCK_SEC),
                                                 device=self.device, dtype="int16", channels=1,
                                                 callback=self._on_audio)
                break
            except Exception as e:
                last_err = e
        if self._stream is None:
            sys.exit(f"Не вдалося відкрити мікрофон {self.device}: {last_err}\n"
                     "Спробуйте інший номер з --list-devices. Найнадійніше працюють пристрої "
                     "з позначкою MME (номери 0–3 у вашому списку).")
        # Обмежений словник: Vosk шукає лише наші фрази -> менше помилок.
        # Слова, яких модель не знає, Vosk мовчки ігнорує — тож перевіряємо їх заздалегідь.
        known = make_word_checker(model, model_dir)
        phrases, missing, unchecked = [], [], False
        for p in sorted({p for ps in COMMANDS.values() for p in ps}):
            checks = {w: known(w) for w in p.split()}
            if any(v is None for v in checks.values()):
                unchecked = True
            unknown = [w for w, ok in checks.items() if ok is False]
            if unknown:
                missing.append(f"«{p}» (немає слова: {', '.join(unknown)})")
            else:
                phrases.append(p)
        if unchecked:
            print("(Не вдалося перевірити словник моделі в цій версії Vosk — пропускаю перевірку.)")
        if missing:
            print("Модель НЕ знає цих фраз, вони не спрацюють:\n  " + "\n  ".join(missing))
            print("Замініть їх у словнику COMMANDS на інші слова.\n")
        phrases += [p for p in DECOYS if all(known(w) is not False for w in p.split())]
        phrases.append("[unk]")
        self._rec = KaldiRecognizer(model, rate, json.dumps(phrases, ensure_ascii=False))
        print(f"Мікрофон: {sd.query_devices(self.device, 'input')['name']}, {rate} Гц")
        self._running = True
        self._stream.start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _on_audio(self, data, frames, time_info, status):
        self._audio.put(bytes(data))

    def _loop(self):
        last_level_t = 0.0
        got_audio = False
        while self._running:
            try:
                data = self._audio.get(timeout=0.5)
            except queue.Empty:
                if self.levels and not got_audio:
                    print("  (звук не надходить з мікрофона)")
                continue
            got_audio = True
            # Розпізнавання не встигає -> черга росте -> затримка росте.
            # Відкидаємо застарілий звук і слухаємо з нуля.
            backlog = self._audio.qsize() * BLOCK_SEC
            if backlog > MAX_LAG_SEC:
                dropped = 0
                while not self._audio.empty():
                    self._audio.get_nowait(); dropped += 1
                self._rec.Reset()
                self._partial, self._stable = "", 0
                if self.levels:
                    print(f"  (не встигаю: відкинуто {dropped * BLOCK_SEC:.1f} с звуку)")
                continue
            if self.levels and time.time() - last_level_t > 0.5:
                # гучність: середнє значення сигналу 0..32767
                samples = memoryview(data).cast("h")
                level = sum(abs(x) for x in samples[::8]) / max(1, len(samples) // 8)
                bar = "#" * int(min(40, level / 50))
                print(f"  гучність {level:6.0f} |{bar}")
                last_level_t = time.time()
            self.recognize(data)

    def recognize(self, data):
        """Один шматок звуку. Команда спрацьовує, якщо почуто лише її і текст не змінюється
        STABLE_BLOCKS шматків поспіль (або фразу закінчено): початок чужого слова часто
        на мить схожий на команду."""
        if self._rec.AcceptWaveform(data):
            # Модель іноді віддає порожній підсумок, хоча проміжний результат був
            # правильний, - тоді беремо останній проміжний
            text = json.loads(self._rec.Result()).get("text", "").strip() or self._partial
            self._partial, self._stable = "", 0
            if exact_command(text):
                self.feed_text(text)
            elif self.debug and text:
                print(f"  (почув «{text}» - не команда)")
            return
        partial = json.loads(self._rec.PartialResult()).get("partial", "").strip()
        if not partial:
            return
        self._stable = self._stable + 1 if partial == self._partial else 1
        self._partial = partial
        if self._stable >= STABLE_BLOCKS and exact_command(partial):
            self.feed_text(partial)
            self._rec.Reset()          # слухаємо з нуля
            self._partial, self._stable = "", 0

    def feed_text(self, text):
        """Обробити готовий текст (з мікрофона або введений з клавіатури)."""
        cmd = match_command(text)
        if cmd is None:
            return
        now = time.time()
        if now - self._last.get(cmd, 0) < COOLDOWN:
            return
        self._last[cmd] = now
        self.last_heard = text.strip()
        self.commands.put(cmd)

    def poll(self):
        """Повертає наступну команду або None. Не чекає."""
        try:
            return self.commands.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self._running = False
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description="Тест голосових команд для Poppy")
    ap.add_argument("--device", type=int, default=None, help="номер мікрофона")
    ap.add_argument("--list-devices", action="store_true", help="показати мікрофони")
    ap.add_argument("--keyboard", action="store_true",
                    help="без мікрофона: вводити фрази з клавіатури")
    ap.add_argument("--debug", action="store_true",
                    help="також друкувати почуті слова, що не є командами")
    ap.add_argument("--levels", action="store_true",
                    help="друкувати гучність мікрофона (перевірка мікрофона)")
    ap.add_argument("--model", default=None, help="шлях до папки моделі Vosk")
    ap.add_argument("--lang", choices=["uk", "en"], default="uk",
                    help="мова команд: uk (українська) або en (англійська)")
    args = ap.parse_args()
    set_language(args.lang)

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    print("Команди:")
    for cmd, phrases in COMMANDS.items():
        print(f"  {' / '.join(phrases):32s} -> {COMMAND_UA[cmd]}")
    print()

    vc = VoiceCommands(model_path=args.model, device=args.device,
                       debug=args.debug, levels=args.levels)

    if args.keyboard:
        print("Режим клавіатури: введіть фразу й натисніть Enter (Ctrl+C — вихід).")
        try:
            while True:
                vc.feed_text(input("> "))
                cmd = vc.poll()
                print(f">>> {COMMAND_UA[cmd]}" if cmd else "    (не команда)")
        except (KeyboardInterrupt, EOFError):
            print("\nЗавершено.")
        return

    vc.start()
    print("Слухаю... скажіть команду (Ctrl+C — вихід).")
    try:
        while True:
            cmd = vc.poll()
            if cmd:
                print(f"[{time.strftime('%H:%M:%S')}] >>> {COMMAND_UA[cmd]}"
                      f"   (почув «{vc.last_heard}»)")
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        vc.stop()
        print("\nЗавершено.")


if __name__ == "__main__":
    main()
