#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Запис команд у WAV. Запуск: python tools/record_voice.py p1 laptop --device 3 --lang en"""
import argparse, os, random, sys, time, wave
import sounddevice as sd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # папка software
from movement_tracker import voice_commands as vc

ap = argparse.ArgumentParser()
ap.add_argument("person"); ap.add_argument("mic")
ap.add_argument("--device", type=int); ap.add_argument("--lang", choices=["uk", "en"], default="en")
ap.add_argument("--repeats", type=int, default=20)
a = ap.parse_args()
vc.set_language(a.lang)
folder = os.path.join("voice", a.person, a.mic, a.lang)
os.makedirs(folder, exist_ok=True)
rate, seconds = 16000, 3.0
items = [(c, i) for c in vc.COMMANDS for i in range(1, a.repeats + 1)]
random.seed(1); random.shuffle(items)          # випадковий порядок команд
for n, (cmd, i) in enumerate(items, 1):
    path = os.path.join(folder, f"{cmd}_{i:02d}.wav")
    if os.path.exists(path):
        continue
    input(f"{n}/{len(items)}  Enter, потім скажіть: «{vc.COMMANDS[cmd][0]}»")
    audio = sd.rec(int(rate * seconds), samplerate=rate, channels=1, dtype="int16",
                   device=a.device)
    sd.wait()
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(audio.tobytes())
