# -*- coding: utf-8 -*-
"""Запуск усіх тестів з папки software: python -m unittest discover -s tests -t ."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENT = os.path.join(ROOT, "experiment")
for folder in (ROOT, EXPERIMENT):        # тести імпортують session, replay... за коротким ім'ям
    if folder not in sys.path:
        sys.path.insert(0, folder)
