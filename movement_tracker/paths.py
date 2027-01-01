# -*- coding: utf-8 -*-
"""Де лежать файли програми."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # папка software
MODELS_DIR = os.path.join(ROOT, "models")


def model_path(name):
    """Модель у models/ або, як раніше, просто в software; якщо її немає - куди завантажити."""
    old = os.path.join(ROOT, name)
    new = os.path.join(MODELS_DIR, name)
    return old if os.path.exists(old) and not os.path.exists(new) else new
