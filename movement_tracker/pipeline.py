# -*- coding: utf-8 -*-
"""Камера й моделі у своїх потоках, щоб вікно й Poppy їх не чекали.

потік камери -> найновіший кадр -> потік моделі -> найновіший результат -> головний потік (Poppy, вікно).
Застарілий кадр замінюється новим, а не стає в чергу: так затримка не накопичується."""
import threading
import time
from typing import NamedTuple

import cv2
import numpy as np


class Result(NamedTuple):
    t: float               # коли кадр отримано з камери
    frame: np.ndarray
    data: object           # що повернула process(frame)


class _Slot:
    """Місце для одного, найновішого значення."""

    def __init__(self):
        self._cond = threading.Condition()
        self._value = None
        self._closed = False

    def put(self, value):
        with self._cond:
            self._value = value
            self._cond.notify_all()

    def close(self):
        """Нових значень не буде; останнє ще можна забрати."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def take(self, timeout=None):
        """Забирає значення; None - його немає (вийшов час або місце закрите)."""
        with self._cond:
            self._cond.wait_for(lambda: self._value is not None or self._closed, timeout)
            value, self._value = self._value, None
            return value

    @property
    def finished(self):
        with self._cond:
            return self._closed and self._value is None


class Pipeline:
    """process(frame) викликається в потоці моделі. Після start() камеру читає лише цей клас."""

    def __init__(self, cap, process, mirror=True):
        self._cap, self._process, self._mirror = cap, process, mirror
        self._frames, self._results = _Slot(), _Slot()
        self._stop = threading.Event()
        self._error = None
        self._threads = [threading.Thread(target=self._run, args=args, daemon=True, name=name)
                         for name, args in (("camera", (self._read, self._frames)),
                                            ("model", (self._detect, self._results)))]

    def start(self):
        for th in self._threads:
            th.start()

    def _run(self, work, out):
        try:
            work()
        except Exception as e:      # покажемо в головному потоці, див. get()
            self._error = e
        finally:
            out.close()

    def _read(self):
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                return
            self._frames.put((time.time(), frame))

    def _detect(self):
        while not self._stop.is_set():
            item = self._frames.take()
            if item is None:        # камера закінчилась
                return
            t, frame = item
            if self._mirror:
                frame = cv2.flip(frame, 1)   # як у дзеркалі — зручніше керувати
            self._results.put(Result(t, frame, self._process(frame)))

    def get(self, timeout):
        """Найновіший результат або None, якщо за timeout секунд його не було."""
        result = self._results.take(timeout)
        if result is None and self._error is not None:
            raise self._error
        return result

    @property
    def finished(self):
        """Камера більше не дає кадрів, і всі результати забрано."""
        return self._results.finished

    def stop(self, timeout=3.0):
        """Зупиняє потоки. False - якийсь завис: тоді камеру й моделі закривати не можна."""
        self._stop.set()
        self._frames.close()
        for th in self._threads:
            if th.ident is not None:
                th.join(timeout)
        return not any(th.is_alive() for th in self._threads)
