# -*- coding: utf-8 -*-
"""
record_sim.py — відео сцени CoppeliaSim, поки працює hand_tracker.py (лише Windows).

Знімає саме вікно симулятора, а не екран: його можна перекрити іншим вікном, але не згортати.

    # запустити програму й писати відео, доки її не закриють (після -- її звичайні параметри)
    python tools/record_sim.py -- hand_tracker.py --camera 0 --backend msmf
    # лише симулятор, 20 секунд (без --seconds - до Ctrl+C)
    python tools/record_sim.py --seconds 20

Відео: data/sim/<дата_час>.mp4 (папка data не потрапляє в git).
"""
import argparse
import ctypes
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TITLE = "CoppeliaSim"
PTR = ctypes.c_void_p
user32, gdi32 = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
for fn, res, args in (
        (user32.GetDC, PTR, [PTR]), (user32.ReleaseDC, ctypes.c_int, [PTR, PTR]),
        (user32.GetWindowTextW, ctypes.c_int, [PTR, ctypes.c_wchar_p, ctypes.c_int]),
        (user32.GetClassNameW, ctypes.c_int, [PTR, ctypes.c_wchar_p, ctypes.c_int]),
        (user32.IsWindowVisible, wintypes.BOOL, [PTR]), (user32.IsIconic, wintypes.BOOL, [PTR]),
        (user32.IsWindow, wintypes.BOOL, [PTR]), (user32.GetClientRect, wintypes.BOOL, [PTR, PTR]),
        (user32.PrintWindow, wintypes.BOOL, [PTR, PTR, wintypes.UINT]),
        (gdi32.CreateCompatibleDC, PTR, [PTR]), (gdi32.DeleteDC, wintypes.BOOL, [PTR]),
        (gdi32.CreateCompatibleBitmap, PTR, [PTR, ctypes.c_int, ctypes.c_int]),
        (gdi32.SelectObject, PTR, [PTR, PTR]), (gdi32.DeleteObject, wintypes.BOOL, [PTR]),
        (gdi32.GetDIBits, ctypes.c_int, [PTR, PTR, wintypes.UINT, wintypes.UINT, PTR, PTR, wintypes.UINT])):
    fn.restype, fn.argtypes = res, args


def find_window():
    """Головне вікно CoppeliaSim (не чорна консоль поруч) або None."""
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, PTR, wintypes.LPARAM)
    def visit(hwnd, _):
        text, cls = ctypes.create_unicode_buffer(300), ctypes.create_unicode_buffer(100)
        user32.GetWindowTextW(hwnd, text, 300)
        user32.GetClassNameW(hwnd, cls, 100)
        if text.value.startswith(TITLE) and cls.value.startswith("Qt") and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    return found[0] if found else None


def grab(hwnd):
    """Кадр вікна (BGR) або None, якщо вікно згорнуте чи закрите."""
    rect = wintypes.RECT()
    if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd) or not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w, h = rect.right, rect.bottom
    if not w or not h:
        return None
    screen = user32.GetDC(None)
    dc = gdi32.CreateCompatibleDC(screen)
    bmp = gdi32.CreateCompatibleBitmap(screen, w, h)
    old = gdi32.SelectObject(dc, bmp)
    try:
        ok = user32.PrintWindow(hwnd, dc, 3)            # лише вміст вікна, разом з OpenGL
        gdi32.SelectObject(dc, old)
        header = np.zeros(40, np.uint8)
        header.view(np.int32)[:4] = [40, w, -h, 1 | (32 << 16)]
        img = np.empty((h, w, 4), np.uint8)
        lines = gdi32.GetDIBits(dc, bmp, 0, h, img.ctypes.data, header.ctypes.data, 0)
        return img[:, :, :3] if ok and lines == h else None
    finally:
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(dc)
        user32.ReleaseDC(None, screen)


def crop(img, part):
    """Вирізає сцену: part = ліво, верх, право, низ у частках вікна."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(p * s) for p, s in zip(part, (w, h, w, h)))
    return img[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser(description="Відео сцени CoppeliaSim паралельно з програмою")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--height", type=int, default=720, help="висота відео")
    ap.add_argument("--seconds", type=float, default=None, help="скільки писати (без програми)")
    ap.add_argument("--crop", type=float, nargs=4, default=(0.425, 0.17, 1.0, 0.93),
                    metavar=("ЛІВО", "ВЕРХ", "ПРАВО", "НИЗ"),
                    help="частина вікна зі сценою, у частках; 0 0 1 1 - усе вікно")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("command", nargs="*", help="після --: програма з параметрами")
    a = ap.parse_args()

    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    hwnd = find_window()
    first = grab(hwnd) if hwnd else None
    if first is None:
        sys.exit("Не бачу вікна CoppeliaSim: відкрийте сцену й не згортайте вікно.")
    view = crop(first, a.crop)
    size = (round(view.shape[1] * a.height / view.shape[0]) // 2 * 2, a.height // 2 * 2)
    out = a.out or ROOT / "data" / "sim" / time.strftime("%Y-%m-%d_%H-%M-%S.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, size)
    if not video.isOpened():
        sys.exit(f"Не вдалося створити {out}")

    child = subprocess.Popen([sys.executable, *a.command], cwd=ROOT) if a.command else None
    t0, written, shots, lost = time.perf_counter(), 0, 0, 0
    frame = cv2.resize(view, size, interpolation=cv2.INTER_AREA)
    try:
        while (child is None or child.poll() is None) and \
                (a.seconds is None or time.perf_counter() - t0 < a.seconds):
            img = grab(hwnd)
            if img is None:
                lost += 1                # згорнуте: повторюємо останній кадр
            else:
                frame = cv2.resize(crop(img, a.crop), size, interpolation=cv2.INTER_AREA)
                shots += 1
            # скільки кадрів уже мало бути: так тривалість відео збігається зі справжньою
            due = int((time.perf_counter() - t0) * a.fps) + 1
            for _ in range(due - written):
                video.write(frame)
            written = max(written, due)
            time.sleep(max(0.001, t0 + written / a.fps - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        video.release()
        sec = time.perf_counter() - t0
        print(f"Відео: {out} ({sec:.0f} с, знято {shots / max(sec, 1e-6):.1f} кадрів/с"
              + (f", {lost} разів вікно було згорнуте" if lost else "") + ")")
        code = child.wait() if child else 0
    sys.exit(code)


if __name__ == "__main__":
    main()
