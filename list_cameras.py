import cv2
BACKENDS = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
found = []
for name, api in BACKENDS.items():
    for idx in range(6):
        cap = cv2.VideoCapture(idx, api)
        if not cap.isOpened():
            cap.release(); continue
        frame = None
        for _ in range(10):
            ok, f = cap.read()
            if ok: frame = f
        cap.release()
        if frame is None:
            print(f"camera {idx}, {name}: opens, no frames"); continue
        h, w = frame.shape[:2]
        if float(frame.std()) < 5:
            print(f"camera {idx}, {name}: {w}x{h}, EMPTY frame")
        else:
            print(f"camera {idx}, {name}: {w}x{h}, PICTURE OK")
            found.append((idx, name, frame))
print()
for idx, name, frame in found:
    print(f"  --camera {idx} --backend {name}")
    cv2.imshow(f"camera {idx} ({name}) - press any key", frame)
    cv2.waitKey(0); cv2.destroyAllWindows()
if not found:
    print("No camera gives a picture. Check the phone app shows live video.")
