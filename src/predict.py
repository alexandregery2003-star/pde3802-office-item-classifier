"""
Office-item recogniser: ONE item at a time, from image file(s) or a live camera.

Two kinds of model are supported (the script detects which one you give it):

  * DETECTION model (yolov8n.pt-style, trained on your boxes)
        -> a box FOLLOWS the item around the camera view, labelled with class + confidence.
  * CLASSIFICATION model (yolov8n-cls.pt-style, trained on cropped items)
        -> a fixed guide box in the centre; place the item inside it.

Best of both: pass a detector with --model (finds/tracks the item) and a classifier with
--classifier (names it from the cropped item).

Examples
--------
  python predict.py                                                  # interactive menu
  python predict.py --model det.pt --source camera                   # box tracks the item
  python predict.py --model det.pt --classifier cls.pt --source camera
  python predict.py --model cls.pt --source camera                   # fixed guide box
  python predict.py --model det.pt --source camera --windowed        # small window instead of fullscreen
  python predict.py --model det.pt --source photo.jpg --show
  python predict.py --model cls.pt --source test_images/ --csv results.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GREEN, RED, WHITE, BLACK, GRAY = (0, 200, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0), (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX
WINDOW_NAME = "Office item recogniser"


# --------------------------------------------------------------------------- #
# Loading models
# --------------------------------------------------------------------------- #
def find_latest_weights():
    """Return the most recently trained best.pt under ./runs, or None."""
    found = sorted(Path("runs").glob("**/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    return str(found[-1]) if found else None


def load_model(weights):
    """Load a YOLO model. A bare official name (yolov8n-cls.pt) is auto-downloaded by Ultralytics."""
    is_bare_name = Path(weights).name == weights
    if not is_bare_name and not Path(weights).exists():
        sys.exit(f"Model file not found: {weights}\nCheck the path (use forward slashes).")
    try:
        return YOLO(weights)
    except Exception as e:
        sys.exit(f"Could not load model '{weights}': {e}")


# --------------------------------------------------------------------------- #
# Prediction pipeline
# --------------------------------------------------------------------------- #
def crop_with_pad(frame, box, pad=0.10):
    """Crop a box (x1,y1,x2,y2) out of the frame with a little context; None if too small."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1, x2, y2 = int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(w, x2 + px)), int(min(h, y2 + py))
    return frame[y1:y2, x1:x2] if (x2 - x1) >= 8 and (y2 - y1) >= 8 else None


class Pipeline:
    """Wraps the detector and/or classifier behind one predict() call."""

    def __init__(self, model, classifier, args):
        self.model, self.classifier, self.args = model, classifier, args
        self.is_det = getattr(model, "task", "classify") != "classify"
        # input sizes: 640 suits detectors, 224 suits classifiers
        self.size = args.imgsz or (640 if self.is_det else 224)

    @staticmethod
    def _classify(model, img, size):
        """Top-3 (class, confidence) from a classification model."""
        r = model.predict(img, imgsz=size, verbose=False)[0]
        if r.probs is None:
            return []
        ids, confs = r.probs.top5[:3], r.probs.top5conf.tolist()[:3]
        return [(r.names[int(i)], float(c)) for i, c in zip(ids, confs)]

    def _detect(self, frame):
        """All detected boxes as (class, confidence, (x1,y1,x2,y2)), best first."""
        r = self.model.predict(frame, imgsz=self.size, conf=self.args.det_conf, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        out = [(r.names[int(c)], float(s), tuple(b))
               for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        return sorted(out, key=lambda d: -d[1])[:10]

    def predict(self, frame):
        """Return (top3_predictions, best_box_or_None, other_detections)."""
        if not self.is_det:
            return self._classify(self.model, frame, self.size), None, []

        dets = self._detect(frame)
        if not dets:
            return [], None, []
        box = dets[0][2]                                  # one item at a time: the most confident box
        preds = [(n, c) for n, c, _ in dets[:3]]
        if self.classifier is not None:                   # optional second stage: name the cropped item
            crop = crop_with_pad(frame, box)
            if crop is not None:
                second = self._classify(self.classifier, crop, self.args.cls_imgsz)
                preds = second or preds
        return preds, box, dets[1:]


def final_label(preds, min_conf):
    """Return (label, confidence); label is 'unknown' if confidence is too low."""
    if not preds:
        return "unknown", 0.0
    name, conf = preds[0]
    return ("unknown", conf) if conf < min_conf else (name, conf)


class BoxSmoother:
    """Makes the tracking box glide instead of jitter, and survive a few missed frames."""

    def __init__(self, alpha=0.6, max_missed=5):
        self.alpha, self.max_missed = alpha, max_missed
        self.box, self.missed = None, 0

    @staticmethod
    def iou(a, b):
        ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def update(self, new):
        """Feed the newest detection box (or None). Returns the smoothed box (or None)."""
        if new is None:
            self.missed += 1
            if self.missed > self.max_missed:
                self.box = None                            # item really gone
            return self.box
        self.missed = 0
        if self.box is not None and self.iou(self.box, new) > 0.2:   # same item: blend old and new
            self.box = tuple(self.alpha * n + (1 - self.alpha) * o for n, o in zip(new, self.box))
        else:                                              # new item: jump straight to it
            self.box = tuple(float(v) for v in new)
        return self.box


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def draw_text(img, text, org, scale=0.7, color=WHITE, thick=2):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, FONT, scale, BLACK, thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_box(img, box, text, color, thick=3):
    """Rectangle around an item with its label just above it (inside if at the very top)."""
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    ty = y1 - 8 if y1 > 30 else y1 + 24
    draw_text(img, text, (max(x1, 2), ty), 0.6, color, 2)


def draw_result(img, preds, label, conf, min_conf):
    """Headline result plus top-3 confidence bars at the bottom-left."""
    draw_text(img, f"{label}  {conf:.0%}", (12, 36), 1.0, GREEN if label != "unknown" else RED, 2)
    h = img.shape[0]
    panel_h = 24 * max(len(preds), 1) + 12
    overlay = img.copy()
    cv2.rectangle(overlay, (8, h - panel_h - 8), (300, h - 8), BLACK, -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, (name, c) in enumerate(preds):
        y = h - panel_h + 16 + i * 24
        cv2.rectangle(img, (130, y - 12), (130 + int(160 * c), y + 2), GREEN if c >= min_conf else GRAY, -1)
        draw_text(img, name[:12], (14, y), 0.5, WHITE, 1)
        draw_text(img, f"{c:.0%}", (136, y), 0.45, WHITE, 1)
    return img


# --------------------------------------------------------------------------- #
# Image mode
# --------------------------------------------------------------------------- #
def collect_images(sources):
    """Expand files/folders into a list of image paths."""
    files = []
    for s in sources:
        p = Path(s)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXTS)
        elif p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
        else:
            print(f"Warning: skipping '{s}' (not an image file or folder)", file=sys.stderr)
    return files


def run_images(pipe, files, args, show=False):
    """Classify each image, print the result, optionally show it and save a CSV."""
    if not files:
        sys.exit("No images found. Check the path and file type (jpg, png, bmp, webp).")

    rows = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"{f}: could not read image", file=sys.stderr)
            continue
        preds, box, _ = pipe.predict(img)
        label, conf = final_label(preds, args.min_conf)
        top3 = ", ".join(f"{n} {c:.2f}" for n, c in preds)
        print(f"{f}: {label} ({conf:.2f})" + (f"  |  top3: {top3}" if preds else "  |  nothing detected"))
        rows.append([str(f), label, f"{conf:.4f}", top3])

        if show:
            view = img.copy()
            if box is not None:
                draw_box(view, box, f"{label} {conf:.0%}", GREEN if label != "unknown" else RED)
            draw_result(view, preds, label, conf, args.min_conf)
            scale = 900 / max(view.shape[:2])               # fit large photos on screen
            if scale < 1:
                view = cv2.resize(view, None, fx=scale, fy=scale)
            cv2.imshow("Prediction  (any key = next, q = quit)", view)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "prediction", "confidence", "top3"])
            w.writerows(rows)
        print(f"Saved results to {args.csv}")


# --------------------------------------------------------------------------- #
# Camera mode
# --------------------------------------------------------------------------- #
def center_square(frame, roi):
    """Centre square of the frame (side = roi * short side) and its corner coordinates."""
    h, w = frame.shape[:2]
    side = int(min(h, w) * roi)
    x0, y0 = (w - side) // 2, (h - side) // 2
    return frame[y0:y0 + side, x0:x0 + side], (x0, y0, x0 + side, y0 + side)


def set_fullscreen(win, on):
    """Switch an OpenCV window between fullscreen and a normal resizable window."""
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)


def fit_to_window(img, win):
    """Scale the picture to fill the window WITHOUT stretching it; black bars fill any leftover space."""
    try:
        _, _, ww, wh = cv2.getWindowImageRect(win)
    except Exception:
        return img
    if ww < 50 or wh < 50:                      # window size unknown (e.g. just created)
        return img
    h, w = img.shape[:2]
    scale = min(ww / w, wh / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    canvas = np.zeros((wh, ww, 3), np.uint8)
    y0, x0 = (wh - nh) // 2, (ww - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas


def run_camera(pipe, args):
    """Live loop. Detector: a box tracks the item. Classifier only: fixed centre guide box."""
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Try --camera 1, close other apps "
                 "using the webcam (Zoom/Teams), and check camera permissions.")

    # Ask for a sharper picture so fullscreen does not look blurry (the camera uses the closest size it supports)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    fullscreen = not args.windowed
    if fullscreen:
        set_fullscreen(WINDOW_NAME, True)
    print("Camera running. Keys: [q]/[Esc] quit  [f] fullscreen on/off  [s] save snapshot  [space] freeze  [h] help")
    smoother = BoxSmoother(args.smooth)
    preds, others, guide = [], [], None
    frame_no, prev, paused, show_help, shown = 0, time.time(), False, True, None

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read a frame from the camera.", file=sys.stderr)
                break

            run_now = frame_no % args.every == 0
            if pipe.is_det:                                   # ---- tracking mode ----
                if run_now:
                    new_preds, box, others = pipe.predict(frame)
                    smoother.update(box)
                    if new_preds or smoother.box is None:     # keep the old label while briefly lost
                        preds = new_preds
            else:                                             # ---- guide-box mode ----
                crop, guide = center_square(frame, args.roi)
                if run_now:
                    preds, _, _ = pipe.predict(crop)
            frame_no += 1

            label, conf = final_label(preds, args.min_conf)
            color = GREEN if label != "unknown" else RED
            shown = frame.copy()

            if pipe.is_det:
                if smoother.box is not None:
                    if args.all_boxes:
                        for n, c, b in others:
                            draw_box(shown, b, f"{n} {c:.0%}", GRAY, 1)
                    draw_box(shown, smoother.box, f"{label} {conf:.0%}", color, 3)
                    draw_result(shown, preds, label, conf, args.min_conf)
                else:
                    draw_text(shown, "Looking for an item...", (12, 36), 0.9, GRAY)
            else:
                x0, y0, x1, y1 = guide
                cv2.rectangle(shown, (x0, y0), (x1, y1), color, 2)
                draw_result(shown, preds, label, conf, args.min_conf)

            now = time.time()
            draw_text(shown, f"{1 / max(now - prev, 1e-6):.0f} FPS", (shown.shape[1] - 95, 28), 0.6)
            prev = now
            if show_help:
                tip = "The box follows the item" if pipe.is_det else "Place ONE item inside the box"
                draw_text(shown, f"{tip}   [q] quit  [f] fullscreen  [s] save  [space] freeze  [h] hide help", (12, 62), 0.5)

        view = shown
        if paused and shown is not None:
            view = shown.copy()
            draw_text(view, "FROZEN - press space to resume", (12, 90), 0.6, (0, 215, 255))
        cv2.imshow(WINDOW_NAME, fit_to_window(view, WINDOW_NAME))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):                      # q or Esc
            break
        elif key == ord("f"):
            fullscreen = not fullscreen
            set_fullscreen(WINDOW_NAME, fullscreen)
        elif key == ord(" "):
            paused = not paused
        elif key == ord("h"):
            show_help = not show_help
        elif key == ord("s") and shown is not None:
            out = f"capture_{int(time.time())}.jpg"
            cv2.imwrite(out, shown)
            print(f"Saved {out}: {final_label(preds, args.min_conf)}")

    cap.release()
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
# Interactive menu (used when --source is not given)
# --------------------------------------------------------------------------- #
def pick_files():
    """Open a file-picker window; fall back to typing a path if no GUI is available."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        paths = filedialog.askopenfilenames(
            title="Choose image(s)", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        root.destroy()
        return list(paths)
    except Exception:
        return input("Path to an image or folder: ").strip().strip('"').split()


def interactive(pipe, args):
    print("\nOffice item recogniser\n  1) Choose image file(s)\n  2) Live camera\n  3) Quit")
    choice = input("Select 1-3: ").strip()
    if choice == "1":
        paths = pick_files()
        if paths:
            run_images(pipe, collect_images(paths), args, show=True)
    elif choice == "2":
        run_camera(pipe, args)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Office item recogniser (image file(s) or camera)")
    ap.add_argument("--model", default=None,
                    help="detection model (box tracks the item) or classification model "
                         "(default: newest runs/**/best.pt)")
    ap.add_argument("--classifier", default=None,
                    help="optional classification model that names the item the detector found")
    ap.add_argument("--source", nargs="+", default=None,
                    help="image file(s), a folder, or 'camera'. Omit for an interactive menu")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--imgsz", type=int, default=None, help="input size (default 640 detector / 224 classifier)")
    ap.add_argument("--cls-imgsz", type=int, default=224, help="input size of --classifier (default 224)")
    ap.add_argument("--min-conf", type=float, default=0.5,
                    help="below this confidence the label is 'unknown' (default 0.5)")
    ap.add_argument("--det-conf", type=float, default=0.25,
                    help="detector: ignore boxes below this confidence (default 0.25)")
    ap.add_argument("--smooth", type=float, default=0.6,
                    help="tracking box smoothing: 1.0 = no smoothing, lower = smoother (default 0.6)")
    ap.add_argument("--all-boxes", action="store_true", help="camera + detector: also outline the other detected items")
    ap.add_argument("--roi", type=float, default=0.7,
                    help="classifier-only camera: guide box size as a fraction of the frame's short side")
    ap.add_argument("--every", type=int, default=1, help="camera: run the model every N frames (raise on slow CPUs)")
    ap.add_argument("--windowed", action="store_true", help="camera: start in a normal window instead of fullscreen")
    ap.add_argument("--width", type=int, default=1280, help="camera: requested picture width (default 1280)")
    ap.add_argument("--height", type=int, default=720, help="camera: requested picture height (default 720)")
    ap.add_argument("--csv", default=None, help="image mode: save results to this CSV file")
    ap.add_argument("--show", action="store_true", help="image mode: display each image with its prediction")
    args = ap.parse_args()

    weights = args.model or find_latest_weights()
    if not weights:
        sys.exit("No model found. Train first, or pass --model path/to/best.pt")
    print(f"Loading model: {weights}")
    model = load_model(weights)

    classifier = None
    if args.classifier:
        print(f"Loading classifier: {args.classifier}")
        classifier = load_model(args.classifier)
    pipe = Pipeline(model, classifier, args)
    if classifier is not None and not pipe.is_det:
        print("Note: --classifier is only used together with a detection --model; ignoring it.")
        pipe.classifier = None

    if args.source is None:
        interactive(pipe, args)
    elif args.source == ["camera"]:
        run_camera(pipe, args)
    else:
        run_images(pipe, collect_images(args.source), args, show=args.show)


if __name__ == "__main__":
    main()