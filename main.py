#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторна робота №4, група вимог 2: Object Tracking (без глибинного навчання)

Етапи:
  2.1  Отримання відео: камера (--source 0), відеофайл (--source video.mp4)
       або синтетичне відео з еталонною розміткою (--source synthetic).
  2.2  Цифрова обробка кадрів: CLAHE (корекція гістограми яскравості по каналу L),
       Гаусова фільтрація (придушення шуму).
  2.3  Порівняння методів трекінгу:
         csrt, kcf, mosse, medianflow, tld, mil  - трекери OpenCV (кореляційні / feature-based)
         camshift, meanshift                       - зворотна проекція гістограми відтінку (HSV)
         lk                                        - оптичний потік Лукаса-Канаде (Shi-Tomasi + fwd-bwd перевірка)
         mog2kalman                                - віднімання фону MOG2 + фільтр Калмана
  2.4  Аналіз і документування: CSV з траєкторіями, зведена таблиця метрик (CSV + Markdown),
       графіки (PNG), відео з анотаціями для кожного методу.

Залежності:
    pip install opencv-contrib-python numpy pandas matplotlib

Приклади запуску:
    python object_tracking_lab4.py                                  # синтетичне відео, усі методи
    python object_tracking_lab4.py --source 0 --max-frames 300      # вебкамера, ROI вибирається мишею
    python object_tracking_lab4.py --source car.mp4 --warmup 30     # відеофайл
    python object_tracking_lab4.py --source car.mp4 --roi 320,180,80,50 --gt gt.csv
"""

import argparse
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# 1. Отримання даних
# ----------------------------------------------------------------------------
def synthetic_video(n=300, w=640, h=480, warm=20, seed=1):
    """Синтетичне відео з відомою траєкторією об'єкта (еталон / ground truth).
    Перші `warm` кадрів - лише фон (для прогріву моделі фону MOG2).
    Об'єкт: оранжевий прямокутник, що рухається по синусоїді зі зміною масштабу;
    відволікаючий об'єкт: зелене коло; присутній шум датчика."""
    rng = np.random.default_rng(seed)
    small = rng.integers(40, 200, (h // 24, w // 24, 3), dtype=np.uint8)
    bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(60):
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        col = tuple(int(c) for c in rng.integers(30, 220, 3))
        cv2.rectangle(bg, p1, p2, col, 2)

    frames, gt = [], []
    for t in range(n + warm):
        f = bg.copy()
        if t >= warm:
            k = t - warm
            cx = w / 2 + 190 * np.sin(2 * np.pi * k / n * 1.5)
            cy = h / 2 + 110 * np.sin(2 * np.pi * k / n * 2.0 + 1.0)
            s = 1 + 0.25 * np.sin(2 * np.pi * k / n * 3)
            bw, bh = int(70 * s), int(48 * s)
            x0, y0 = int(cx - bw / 2), int(cy - bh / 2)
            cv2.rectangle(f, (x0, y0), (x0 + bw, y0 + bh), (30, 120, 255), -1)
            cv2.rectangle(f, (x0 + bw // 6, y0 + bh // 4),
                          (x0 + bw // 2, y0 + 3 * bh // 4), (20, 40, 160), -1)
            cv2.circle(f, (x0 + 3 * bw // 4, y0 + bh // 2), bh // 5, (255, 255, 255), -1)
            gt.append((x0, y0, bw, bh))
        dx = int((t * 4) % (w + 80) - 40)
        cv2.circle(f, (dx, int(h * 0.25 + 40 * np.sin(t / 20))), 24, (60, 200, 60), -1)
        f = np.clip(f.astype(np.float32) + rng.normal(0, 6, f.shape), 0, 255).astype(np.uint8)
        frames.append(f)
    return frames, 30.0, gt, warm


def grab_frames(args):
    """Повертає: кадри, fps, еталонна розмітка (або None), кількість кадрів прогріву."""
    if args.source == "synthetic":
        return synthetic_video(n=args.max_frames)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Не вдалося відкрити джерело відео: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 1 else 30.0

    frames = []
    while len(frames) < args.max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[1] != args.width:
            sc = args.width / f.shape[1]
            f = cv2.resize(f, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    if len(frames) < 10:
        raise SystemExit("Занадто мало кадрів отримано з джерела.")

    gt = None
    if args.gt:
        df = pd.read_csv(args.gt)
        gt = [tuple(int(v) for v in r) for r in df[["x", "y", "w", "h"]].values]
    return frames, fps, gt, 0


# ----------------------------------------------------------------------------
# 2. Цифрова обробка кадрів
# ----------------------------------------------------------------------------
def make_preprocessor(use_clahe=True, blur=5):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def process(frame):
        out = frame
        if use_clahe:  # вирівнювання гістограми яскравості лише по L-каналу
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        if blur and blur > 1:  # Гаусова фільтрація (зменшення шуму)
            out = cv2.GaussianBlur(out, (blur | 1, blur | 1), 0)
        return out

    return process


# ----------------------------------------------------------------------------
# 3. Методи Object Tracking
# ----------------------------------------------------------------------------
class BaseTracker:
    name = "base"

    def init(self, frame, bbox, warmup=None):
        raise NotImplementedError

    def update(self, frame):
        """Повертає (ok, (x, y, w, h))."""
        raise NotImplementedError


class CVTracker(BaseTracker):
    """Обгортка над вбудованими трекерами OpenCV (CSRT, KCF, MOSSE, ...)."""
    FACTORY = {
        "csrt": "TrackerCSRT_create", "kcf": "TrackerKCF_create",
        "mosse": "TrackerMOSSE_create", "medianflow": "TrackerMedianFlow_create",
        "tld": "TrackerTLD_create", "mil": "TrackerMIL_create",
    }

    def __init__(self, kind):
        self.name = kind
        fn = self.FACTORY[kind]
        self._make = None
        for ns in (cv2, getattr(cv2, "legacy", None)):
            if ns is not None and hasattr(ns, fn):
                self._make = getattr(ns, fn)
                break
        if self._make is None:
            raise RuntimeError(f"{kind}: недоступний у цій збірці OpenCV "
                               f"(встановіть opencv-contrib-python)")

    def init(self, frame, bbox, warmup=None):
        self.t = self._make()
        self.t.init(frame, tuple(int(v) for v in bbox))
        self.last = tuple(bbox)

    def update(self, frame):
        ok, b = self.t.update(frame)
        if ok:
            self.last = tuple(b)
        return bool(ok), self.last


class HueTracker(BaseTracker):
    """CamShift / MeanShift по зворотній проекції гістограми відтінку (H у HSV)."""

    def __init__(self, use_cam=True):
        self.use_cam = use_cam
        self.name = "camshift" if use_cam else "meanshift"
        self.crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)

    def _mask(self, hsv):
        return cv2.inRange(hsv, (0, 40, 32), (180, 255, 255))

    def init(self, frame, bbox, warmup=None):
        x, y, w, h = [int(v) for v in bbox]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = self._mask(hsv)
        self.hist = cv2.calcHist([hsv[y:y + h, x:x + w]], [0],
                                 mask[y:y + h, x:x + w], [32], [0, 180])
        cv2.normalize(self.hist, self.hist, 0, 255, cv2.NORM_MINMAX)
        self.win = (x, y, w, h)
        self.last = (x, y, w, h)

    def update(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        bp = cv2.calcBackProject([hsv], [0], self.hist, [0, 180], 1)
        bp &= self._mask(hsv)
        if self.use_cam:
            rot, win = cv2.CamShift(bp, self.win, self.crit)
            pts = cv2.boxPoints(rot).astype(np.int32)
            box = cv2.boundingRect(pts)
        else:
            _, win = cv2.meanShift(bp, self.win, self.crit)
            box = win
        x, y, w, h = win
        sub = bp[max(y, 0):max(y + h, 0), max(x, 0):max(x + w, 0)]
        ok = sub.size > 0 and float(sub.mean()) > 8 and w > 4 and h > 4
        if ok:
            self.win, self.last = win, tuple(box)
        return ok, self.last


class LKTracker(BaseTracker):
    """Оптичний потік Лукаса-Канаде: кутові точки Shi-Tomasi всередині рамки,
    зсув = медіана векторів руху, масштаб - за зміною розкиду точок.
    Відбраковування точок перевіркою forward-backward."""
    name = "lk"

    def _detect(self, gray, box):
        x, y, w, h = [int(v) for v in box]
        mask = np.zeros_like(gray)
        mask[max(y, 0):max(y + h, 0), max(x, 0):max(x + w, 0)] = 255
        return cv2.goodFeaturesToTrack(gray, 100, 0.01, 5, mask=mask)

    def init(self, frame, bbox, warmup=None):
        self.prev = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.box = np.array(bbox, dtype=np.float32)
        self.pts = self._detect(self.prev, self.box)

    def _out(self):
        return tuple(self.box.tolist())

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.pts is None or len(self.pts) < 4:
            self.pts = self._detect(gray, self.box)  # спроба відновлення
            self.prev = gray
            return False, self._out()

        lk = dict(winSize=(21, 21), maxLevel=3)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, **lk)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, p1, None, **lk)
        err = np.abs(self.pts - p0r).reshape(-1, 2).max(axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (err < 1.0)
        self.prev = gray
        if good.sum() < 4:
            self.pts = None
            return False, self._out()

        old = self.pts[good].reshape(-1, 2)
        new = p1[good].reshape(-1, 2)
        shift = np.median(new - old, axis=0)
        s = 1.0
        if len(old) >= 6:
            d0 = np.median(np.linalg.norm(old - old.mean(0), axis=1))
            d1 = np.median(np.linalg.norm(new - new.mean(0), axis=1))
            if d0 > 1e-3:
                s = float(np.clip(d1 / d0, 0.9, 1.1))

        x, y, w, h = self.box
        cx, cy = x + w / 2 + shift[0], y + h / 2 + shift[1]
        w, h = w * s, h * s
        self.box = np.array([cx - w / 2, cy - h / 2, w, h], dtype=np.float32)

        m = 5
        inside = ((new[:, 0] >= self.box[0] - m) & (new[:, 0] <= self.box[0] + w + m) &
                  (new[:, 1] >= self.box[1] - m) & (new[:, 1] <= self.box[1] + h + m))
        pts = new[inside].reshape(-1, 1, 2).astype(np.float32)
        if len(pts) < 25:  # поповнення набору точок
            extra = self._detect(gray, self.box)
            if extra is not None:
                pts = np.concatenate([pts, extra.astype(np.float32)]) if len(pts) else extra
        self.pts = pts
        return True, self._out()


class MOG2KalmanTracker(BaseTracker):
    """Віднімання фону MOG2 (нерухома камера) + пошук контурів + фільтр Калмана
    (модель постійної швидкості). Контур обирається в стробі навколо прогнозу."""
    name = "mog2kalman"

    def init(self, frame, bbox, warmup=None):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=32,
                                                     detectShadows=True)
        for f in (warmup or []):
            self.bg.apply(f)
        self.bg.apply(frame)

        x, y, w, h = [float(v) for v in bbox]
        self.w, self.h = w, h
        self.area0 = w * h
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1],
                                        [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        kf.statePost = np.array([[x + w / 2], [y + h / 2], [0], [0]], np.float32)
        self.kf = kf
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _box(self, cx, cy):
        return (cx - self.w / 2, cy - self.h / 2, self.w, self.h)

    def update(self, frame):
        fg = self.bg.apply(frame)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)  # прибрати тіні (127)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel)
        fg = cv2.dilate(fg, self.kernel, iterations=2)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        pred = self.kf.predict()
        px, py = float(pred[0, 0]), float(pred[1, 0])
        gate = 2.5 * max(self.w, self.h)

        best, best_area = None, 0
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 0.2 * self.area0:
                continue
            x, y, w, h = cv2.boundingRect(c)
            d = np.hypot(x + w / 2 - px, y + h / 2 - py)
            if d < gate and area > best_area:
                best, best_area = (x, y, w, h), area

        if best is None:  # немає вимірювання: рух за прогнозом (coasting)
            return False, self._box(px, py)
        x, y, w, h = best
        est = self.kf.correct(np.array([[x + w / 2], [y + h / 2]], np.float32))
        self.w = 0.8 * self.w + 0.2 * w
        self.h = 0.8 * self.h + 0.2 * h
        return True, self._box(float(est[0, 0]), float(est[1, 0]))


def build_tracker(name):
    n = name.lower().strip()
    if n in CVTracker.FACTORY:
        return CVTracker(n)
    if n == "camshift":
        return HueTracker(True)
    if n == "meanshift":
        return HueTracker(False)
    if n == "lk":
        return LKTracker()
    if n == "mog2kalman":
        return MOG2KalmanTracker()
    raise ValueError(f"Невідомий метод: {name}")


# ----------------------------------------------------------------------------
# 4. Допоміжні функції та метрики
# ----------------------------------------------------------------------------
def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def center(b):
    return np.array([b[0] + b[2] / 2.0, b[1] + b[3] / 2.0])


def run_tracker(tracker, proc_seq, init_box, warmup):
    """Прогін одного трекера по послідовності; вимірюється час update()."""
    tracker.init(proc_seq[0], init_box, warmup)
    boxes, oks, times = [tuple(float(v) for v in init_box)], [True], [0.0]
    for f in proc_seq[1:]:
        t0 = time.perf_counter()
        ok, b = tracker.update(f)
        times.append(time.perf_counter() - t0)
        boxes.append(tuple(float(v) for v in b))
        oks.append(bool(ok))
    return dict(boxes=boxes, oks=oks, times=times)


def consensus_reference(results):
    """Опорна траєкторія за відсутності еталона: медіана рамок усіх методів
    (з тих, що в цьому кадрі повідомили про успішне відстеження)."""
    n = len(next(iter(results.values()))["boxes"])
    ref = []
    for i in range(n):
        good = [r["boxes"][i] for r in results.values() if r["oks"][i]]
        if not good:
            good = [r["boxes"][i] for r in results.values()]
        ref.append(tuple(np.median(np.array(good), axis=0)))
    return ref


def evaluate(res, ref):
    boxes, oks = res["boxes"], np.array(res["oks"])
    t = np.array(res["times"][1:])
    ious = np.array([iou(b, r) for b, r in zip(boxes, ref)])
    cerr = np.array([np.linalg.norm(center(b) - center(r)) for b, r in zip(boxes, ref)])
    c = np.array([center(b) for b in boxes])
    jitter = (np.mean(np.linalg.norm(c[2:] - 2 * c[1:-1] + c[:-2], axis=1))
              if len(c) >= 3 else 0.0)
    lost = np.where(~oks)[0]
    return {
        "FPS": 1.0 / t.mean() if len(t) and t.mean() > 0 else float("inf"),
        "time_ms": 1000 * t.mean() if len(t) else 0.0,
        "lost_frames": int((~oks).sum()),
        "lost_%": 100.0 * (~oks).mean(),
        "first_loss": int(lost[0]) if len(lost) else -1,
        "mean_IoU": float(ious.mean()),
        "success@0.5_%": 100.0 * float((ious > 0.5).mean()),
        "center_err_px": float(cerr.mean()),
        "jitter_px": float(jitter),
    }, ious


# ----------------------------------------------------------------------------
# 5. Візуалізація та документування
# ----------------------------------------------------------------------------
PALETTE = plt.get_cmap("tab10")


def draw_box(img, b, color, label, ok):
    x, y, w, h = [int(round(v)) for v in b]
    cv2.rectangle(img, (x, y), (x + w, y + h), color if ok else (0, 0, 255), 2)
    cv2.putText(img, label + ("" if ok else " LOST"), (x, max(y - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color if ok else (0, 0, 255), 1, cv2.LINE_AA)


def write_video(path, raw_seq, res, name, color, fps):
    h, w = raw_seq[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i, f in enumerate(raw_seq):
        img = f.copy()
        draw_box(img, res["boxes"][i], color, name, res["oks"][i])
        cv2.putText(img, f"frame {i}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(img)
    vw.release()


def save_plots(out, results, summary, ref, ref_name, ious_all):
    names = list(results.keys())
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))

    ax = axs[0, 0]
    rc = np.array([center(b) for b in ref])
    ax.plot(rc[:, 0], rc[:, 1], "k--", lw=2, label=ref_name)
    for i, n in enumerate(names):
        c = np.array([center(b) for b in results[n]["boxes"]])
        ax.plot(c[:, 0], c[:, 1], lw=1, color=PALETTE(i), label=n)
    ax.invert_yaxis()
    ax.set_title("Траєкторії центра об'єкта (піксельні координати)")
    ax.set_xlabel("x, px")
    ax.set_ylabel("y, px")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axs[0, 1]
    for i, n in enumerate(names):
        ax.plot(ious_all[n], lw=1, color=PALETTE(i), label=n)
    ax.axhline(0.5, color="gray", ls=":")
    ax.set_title(f"IoU з опорною траєкторією ({ref_name}) по кадрах")
    ax.set_xlabel("кадр")
    ax.set_ylabel("IoU")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axs[1, 0]
    ax.bar(names, summary["FPS"], color=[PALETTE(i) for i in range(len(names))])
    ax.set_yscale("log")
    ax.set_title("Швидкодія, FPS (лише update, лог. шкала)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(alpha=0.3, axis="y")

    ax = axs[1, 1]
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, summary["mean_IoU"] * 100, 0.4, label="mean IoU, %")
    ax.bar(xs + 0.2, summary["success@0.5_%"], 0.4, label="success@0.5, %")
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=30)
    ax.set_title("Точність відстеження")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(os.path.join(out, "tracking_comparison.png"), dpi=130)
    plt.close(fig)


def save_preproc_example(out, raw, proc):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    axs[0, 0].imshow(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    axs[0, 0].set_title("Оригінал")
    axs[0, 1].imshow(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
    axs[0, 1].set_title("Після обробки (CLAHE + Гаусів фільтр)")
    for ax, im, t in ((axs[1, 0], raw, "Гістограма яскравості: оригінал"),
                      (axs[1, 1], proc, "Гістограма яскравості: після обробки")):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ax.hist(g.ravel(), bins=256, range=(0, 256), color="gray")
        ax.set_title(t)
    for ax in axs[0]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "preprocessing_example.png"), dpi=120)
    plt.close(fig)


def save_markdown(out, summary, ref_name, n_frames, args):
    cols = list(summary.columns)
    lines = [f"# Результати Object Tracking", "",
             f"- Джерело: `{args.source}`, кадрів у послідовності: {n_frames}",
             f"- Опорна траєкторія: **{ref_name}**",
             f"- Обробка: CLAHE={'так' if not args.no_clahe else 'ні'}, "
             f"Гаусів фільтр k={args.blur}", "",
             "| method | " + " | ".join(cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for n, row in summary.iterrows():
        lines.append(f"| {n} | " + " | ".join(
            f"{row[c]:.2f}" if isinstance(row[c], float) else str(row[c]) for c in cols) + " |")
    best = summary["mean_IoU"].idxmax()
    fast = summary["FPS"].idxmax()
    stable = summary["jitter_px"].idxmin()
    lines += ["", "## Автоматичні висновки", "",
              f"- Найвища точність (mean IoU): **{best}** ({summary.loc[best, 'mean_IoU']:.3f})",
              f"- Найшвидший метод: **{fast}** ({summary.loc[fast, 'FPS']:.0f} FPS)",
              f"- Найгладша траєкторія (мін. jitter): **{stable}** "
              f"({summary.loc[stable, 'jitter_px']:.2f} px)"]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------
# 6. main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="ЛР4, група 2: Object Tracking без DL")
    p.add_argument("--source", default="synthetic",
                   help="0/1/... (камера), шлях до відео або 'synthetic'")
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--width", type=int, default=640, help="ширина кадру після ресайзу")
    p.add_argument("--roi", default=None, help="x,y,w,h початкової рамки (інакше - вибір мишею)")
    p.add_argument("--gt", default=None, help="CSV з колонками x,y,w,h для кадрів після прогріву")
    p.add_argument("--warmup", type=int, default=None,
                   help="кадрів на прогрів моделі фону (трекінг починається після них)")
    p.add_argument("--methods", default="csrt,kcf,mosse,camshift,meanshift,lk,mog2kalman")
    p.add_argument("--no-clahe", action="store_true")
    p.add_argument("--blur", type=int, default=5, help="ядро Гаусового фільтра (0 - вимкнути)")
    p.add_argument("--out", default="results_lab4")
    p.add_argument("--no-video", action="store_true", help="не зберігати відео з анотаціями")
    p.add_argument("--show", action="store_true", help="показувати кадри під час трекінгу")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 2.1 отримання відео
    raw_all, fps, gt, warm_default = grab_frames(args)
    W = args.warmup if args.warmup is not None else warm_default
    print(f"[i] кадрів: {len(raw_all)}, fps: {fps:.1f}, прогрів: {W}")

    # 2.2 цифрова обробка
    pre = make_preprocessor(not args.no_clahe, args.blur)
    proc_all = [pre(f) for f in raw_all]
    raw_seq, proc_seq, warm = raw_all[W:], proc_all[W:], proc_all[:W]
    save_preproc_example(args.out, raw_seq[0], proc_seq[0])

    # початкова рамка
    if args.roi:
        init_box = tuple(int(v) for v in args.roi.split(","))
    elif gt:
        init_box = gt[0]
    else:
        init_box = cv2.selectROI("Виберіть об'єкт і натисніть ENTER", raw_seq[0], False)
        cv2.destroyAllWindows()
    if init_box[2] < 5 or init_box[3] < 5:
        raise SystemExit("Не задано коректну початкову рамку.")
    print(f"[i] початкова рамка: {init_box}")

    # 2.3 запуск методів
    results = {}
    for name in [m.strip() for m in args.methods.split(",") if m.strip()]:
        try:
            tr = build_tracker(name)
            print(f"[>] {name} ...", end=" ", flush=True)
            results[name] = run_tracker(tr, proc_seq, init_box, warm)
            print("ok")
        except Exception as e:  # метод недоступний або впав - пропускаємо
            print(f"пропущено ({e})")
    if not results:
        raise SystemExit("Жоден метод не запустився.")

    # опорна траєкторія: еталон (якщо є) або консенсус методів
    if gt and len(gt) >= len(proc_seq):
        ref, ref_name = gt[:len(proc_seq)], "ground truth"
    else:
        ref, ref_name = consensus_reference(results), "консенсус методів (медіана)"
    print(f"[i] опорна траєкторія: {ref_name}")

    # 2.4 метрики
    rows, ious_all = {}, {}
    for n, r in results.items():
        rows[n], ious_all[n] = evaluate(r, ref)
    summary = pd.DataFrame(rows).T
    for c in ("lost_frames", "first_loss"):
        summary[c] = summary[c].astype(int)
    summary.index.name = "method"
    summary.to_csv(os.path.join(args.out, "summary.csv"), float_format="%.4f")
    print("\n", summary.round(3).to_string(), "\n")

    # покадрові траєкторії
    for n, r in results.items():
        df = pd.DataFrame(r["boxes"], columns=["x", "y", "w", "h"])
        df["ok"] = r["oks"]
        df["time_ms"] = np.array(r["times"]) * 1000
        df["iou_ref"] = ious_all[n]
        df.index.name = "frame"
        df.to_csv(os.path.join(args.out, f"track_{n}.csv"), float_format="%.3f")
    pd.DataFrame(ref, columns=["x", "y", "w", "h"]).to_csv(
        os.path.join(args.out, "reference.csv"), index_label="frame", float_format="%.3f")

    save_plots(args.out, results, summary, ref, ref_name, ious_all)
    save_markdown(args.out, summary, ref_name, len(proc_seq), args)

    # відео з анотаціями
    if not args.no_video:
        for i, (n, r) in enumerate(results.items()):
            col = tuple(int(255 * v) for v in PALETTE(i)[:3][::-1])
            write_video(os.path.join(args.out, f"video_{n}.mp4"), raw_seq, r, n, col, fps)

    if args.show:
        for i, f in enumerate(raw_seq):
            img = f.copy()
            for k, (n, r) in enumerate(results.items()):
                col = tuple(int(255 * v) for v in PALETTE(k)[:3][::-1])
                draw_box(img, r["boxes"][i], col, n, r["oks"][i])
            cv2.imshow("tracking (q - вихід)", img)
            if cv2.waitKey(int(1000 / fps)) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()

    print(f"[✓] Результати збережено в: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()