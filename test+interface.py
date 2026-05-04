"""
Cluster Telltale Detection — HOG + OCR + Interface Graphique PySide6
=====================================================================
- Détection HOG sur image statique ou caméra (via QThread)
- OCR PaddleOCR sur zone dessinable manuellement (en bleu)
- Interface graphique dark avec zone dessinable
- Rapport Excel automatique
"""

import sys
import os
import cv2
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from collections import deque, Counter
from difflib import SequenceMatcher

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QFrame, QGridLayout,
    QButtonGroup, QMessageBox, QScrollArea, QFileDialog, QSizePolicy
)
from PySide6.QtCore import Qt, QThread, Signal, QMutex, QMutexLocker, QRect, QPoint, QSize
from PySide6.QtGui import QFont, QPixmap, QImage, QPainter, QPen, QColor, QCursor


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

DATABASE_PATH = r"C:\Users\pc\Desktop\cluster matching\datasets(1)"
ICON_FOLDER   = r"C:\Users\pc\Desktop\cluster matching\telltale_icons"
IMAGE_FOLDER  = "detected_symbols"
REPORT_FOLDER = "reports"
os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

HOG_SIZE          = (64, 64)
MATCH_THRESHOLD   = 0.48
MIN_SCORE_GAP     = 0.04

MIN_AREA              = 80
MAX_AREA              = 40000
MIN_FOREGROUND_W      = 6
MIN_FOREGROUND_H      = 6
SMALL_SYMBOL_THRESHOLD = 55
MIN_SOLIDITY          = 0.25
MAX_ASPECT_RATIO      = 5.0
MIN_ASPECT_RATIO      = 0.20
MIN_FILL_RATIO        = 0.04

LARGE_SYMBOL_MIN_W = 35
LARGE_SYMBOL_MIN_H = 35

FRAME_WIDTH  = 640
FRAME_HEIGHT = 480

MIN_MSG_LENGTH = 6
OCR_INTERVAL   = 0.25

# Ratios OCR par défaut (utilisés si aucune zone manuelle définie)
OCR_X1_RATIO_DEFAULT = 0.03
OCR_Y1_RATIO_DEFAULT = 0.32
OCR_X2_RATIO_DEFAULT = 0.62
OCR_Y2_RATIO_DEFAULT = 0.63

COLORS_HSV = {
    'yellow': [(np.array([15,  60,  80]), np.array([38, 255, 255]))],
    'orange': [(np.array([8,   80,  80]), np.array([15, 255, 255]))],
    'red':    [(np.array([0,   50,  50]), np.array([12, 255, 255])),
               (np.array([160, 50,  50]), np.array([180,255, 255]))],
    'green':  [(np.array([35,  50,  50]), np.array([90, 255, 255]))],
    'blue':   [(np.array([90,  50,  50]), np.array([135,255, 255]))],
    'white':  [(np.array([0,   0,  180]), np.array([180, 30, 255]))],
    'cyan':   [(np.array([82,  50,  50]), np.array([98, 255, 255]))],
}

DEBUG_DETECTION = False

BOX_COLOR   = (0, 255, 0)
BOX_THICK   = 2
LABEL_COLOR = (0, 255, 80)

_SKIN_LO = np.array([0,  30,  60])
_SKIN_HI = np.array([20, 170, 255])
_HOG   = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))


# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTES UI
# ══════════════════════════════════════════════════════════════════════════════

TELLTALE_COLORS = [
    "#ffc107", "#3399ff", "#9966cc", "#28a745", "#dc3545",
    "#17a2b8", "#fd7e14", "#e83e8c", "#20c997", "#6f42c1",
    "#adb5bd", "#f8f9fa", "#007bff", "#6610f2", "#00bcd4",
    "#ff5722", "#8bc34a", "#9c27b0", "#03a9f4", "#ff9800",
    "#4caf50", "#f44336", "#2196f3", "#e91e63", "#00e676",
    "#ffeb3b", "#7c4dff", "#40c4ff", "#69f0ae", "#ff6d00"
]

ZONE_COORDS = {
    "Tout": (0.00, 0.00, 1.00, 1.00),
}

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1a1a2e; color: #e0e0e0;
    font-family: 'Segoe UI', Arial; font-size: 13px;
}
QPushButton {
    background-color: #2d2d44; color: #e0e0e0;
    border: 1px solid #444466; border-radius: 5px; padding: 8px 14px;
}
QPushButton:hover  { background-color: #3a3a58; border-color: #6666aa; }
QPushButton:pressed{ background-color: #252540; }
QPushButton#btn_load_image {
    background-color: #2d5a3a; border: 1px solid #4caf50;
    color: white; font-weight: bold;
}
QPushButton#btn_load_image:hover { background-color: #3a7a4e; }
QPushButton#btn_load_video {
    background-color: #3a2d6b; border: 1px solid #7c4dff;
    color: white; font-weight: bold;
}
QPushButton#btn_load_video:hover { background-color: #503a8b; }
QPushButton#btn_start_cam {
    background-color: #1a6b2e; border: 1px solid #28a745;
    color: white; font-weight: bold;
}
QPushButton#btn_start_cam:hover { background-color: #218838; }
QPushButton#btn_stop_cam {
    background-color: #8b1a1a; border: 1px solid #dc3545;
    color: white; font-weight: bold;
}
QPushButton#btn_stop_cam:hover { background-color: #c0392b; }
QPushButton#btn_lancer {
    background-color: #8b1a1a; border: 1px solid #dc3545;
    color: white; font-weight: bold; font-size: 14px;
}
QPushButton#btn_lancer:hover   { background-color: #c0392b; }
QPushButton#btn_lancer:disabled{ background-color: #444; border-color:#666; color:#888; }
QPushButton#btn_stop_test {
    background-color: #4a4a00; border: 1px solid #ffc107;
    color: #ffc107; font-weight: bold; font-size: 13px;
}
QPushButton#btn_stop_test:hover{ background-color: #666600; }
QPushButton#btn_voir_rapport {
    background-color: #1a3a6b; border: 1px solid #3399ff;
    color: #3399ff; font-weight: bold; font-size: 12px;
}
QPushButton#btn_voir_rapport:hover { background-color: #1e4d8c; border-color:#66bbff; color:white; }
QPushButton#btn_draw_zone {
    background-color: #4a3a00; border: 1px solid #ffc107;
    color: #ffc107; font-weight: bold; font-size: 11px;
}
QPushButton#btn_draw_zone:hover   { background-color: #665200; }
QPushButton#btn_draw_zone:checked {
    background-color: #b8860b; border: 2px solid #ffd700; color: white;
}
QPushButton#btn_clear_zone {
    background-color: #3a1a1a; border: 1px solid #cc4444;
    color: #ff8888; font-weight: bold; font-size: 11px;
}
QPushButton#btn_clear_zone:hover { background-color: #551a1a; }
QPushButton#btn_draw_ocr_zone {
    background-color: #001a3a; border: 1px solid #3399ff;
    color: #3399ff; font-weight: bold; font-size: 11px;
}
QPushButton#btn_draw_ocr_zone:hover   { background-color: #002a5a; }
QPushButton#btn_draw_ocr_zone:checked {
    background-color: #003a80; border: 2px solid #66bbff; color: white;
}
QPushButton#btn_clear_ocr_zone {
    background-color: #1a1a3a; border: 1px solid #4444cc;
    color: #8888ff; font-weight: bold; font-size: 11px;
}
QPushButton#btn_clear_ocr_zone:hover { background-color: #1a1a55; }
QComboBox {
    background-color: #2d2d44; border: 1px solid #444466;
    border-radius: 4px; padding: 5px 8px; color: #e0e0e0;
}
QComboBox QAbstractItemView { background-color: #2d2d44; color: #e0e0e0; }
QFrame#left_panel  { background-color: #141428; border-right: 1px solid #2a2a40; }
QFrame#right_panel { background-color: #141428; border-left:  1px solid #2a2a40; }
QLabel#image_zone  {
    background-color: #0d0d1a; border: 1px solid #2a2a40;
    border-radius: 4px; color: #555577;
}
QScrollBar:vertical { background: #1a1a2e; width: 6px; }
QScrollBar::handle:vertical { background: #444466; border-radius: 3px; }
QScrollArea { border: none; background-color: transparent; }
"""


# ══════════════════════════════════════════════════════════════════════════════
#  UTILITAIRE : conversion BGR → QImage
# ══════════════════════════════════════════════════════════════════════════════

def bgr_to_qimage(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE HOG
# ══════════════════════════════════════════════════════════════════════════════

def upscale_if_small(gray):
    h, w = gray.shape[:2]
    if w < 15 or h < 15:
        return cv2.resize(gray, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)
    elif w < 25 or h < 25:
        return cv2.resize(gray, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)
    elif w < SMALL_SYMBOL_THRESHOLD or h < SMALL_SYMBOL_THRESHOLD:
        return cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    return gray


def tight_crop_binary(bin_img):
    ys, xs = np.where(bin_img > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    if (x2 - x1 + 1) < MIN_FOREGROUND_W or (y2 - y1 + 1) < MIN_FOREGROUND_H:
        return None
    return bin_img[y1:y2 + 1, x1:x2 + 1]


def normalize_symbol(gray):
    if gray is None or gray.size == 0:
        return None
    gray = upscale_if_small(gray)
    g    = cv2.resize(gray, HOG_SIZE)
    g    = _CLAHE.apply(g)
    _, bin_img = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cropped = tight_crop_binary(bin_img)
    if cropped is None:
        return None
    h_c, w_c = cropped.shape[:2]
    pad = max(6, min(14, min(h_c, w_c) // 4))
    padded = cv2.copyMakeBorder(cropped, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(padded, HOG_SIZE, interpolation=cv2.INTER_AREA)


def hog_vector(img_gray):
    norm_img = normalize_symbol(img_gray)
    if norm_img is None:
        return None
    feat = _HOG.compute(norm_img).flatten()
    norm = np.linalg.norm(feat)
    return feat / (norm + 1e-8)


def hog_vector_augmented(img_gray):
    vecs = []
    norm_img = normalize_symbol(img_gray)
    if norm_img is None:
        return vecs
    for img in [norm_img,
                cv2.flip(norm_img, 1),
                cv2.equalizeHist(norm_img),
                cv2.GaussianBlur(norm_img, (3, 3), 0)]:
        feat = _HOG.compute(img).flatten()
        norm = np.linalg.norm(feat)
        if norm > 1e-6:
            vecs.append(feat / norm)
    return vecs


def is_skin(roi_bgr):
    if roi_bgr.size == 0:
        return False
    hsv  = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv, _SKIN_LO, _SKIN_HI)
    return cv2.countNonZero(skin) / max(skin.size, 1) > 0.45


def is_digit_or_text(gray):
    if gray is None or gray.size == 0:
        return False
    h, w = gray.shape[:2]
    if w < 20 or h < 20:
        return False

    if w >= LARGE_SYMBOL_MIN_W and h >= LARGE_SYMBOL_MIN_H:
        _, bw_quick = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fill_q = cv2.countNonZero(bw_quick) / (h * w + 1e-6)
        if fill_q < 0.02 or fill_q > 0.97:
            return True
        cnts_q, _ = cv2.findContours(bw_quick, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(cnts_q) == 1:
            hull_a = cv2.contourArea(cv2.convexHull(cnts_q[0])) + 1e-6
            area_a = cv2.contourArea(cnts_q[0])
            if fill_q > 0.95 and area_a / hull_a > 0.97:
                return True
        return False

    aspect = w / (h + 1e-6)
    _, bw  = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if aspect < 0.55 and h > 20:
        if len(cnts) == 1:
            cnt  = cnts[0]
            area = cv2.contourArea(cnt)
            hull = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
            if area / hull > 0.72:
                return True

    if len(cnts) == 1:
        cnt       = cnts[0]
        area      = cv2.contourArea(cnt)
        hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
        solidity  = area / hull_area
        peri         = cv2.arcLength(cnt, True)
        circularity  = 4 * np.pi * area / (peri * peri + 1e-6)
        if solidity > 0.75 and circularity > 0.55 and 0.4 < aspect < 1.2:
            return True
        if solidity > 0.82 and 0.35 < aspect < 1.4:
            return True

    fill = cv2.countNonZero(bw) / (h * w + 1e-6)
    if fill < 0.04 or fill > 0.94:
        return True

    if h > 20 and w > 15:
        border_mask = np.zeros_like(bw)
        cv2.rectangle(border_mask, (0, 0), (w - 1, h - 1), 255, 2)
        if cv2.countNonZero(cv2.bitwise_and(bw, border_mask)) < 4:
            return True

    if len(cnts) == 1 and 20 < h < 80 and 12 < w < 60:
        cnt       = cnts[0]
        area      = cv2.contourArea(cnt)
        hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
        if area / hull_area > 0.80:
            return True

    return False


def is_needle(cnt, area):
    _, (mw, mh), _ = cv2.minAreaRect(cnt)
    if mw == 0 or mh == 0:
        return False
    elongation = max(mw, mh) / (min(mw, mh) + 1e-6)
    if elongation > 5.0:
        return True
    hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
    solidity  = area / hull_area
    if elongation > 3.0 and solidity < 0.35:
        return True
    return False


def build_color_mask(hsv):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for ranges in COLORS_HSV.values():
        for lo, hi in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    mask = cv2.dilate(mask, k3, iterations=1)
    return mask


def tight_bbox_from_shape(gray_roi, ox, oy, W, H, pad=2):
    if gray_roi is None or gray_roi.size == 0:
        return None
    clahe    = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_roi)
    _, bw = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.where(bw > 0)
    if len(xs) == 0:
        return None
    x1 = max(0, ox + int(xs.min()) - pad)
    y1 = max(0, oy + int(ys.min()) - pad)
    x2 = min(W, ox + int(xs.max()) + pad)
    y2 = min(H, oy + int(ys.max()) + pad)
    return x1, y1, x2, y2


def nms(symbols, iou_thr=0.35):
    if not symbols:
        return []
    boxes = [(s['bbox'][0], s['bbox'][1],
              s['bbox'][0] + s['bbox'][2], s['bbox'][1] + s['bbox'][3]) for s in symbols]
    areas = [s['area'] for s in symbols]
    order = sorted(range(len(areas)), key=lambda i: areas[i], reverse=True)
    keep  = []
    while order:
        i = order.pop(0)
        keep.append(i)
        remaining = []
        for j in order:
            ix1 = max(boxes[i][0], boxes[j][0]); iy1 = max(boxes[i][1], boxes[j][1])
            ix2 = min(boxes[i][2], boxes[j][2]); iy2 = min(boxes[i][3], boxes[j][3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = areas[i] + areas[j] - inter + 1e-6
            if inter / union <= iou_thr:
                remaining.append(j)
        order = remaining
    return [symbols[i] for i in keep]


def extract_symbols(frame, zone_ratios=(0.0, 0.0, 1.0, 1.0), debug_frame=None):
    H, W  = frame.shape[:2]
    x1r, y1r, x2r, y2r = zone_ratios
    zx1, zy1 = int(W * x1r), int(H * y1r)
    zx2, zy2 = int(W * x2r), int(H * y2r)

    zone = frame[zy1:zy2, zx1:zx2]
    if zone.size == 0:
        return []

    ZH, ZW = zone.shape[:2]
    hsv  = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
    color_mask = build_color_mask(hsv)

    cnts, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    syms = []

    for cnt in cnts:
        area = cv2.contourArea(cnt)
        x, y, bw, bh = cv2.boundingRect(cnt)
        gx, gy = zx1 + x, zy1 + y

        def _reject(reason):
            if debug_frame is not None:
                cv2.rectangle(debug_frame, (gx, gy), (gx + bw, gy + bh), (0, 120, 255), 1)
                cv2.putText(debug_frame, reason, (gx, gy - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 160, 255), 1)

        if not (MIN_AREA <= area <= MAX_AREA):
            _reject(f"area={int(area)}")
            continue
        if is_needle(cnt, area):
            _reject("needle")
            continue
        aspect = bw / (bh + 1e-6)
        if not (MIN_ASPECT_RATIO <= aspect <= MAX_ASPECT_RATIO):
            _reject(f"asp={aspect:.1f}")
            continue
        hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
        solidity = area / hull_area
        if solidity < MIN_SOLIDITY:
            _reject(f"sol={solidity:.2f}")
            continue
        roi_mask = color_mask[y:y + bh, x:x + bw]
        fill_ratio = cv2.countNonZero(roi_mask) / (bw * bh + 1e-6)
        if fill_ratio < MIN_FILL_RATIO:
            _reject(f"fill={fill_ratio:.2f}")
            continue
        roi_bgr = zone[y:y + bh, x:x + bw]
        if is_skin(roi_bgr):
            _reject("skin")
            continue

        pad_s = 4
        sx = max(0, x - pad_s); sy = max(0, y - pad_s)
        ex = min(ZW, x + bw + pad_s); ey = min(ZH, y + bh + pad_s)
        gray_patch = gray[sy:ey, sx:ex]
        tight = tight_bbox_from_shape(gray_patch, sx, sy, ZW, ZH, pad=1)
        if tight is None:
            tight = (x, y, x + bw, y + bh)

        lx1, ly1, lx2, ly2 = tight
        bw_f = lx2 - lx1; bh_f = ly2 - ly1
        if bw_f < MIN_FOREGROUND_W or bh_f < MIN_FOREGROUND_H:
            _reject("tiny_fg")
            continue

        roi_gray_final = gray[ly1:ly2, lx1:lx2]
        if is_digit_or_text(roi_gray_final):
            _reject(f"text?{bw_f}x{bh_f}")
            continue

        syms.append({
            'bbox':     (zx1 + lx1, zy1 + ly1, bw_f, bh_f),
            'roi_gray': roi_gray_final,
            'area':     area,
            'small':    bw_f < SMALL_SYMBOL_THRESHOLD or bh_f < SMALL_SYMBOL_THRESHOLD,
        })

    return nms(syms)


# ══════════════════════════════════════════════════════════════════════════════
#  CHARGEMENT BASE DE DONNÉES HOG
# ══════════════════════════════════════════════════════════════════════════════

def load_database(db_path):
    db   = Path(db_path)
    data = {}
    if not db.exists():
        print(f"[ERREUR] Database introuvable : {db_path}")
        return data

    IMG_EXTS = ["*.png", "*.jpg", "*.jpeg", "*.bmp"]

    for cls_dir in sorted(db.iterdir()):
        if not cls_dir.is_dir():
            continue
        vecs = []

        candidates = list(cls_dir.glob("clahe_1.png"))
        if not candidates:
            for ext in IMG_EXTS:
                candidates.extend(cls_dir.glob(ext))

        if not candidates:
            continue

        for f in sorted(candidates):
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            v = hog_vector(img)
            if v is not None:
                vecs.append(v)
            vecs.extend(hog_vector_augmented(img))

        if vecs:
            data[cls_dir.name] = vecs

    print(f"[DB] {len(data)} classes | {sum(len(v) for v in data.values())} templates (avec augmentation)")
    return data


# ══════════════════════════════════════════════════════════════════════════════
#  MATCHING HOG
# ══════════════════════════════════════════════════════════════════════════════

def match_hog(roi_gray, database):
    h_roi = hog_vector(roi_gray)
    if h_roi is None:
        return []

    roi_aug_vecs = [h_roi]
    norm_img = normalize_symbol(roi_gray)
    if norm_img is not None:
        for img_aug in [cv2.flip(norm_img, 1), cv2.equalizeHist(norm_img)]:
            feat = _HOG.compute(img_aug).flatten()
            n = np.linalg.norm(feat)
            if n > 1e-6:
                roi_aug_vecs.append(feat / n)

    results = []
    for cname, vecs in database.items():
        best = 0.0
        for h_q in roi_aug_vecs:
            scores = [float(np.dot(h_q, v)) for v in vecs]
            top3   = sorted(scores, reverse=True)[:3]
            agg    = float(np.mean(top3))
            if agg > best:
                best = agg
        results.append((best, cname))

    return sorted(results, reverse=True)


def is_reliable_match(matches, is_small=False):
    if not matches:
        return False
    best_score   = matches[0][0]
    threshold    = MATCH_THRESHOLD - (0.07 if is_small else 0.0)
    if best_score < threshold:
        return False
    second_score = matches[1][0] if len(matches) > 1 else 0.0
    gap          = MIN_SCORE_GAP  - (0.02 if is_small else 0.0)
    return (best_score - second_score) >= gap


# ══════════════════════════════════════════════════════════════════════════════
#  ICÔNES
# ══════════════════════════════════════════════════════════════════════════════

def get_icon_path(label):
    for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
        path = os.path.join(ICON_FOLDER, f"{label}{ext}")
        if os.path.exists(path):
            return path
    return None


# ══════════════════════════════════════════════════════════════════════════════
#  RAPPORT EXCEL
# ══════════════════════════════════════════════════════════════════════════════

def create_histogram(labels, starts, ends, path, title="Timeline"):
    if not labels:
        return
    data = sorted(zip(starts, labels, ends), key=lambda x: x[0])
    starts_s, labels_s, ends_s = zip(*data)
    fig, ax = plt.subplots(figsize=(14, max(6, len(labels_s) * 0.7)))
    colors  = plt.cm.tab20.colors
    for i, (lbl, start, dur) in enumerate(zip(labels_s, starts_s, [e - s for s, e in zip(starts_s, ends_s)])):
        ax.barh(i, dur, left=start, color=colors[i % len(colors)], edgecolor='black', linewidth=0.5)
        if dur > 2:
            ax.text(start + dur / 2, i, lbl, ha='center', va='center', fontsize=7, fontweight='bold', color='white')
        else:
            ax.text(start + dur + 0.3, i, lbl, ha='left', va='center', fontsize=7, fontweight='bold', color='black')
    ax.set_yticks(range(len(labels_s))); ax.set_yticklabels(labels_s, fontsize=8)
    ax.set_xlabel("Time (s)", fontsize=10); ax.set_title(title, fontsize=13, fontweight='bold')
    ax.xaxis.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def generate_excel_report(detections, ocr_detections, start_global):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Font, PatternFill, Alignment

    wb  = Workbook()
    ws1 = wb.active; ws1.title = "Telltales"

    headers = ["Label", "First Seen", "Last Seen", "Duration", "Avg Confidence", "Start(s)", "End(s)", "Image"]
    ws1.append(headers)
    for col in range(1, 9):
        c = ws1.cell(row=1, column=col)
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F4E79")
        c.alignment = Alignment(horizontal="center", vertical="center")
    ws1.row_dimensions[1].height = 25
    for col, cw in zip("ABCDEFGH", [30, 22, 22, 12, 16, 12, 12, 20]):
        ws1.column_dimensions[col].width = cw

    tl_labels, tl_starts, tl_ends = [], [], []
    for row_i, (label, data) in enumerate(detections.items(), 2):
        avg_conf = sum(data["conf"]) / len(data["conf"])
        first, last = data["first"], data["last"]
        start_s = round(first - start_global, 2); end_s = round(last - start_global, 2)
        ws1.cell(row=row_i, column=1).value = label
        ws1.cell(row=row_i, column=2).value = str(datetime.fromtimestamp(first))
        ws1.cell(row=row_i, column=3).value = str(datetime.fromtimestamp(last))
        ws1.cell(row=row_i, column=4).value = round(last - first, 2)
        ws1.cell(row=row_i, column=5).value = round(avg_conf, 2)
        ws1.cell(row=row_i, column=6).value = start_s
        ws1.cell(row=row_i, column=7).value = end_s
        img_src = get_icon_path(label) or data["image"]
        if os.path.exists(img_src):
            xlimg = XLImage(img_src); xlimg.width = 120; xlimg.height = 120
            ws1.row_dimensions[row_i].height = 95; ws1.add_image(xlimg, f"H{row_i}")
        if row_i % 2 == 0:
            for col in range(1, 8):
                ws1.cell(row=row_i, column=col).fill = PatternFill("solid", fgColor="D6E4F0")
        tl_labels.append(label); tl_starts.append(start_s); tl_ends.append(end_s)

    if tl_labels:
        hp = os.path.join(REPORT_FOLDER, "timeline_telltales.png")
        create_histogram(tl_labels, tl_starts, tl_ends, hp, "Telltales Timeline")
        xlimg = XLImage(hp); xlimg.width = 900; xlimg.height = 450
        ws1.add_image(xlimg, "J2")

    ws2 = wb.create_sheet("Alert Messages")
    headers_ocr = ["Message", "First Seen", "Last Seen", "Duration (s)", "Start(s)", "End(s)"]
    ws2.append(headers_ocr)
    for col in range(1, 7):
        c = ws2.cell(row=1, column=col)
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F4E79")
        c.alignment = Alignment(horizontal="center", vertical="center")
    ws2.row_dimensions[1].height = 25
    for col, cw in zip("ABCDEF", [50, 22, 22, 15, 12, 12]):
        ws2.column_dimensions[col].width = cw

    ocr_labels, ocr_starts, ocr_ends = [], [], []
    for row_o, (msg, data) in enumerate(ocr_detections.items(), 2):
        first, last = data["first"], data["last"]
        start_s = round(first - start_global, 2); end_s = round(last - start_global, 2)
        ws2.cell(row=row_o, column=1).value = msg
        ws2.cell(row=row_o, column=2).value = str(datetime.fromtimestamp(first))
        ws2.cell(row=row_o, column=3).value = str(datetime.fromtimestamp(last))
        ws2.cell(row=row_o, column=4).value = round(last - first, 2)
        ws2.cell(row=row_o, column=5).value = start_s
        ws2.cell(row=row_o, column=6).value = end_s
        if row_o % 2 == 0:
            for col in range(1, 7):
                ws2.cell(row=row_o, column=col).fill = PatternFill("solid", fgColor="D6E4F0")
        ws2.row_dimensions[row_o].height = 20
        ocr_labels.append(msg); ocr_starts.append(start_s); ocr_ends.append(end_s)

    if ocr_labels:
        hp = os.path.join(REPORT_FOLDER, "timeline_alerts.png")
        create_histogram(ocr_labels, ocr_starts, ocr_ends, hp, "Alert Messages Timeline")
        xlimg = XLImage(hp); xlimg.width = 900; xlimg.height = 450
        ws2.add_image(xlimg, "H2")

    report_path = os.path.join(REPORT_FOLDER, f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
    wb.save(report_path)
    return report_path


# ══════════════════════════════════════════════════════════════════════════════
#  THREAD DE DÉTECTION
# ══════════════════════════════════════════════════════════════════════════════

class DetectionThread(QThread):
    frame_ready    = Signal(QImage, QImage)
    detections_upd = Signal(dict)
    ocr_update     = Signal(str)
    test_finished  = Signal(str)
    error_signal   = Signal(str)

    def __init__(self, source_type="image", source_path=None, camera_index=0,
                 zone_ratios=(0.0, 0.0, 1.0, 1.0),
                 ocr_zone_ratios=None,
                 database=None, detection_mode="global"):
        super().__init__()
        self._stop_flag      = False
        self.source_type     = source_type
        self.source_path     = source_path
        self.camera_index    = camera_index
        self._mutex          = QMutex()
        self._zone_ratios    = zone_ratios
        # OCR zone: tuple (x1r, y1r, x2r, y2r) or None → use defaults
        self._ocr_zone_ratios = ocr_zone_ratios
        self.database        = database or {}
        self.detection_mode  = detection_mode

    def stop(self):
        self._stop_flag = True

    def set_zone_ratios(self, z):
        with QMutexLocker(self._mutex):
            self._zone_ratios = z

    def get_zone_ratios(self):
        with QMutexLocker(self._mutex):
            return self._zone_ratios

    def set_ocr_zone_ratios(self, z):
        with QMutexLocker(self._mutex):
            self._ocr_zone_ratios = z

    def get_ocr_zone_ratios(self):
        with QMutexLocker(self._mutex):
            return self._ocr_zone_ratios

    def _open_source(self):
        if self.source_type == "camera":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        else:
            if not self.source_path or not os.path.exists(self.source_path):
                self.error_signal.emit(f"❌ Fichier introuvable : {self.source_path}")
                return None
            return cv2.VideoCapture(self.source_path)

    def run(self):
        try:
            from paddleocr import PaddleOCR
            ocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        except Exception as e:
            self.error_signal.emit(f"❌ PaddleOCR introuvable : {e}")
            return

        detections     = {}
        ocr_detections = {}
        ocr_history    = deque(maxlen=8)
        last_ocr_time  = 0
        stable_text    = ""
        start_global   = time.time()
        color_index    = 0
        label_colors   = {}

        do_hog = self.detection_mode in ("telltales", "global")
        do_ocr = self.detection_mode in ("ocr", "global")

        def _most_common(texts):
            texts = [t for t in texts if t.strip()]
            return Counter(texts).most_common(1)[0][0] if texts else ""

        def _extract_ocr(result):
            parts = []
            if not result:
                return ""
            lines = result[0] if (isinstance(result, list) and len(result) == 1
                                  and isinstance(result[0], list) and result[0]
                                  and isinstance(result[0][0], list)) else result
            for line in lines:
                if not line:
                    continue
                if isinstance(line, list) and len(line) >= 2:
                    second = line[1]
                    text   = second[0] if isinstance(second, (list, tuple)) and second else None
                    if isinstance(text, (list, tuple)) and text:
                        text = text[0]
                    if text:
                        parts.append(str(text).strip())
            return " ".join(parts).strip().upper()

        def _is_valid(text):
            return len(text) >= MIN_MSG_LENGTH and len(text.split()) >= 2 and sum(c.isalpha() for c in text) >= 5

        def _register_ocr(text, now):
            best_match, best_score = None, 0
            for existing in list(ocr_detections.keys()):
                score = (1.0 if existing in text or text in existing
                         else SequenceMatcher(None, text, existing).ratio())
                if score > best_score:
                    best_score = score; best_match = existing
            if best_match and best_score >= 0.85:
                if len(text) > len(best_match):
                    ocr_detections[text] = ocr_detections.pop(best_match)
                    ocr_detections[text]["last"] = now
                else:
                    ocr_detections[best_match]["last"] = now
            else:
                if text not in ocr_detections:
                    ocr_detections[text] = {"first": now, "last": now}
                else:
                    ocr_detections[text]["last"] = now

        def _register_detection(frame, sym, name, score, now):
            nonlocal color_index
            x, y, w, h = sym["bbox"]
            icon_path   = get_icon_path(name)
            if name not in detections:
                if name not in label_colors:
                    label_colors[name] = color_index % len(TELLTALE_COLORS)
                    color_index += 1
                img_path = icon_path if icon_path else os.path.join(IMAGE_FOLDER, f"{name}_{int(now)}.png")
                if not icon_path:
                    crop = frame[y:y + h, x:x + w]
                    if crop.size > 0:
                        cv2.imwrite(img_path, crop)
                detections[name] = {"first": now, "last": now, "conf": [float(score)], "image": img_path}
            else:
                detections[name]["last"] = now
                detections[name]["conf"].append(float(score))
                if icon_path:
                    detections[name]["image"] = icon_path

        def _draw_label(display, x, y, bw, bh, label):
            fs    = 0.45
            thick = 1
            (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
            pad = 4
            ly = y - 6 if y > lh + 12 else y + bh + lh + 6
            cv2.rectangle(display,
                          (x, ly - lh - pad),
                          (x + lw + pad * 2, ly + baseline + 2),
                          (0, 0, 0), -1)
            cv2.rectangle(display,
                          (x, ly - lh - pad),
                          (x + lw + pad * 2, ly + baseline + 2),
                          (0, 255, 0), 1)
            cv2.putText(display, label,
                        (x + pad, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (0, 255, 80), thick, cv2.LINE_AA)

        def _process_frame(frame):
            nonlocal last_ocr_time, stable_text
            display = frame.copy()
            H, W    = frame.shape[:2]
            zone    = self.get_zone_ratios()
            now     = time.time()

            # ── Détection HOG ─────────────────────────────────────────────────
            if do_hog:
                dbg  = display if DEBUG_DETECTION else None
                syms = extract_symbols(frame, zone, debug_frame=dbg)
                all_matches = [match_hog(s['roi_gray'], self.database) for s in syms]

                for sym, matches in zip(syms, all_matches):
                    x, y, bw, bh = sym['bbox']
                    is_small = sym.get('small', False)

                    if is_reliable_match(matches, is_small):
                        score, name = matches[0]
                        _register_detection(frame, sym, name, score, now)
                        cv2.rectangle(display, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
                        label = f"{name}  {score:.0%}"
                        _draw_label(display, x, y, bw, bh, label)
                    else:
                        cv2.rectangle(display, (x, y), (x + bw, y + bh), (80, 80, 80), 1)
                        if matches:
                            nm_score, nm_name = matches[0]
                            nm_txt = f"{nm_name[:10]} {nm_score:.0%}"
                            cv2.putText(display, nm_txt, (x, y - 2),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (120, 120, 120), 1)

            # Zone telltale active (jaune)
            x1r, y1r, x2r, y2r = zone
            zx1, zy1 = int(W * x1r), int(H * y1r)
            zx2, zy2 = int(W * x2r), int(H * y2r)
            cv2.rectangle(display, (zx1, zy1), (zx2, zy2), (0, 200, 255), 2)
            cv2.putText(display, "Zone active", (zx1 + 4, zy1 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

            # ── OCR ───────────────────────────────────────────────────────────
            if do_ocr:
                # Utiliser la zone OCR manuelle si définie, sinon les ratios par défaut
                ocr_zone = self.get_ocr_zone_ratios()
                if ocr_zone is not None:
                    ox1 = int(W * ocr_zone[0]); oy1 = int(H * ocr_zone[1])
                    ox2 = int(W * ocr_zone[2]); oy2 = int(H * ocr_zone[3])
                else:
                    ox1 = int(W * OCR_X1_RATIO_DEFAULT); oy1 = int(H * OCR_Y1_RATIO_DEFAULT)
                    ox2 = int(W * OCR_X2_RATIO_DEFAULT); oy2 = int(H * OCR_Y2_RATIO_DEFAULT)

                # Dessiner la zone OCR en BLEU
                cv2.rectangle(display, (ox1, oy1), (ox2, oy2), (255, 80, 0), 2)
                cv2.putText(display, "Zone OCR", (ox1 + 4, oy1 + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 130, 50), 1)

                roi_ocr = frame[oy1:oy2, ox1:ox2]
                if roi_ocr.size > 0 and now - last_ocr_time >= OCR_INTERVAL:
                    last_ocr_time = now
                    result        = ocr_engine.ocr(roi_ocr, cls=True)
                    detected_text = _extract_ocr(result)
                    if detected_text:
                        ocr_history.append(detected_text)
                        stable_text = _most_common(ocr_history)
                        if _is_valid(stable_text):
                            _register_ocr(stable_text, now)

            # ── PAS d'affichage du texte OCR sur la vidéo ─────────────────────
            # (supprimé intentionnellement)

            det_data = {
                lbl: {
                    "avg_conf":    round(sum(d["conf"]) / len(d["conf"]) * 100, 1),
                    "duration":    round(d["last"] - d["first"], 1),
                    "color_index": label_colors.get(lbl, 0),
                }
                for lbl, d in detections.items()
            }
            self.detections_upd.emit(det_data)
            self.ocr_update.emit(stable_text)
            self.frame_ready.emit(bgr_to_qimage(frame), bgr_to_qimage(display))

        # ── IMAGE STATIQUE ────────────────────────────────────────────────────
        if self.source_type == "image":
            frame = cv2.imread(self.source_path)
            if frame is None:
                self.error_signal.emit(f"❌ Impossible de lire l'image : {self.source_path}")
                return
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            _process_frame(frame)
            report_path = generate_excel_report(detections, ocr_detections, start_global)
            self.test_finished.emit(report_path)
            return

        # ── CAMÉRA / VIDÉO ────────────────────────────────────────────────────
        cap = self._open_source()
        if cap is None or not cap.isOpened():
            self.error_signal.emit("❌ Impossible d'ouvrir la source")
            return

        frame_count = 0
        self._stop_flag = False

        while not self._stop_flag:
            ret, frame = cap.read()
            if not ret:
                if self.source_type == "video":
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            frame_count += 1
            if frame_count % 2 == 0:
                _process_frame(frame)
            if self.source_type == "video":
                time.sleep(0.02)

        cap.release()
        report_path = generate_excel_report(detections, ocr_detections, start_global)
        self.test_finished.emit(report_path)


# ══════════════════════════════════════════════════════════════════════════════
#  DrawableImageLabel  ←  supporte deux zones : telltale (jaune) + OCR (bleu)
# ══════════════════════════════════════════════════════════════════════════════

class DrawableImageLabel(QLabel):
    zone_changed     = Signal(float, float, float, float)
    ocr_zone_changed = Signal(float, float, float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("image_zone")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumHeight(200)
        self.setText("[ Aucune image chargée ]")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Mode dessin : "none" | "telltale" | "ocr"
        self._draw_mode   = "none"
        self._origin      = QPoint()
        self._rect        = QRect()
        self._drawing     = False
        self._pixmap_rect = QRect()

        # Zones figées
        self._frozen_rect_telltale = QRect()
        self._frozen_rect_ocr      = QRect()

    def set_draw_mode(self, mode: str):
        """mode: 'none' | 'telltale' | 'ocr'"""
        self._draw_mode = mode
        self.setCursor(QCursor(Qt.CrossCursor if mode != "none" else Qt.ArrowCursor))
        self.update()

    def clear_telltale_zone(self):
        self._frozen_rect_telltale = QRect()
        self._rect = QRect()
        self.update()

    def clear_ocr_zone(self):
        self._frozen_rect_ocr = QRect()
        self._rect = QRect()
        self.update()

    def set_pixmap_scaled(self, pixmap: QPixmap):
        if pixmap.isNull():
            return
        w, h   = self.width(), self.height()
        scaled = pixmap.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        ox = (w - scaled.width())  // 2
        oy = (h - scaled.height()) // 2
        self._pixmap_rect = QRect(ox, oy, scaled.width(), scaled.height())
        self.setPixmap(scaled)

    def mousePressEvent(self, event):
        if self._draw_mode != "none" and event.button() == Qt.LeftButton:
            self._origin = event.pos()
            self._rect   = QRect(self._origin, QSize())
            self._drawing = True
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._draw_mode != "none" and self._drawing:
            self._rect = QRect(self._origin, event.pos()).normalized()
            self.update()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._draw_mode != "none" and self._drawing and event.button() == Qt.LeftButton:
            self._drawing = False
            final_rect = QRect(self._origin, event.pos()).normalized()
            self._rect = final_rect
            if self._draw_mode == "telltale":
                self._frozen_rect_telltale = final_rect
                self._emit_telltale_ratios()
            elif self._draw_mode == "ocr":
                self._frozen_rect_ocr = final_rect
                self._emit_ocr_ratios()
            self.update()
        else:
            super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)

        # Zone telltale (jaune)
        r_tl = self._rect if (self._drawing and self._draw_mode == "telltale") else self._frozen_rect_telltale
        if not r_tl.isNull() and not r_tl.isEmpty():
            painter.fillRect(r_tl, QColor(255, 200, 0, 40))
            painter.setPen(QPen(QColor(255, 200, 0), 2, Qt.DashLine))
            painter.drawRect(r_tl)
            sz = 6
            painter.setPen(QPen(QColor(255, 200, 0), 2, Qt.SolidLine))
            for corner in [r_tl.topLeft(), r_tl.topRight(), r_tl.bottomLeft(), r_tl.bottomRight()]:
                painter.drawRect(corner.x() - sz // 2, corner.y() - sz // 2, sz, sz)
            painter.setPen(QPen(QColor(255, 200, 0)))
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.drawText(r_tl.topLeft() + QPoint(4, -4), "Zone Telltales")

        # Zone OCR (bleu)
        r_ocr = self._rect if (self._drawing and self._draw_mode == "ocr") else self._frozen_rect_ocr
        if not r_ocr.isNull() and not r_ocr.isEmpty():
            painter.fillRect(r_ocr, QColor(50, 130, 255, 40))
            painter.setPen(QPen(QColor(50, 130, 255), 2, Qt.DashLine))
            painter.drawRect(r_ocr)
            sz = 6
            painter.setPen(QPen(QColor(50, 130, 255), 2, Qt.SolidLine))
            for corner in [r_ocr.topLeft(), r_ocr.topRight(), r_ocr.bottomLeft(), r_ocr.bottomRight()]:
                painter.drawRect(corner.x() - sz // 2, corner.y() - sz // 2, sz, sz)
            painter.setPen(QPen(QColor(100, 180, 255)))
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.drawText(r_ocr.topLeft() + QPoint(4, -4), "Zone OCR")

        # Zone en cours de dessin
        if self._drawing and not self._rect.isNull():
            color = QColor(255, 200, 0) if self._draw_mode == "telltale" else QColor(50, 130, 255)
            painter.setPen(QPen(color, 1, Qt.DotLine))
            painter.drawRect(self._rect)

        painter.end()

    def _emit_telltale_ratios(self):
        self._emit_ratios(self._frozen_rect_telltale, self.zone_changed)

    def _emit_ocr_ratios(self):
        self._emit_ratios(self._frozen_rect_ocr, self.ocr_zone_changed)

    def _emit_ratios(self, rect, signal):
        pr = self._pixmap_rect
        if pr.width() == 0 or pr.height() == 0:
            return
        x1 = max(0.0, (rect.left()   - pr.left()) / pr.width())
        y1 = max(0.0, (rect.top()    - pr.top())  / pr.height())
        x2 = min(1.0, (rect.right()  - pr.left()) / pr.width())
        y2 = min(1.0, (rect.bottom() - pr.top())  / pr.height())
        if x2 > x1 and y2 > y1:
            signal.emit(x1, y1, x2, y2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.pixmap() and not self.pixmap().isNull():
            pw = self.pixmap().width(); ph = self.pixmap().height()
            ox = (self.width()  - pw) // 2; oy = (self.height() - ph) // 2
            self._pixmap_rect = QRect(ox, oy, pw, ph)


# ══════════════════════════════════════════════════════════════════════════════
#  FENÊTRE PRINCIPALE
# ══════════════════════════════════════════════════════════════════════════════

class ClusterApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cluster Telltale Detection — HOG + OCR")
        self.setMinimumSize(1200, 680)
        self.resize(1280, 720)
        self.setStyleSheet(DARK_STYLESHEET)

        self._database           = {}
        self._detection_thread   = None
        self._last_report_path   = None
        self._manual_zone_ratios     = None   # Zone telltales
        self._manual_ocr_zone_ratios = None   # Zone OCR
        self._source_type        = "image"
        self._source_path        = None
        self._camera_index       = 0
        self._detection_mode     = "global"

        self._det_row_widgets   = {}
        self._right_row_widgets = {}

        self._database = load_database(DATABASE_PATH)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0); root.setSpacing(0)
        root.addWidget(self._build_left_panel(),   stretch=0)
        root.addWidget(self._build_center_panel(), stretch=1)
        root.addWidget(self._build_right_panel(),  stretch=0)

    # ══════════════════════════════════════════════════════════════════════════
    #  CONSTRUCTION PANNEAUX
    # ══════════════════════════════════════════════════════════════════════════

    def _build_left_panel(self):
        panel = QFrame(); panel.setObjectName("left_panel"); panel.setFixedWidth(230)
        lay = QVBoxLayout(panel); lay.setContentsMargins(10, 12, 10, 12); lay.setSpacing(8)

        self.btn_load_image = QPushButton("🖼  Charger Image")
        self.btn_load_image.setObjectName("btn_load_image"); self.btn_load_image.setFixedHeight(36)
        self.btn_load_image.clicked.connect(self._on_load_image)
        lay.addWidget(self.btn_load_image)

        self.btn_load_video = QPushButton("🎬  Charger Vidéo")
        self.btn_load_video.setObjectName("btn_load_video"); self.btn_load_video.setFixedHeight(36)
        self.btn_load_video.clicked.connect(self._on_load_video)
        lay.addWidget(self.btn_load_video)

        self.btn_start_cam = QPushButton("📷  Utiliser Caméra")
        self.btn_start_cam.setObjectName("btn_start_cam"); self.btn_start_cam.setFixedHeight(36)
        self.btn_start_cam.clicked.connect(self._on_use_camera)
        lay.addWidget(self.btn_start_cam)

        self.lbl_source = QLabel("Source : —")
        self.lbl_source.setStyleSheet(
            "background-color:#252550;border:1px solid #6666aa;"
            "border-radius:4px;padding:5px 8px;color:#9fd3ff;"
        )
        lay.addWidget(self.lbl_source)

        lay.addSpacing(6); self._add_sep(lay)

        lbl_det = QLabel("◆  TYPE DE DÉTECTION :")
        lbl_det.setStyleSheet("color:#ffc107;font-size:12px;font-weight:bold;")
        lay.addWidget(lbl_det)

        self._detection_type_group = QButtonGroup(self)
        self._detection_type_group.setExclusive(True)

        det_types = [
            ("🔔  Telltales",   "telltales", "#ffc107", "#3a2a00"),
            ("💬  Message OCR", "ocr",       "#3399ff", "#001530"),
            ("🔍  Test Global", "global",    "#28a745", "#0a2a10"),
        ]
        for btn_label, mode, border_c, bg_c in det_types:
            b = QPushButton(btn_label)
            b.setCheckable(True); b.setFixedHeight(36)
            b.setStyleSheet(
                f"QPushButton{{background-color:#252540;border:1px solid #333355;"
                f"border-radius:5px;padding:6px 10px;color:#9999bb;font-weight:bold;font-size:12px;}}"
                f"QPushButton:checked{{background-color:{bg_c};border:2px solid {border_c};color:{border_c};}}"
                f"QPushButton:hover{{background-color:#333355;border-color:{border_c};}}"
            )
            if mode == "global":
                b.setChecked(True)
            self._detection_type_group.addButton(b)
            b.clicked.connect(lambda checked, m=mode: self._on_detection_type_changed(m))
            lay.addWidget(b)

        self.lbl_db_badge = QLabel(
            f"✓ {len(self._database)} classes HOG" if self._database else "❌ DB HOG non chargée"
        )
        self.lbl_db_badge.setStyleSheet(
            "background-color:#1a2a1a;border:1px solid #336633;border-radius:4px;"
            "padding:3px 6px;color:#66cc88;font-size:10px;" if self._database else
            "background-color:#2a1a1a;border:1px solid #663333;border-radius:4px;"
            "padding:3px 6px;color:#cc6666;font-size:10px;"
        )
        lay.addWidget(self.lbl_db_badge)

        lay.addSpacing(6); self._add_sep(lay)

        # ── Zone Telltales (jaune) ────────────────────────────────────────────
        lbl_draw = QLabel("✏  ZONE TELLTALES (jaune) :")
        lbl_draw.setStyleSheet("color:#ffd700;font-size:11px;font-weight:bold;")
        lay.addWidget(lbl_draw)

        draw_row = QHBoxLayout(); draw_row.setSpacing(4)
        self.btn_draw_zone = QPushButton("✏ Dessiner")
        self.btn_draw_zone.setObjectName("btn_draw_zone"); self.btn_draw_zone.setCheckable(True)
        self.btn_draw_zone.setFixedHeight(28)
        self.btn_draw_zone.toggled.connect(self._on_draw_telltale_zone_toggled)
        draw_row.addWidget(self.btn_draw_zone)

        self.btn_clear_zone = QPushButton("✕ Effacer")
        self.btn_clear_zone.setObjectName("btn_clear_zone"); self.btn_clear_zone.setFixedHeight(28)
        self.btn_clear_zone.clicked.connect(self._on_clear_manual_zone)
        draw_row.addWidget(self.btn_clear_zone)
        lay.addLayout(draw_row)

        self.lbl_manual_zone = QLabel("⬜  Toute l'image (par défaut)")
        self.lbl_manual_zone.setStyleSheet(
            "background-color:#1e1e10;border:1px solid #555500;border-radius:4px;"
            "padding:3px 6px;color:#888855;font-size:10px;font-style:italic;"
        )
        lay.addWidget(self.lbl_manual_zone)

        lay.addSpacing(4); self._add_sep(lay)

        # ── Zone OCR (bleu) ───────────────────────────────────────────────────
        lbl_ocr_draw = QLabel("🔵  ZONE OCR (bleu) :")
        lbl_ocr_draw.setStyleSheet("color:#66aaff;font-size:11px;font-weight:bold;")
        lay.addWidget(lbl_ocr_draw)

        ocr_row = QHBoxLayout(); ocr_row.setSpacing(4)
        self.btn_draw_ocr_zone = QPushButton("✏ Dessiner")
        self.btn_draw_ocr_zone.setObjectName("btn_draw_ocr_zone")
        self.btn_draw_ocr_zone.setCheckable(True); self.btn_draw_ocr_zone.setFixedHeight(28)
        self.btn_draw_ocr_zone.toggled.connect(self._on_draw_ocr_zone_toggled)
        ocr_row.addWidget(self.btn_draw_ocr_zone)

        self.btn_clear_ocr_zone = QPushButton("✕ Effacer")
        self.btn_clear_ocr_zone.setObjectName("btn_clear_ocr_zone")
        self.btn_clear_ocr_zone.setFixedHeight(28)
        self.btn_clear_ocr_zone.clicked.connect(self._on_clear_ocr_zone)
        ocr_row.addWidget(self.btn_clear_ocr_zone)
        lay.addLayout(ocr_row)

        self.lbl_manual_ocr_zone = QLabel("⬜  Zone par défaut")
        self.lbl_manual_ocr_zone.setStyleSheet(
            "background-color:#0a0a20;border:1px solid #223366;border-radius:4px;"
            "padding:3px 6px;color:#446688;font-size:10px;font-style:italic;"
        )
        lay.addWidget(self.lbl_manual_ocr_zone)

        self.lbl_zone_active = QLabel("● Zone : Tout (défaut)")
        self.lbl_zone_active.setStyleSheet(
            "background-color:#252550;border:1px solid #6666aa;"
            "border-radius:4px;padding:5px 8px;color:#9999ff;font-size:11px;"
        )
        lay.addWidget(self.lbl_zone_active)

        lay.addStretch(); self._add_sep(lay)

        self.btn_lancer = QPushButton("▶  Lancer Analyse")
        self.btn_lancer.setObjectName("btn_lancer"); self.btn_lancer.setFixedHeight(42)
        self.btn_lancer.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.btn_lancer.clicked.connect(self._on_lancer_test)
        lay.addWidget(self.btn_lancer)

        self.btn_stop_test = QPushButton("⏹  Arrêter et Sauvegarder")
        self.btn_stop_test.setObjectName("btn_stop_test"); self.btn_stop_test.setFixedHeight(36)
        self.btn_stop_test.setVisible(False)
        self.btn_stop_test.clicked.connect(self._on_stop_test)
        lay.addWidget(self.btn_stop_test)

        self.btn_voir_rapport = QPushButton("📊  Voir Rapport Excel")
        self.btn_voir_rapport.setObjectName("btn_voir_rapport"); self.btn_voir_rapport.setFixedHeight(36)
        self.btn_voir_rapport.setVisible(False)
        self.btn_voir_rapport.clicked.connect(self._on_open_report)
        lay.addWidget(self.btn_voir_rapport)

        self.btn_debug = QPushButton("🔍  Mode Diagnostic")
        self.btn_debug.setCheckable(True); self.btn_debug.setFixedHeight(30)
        self.btn_debug.setStyleSheet(
            "QPushButton{background-color:#1a1a2e;border:1px solid #444466;"
            "border-radius:4px;color:#666688;font-size:11px;padding:4px 8px;}"
            "QPushButton:checked{background-color:#2a1a00;border:1px solid #ff8800;"
            "color:#ff8800;font-weight:bold;}"
            "QPushButton:hover{border-color:#6666aa;}"
        )
        self.btn_debug.toggled.connect(self._on_debug_toggled)
        lay.addWidget(self.btn_debug)

        return panel

    def _build_center_panel(self):
        panel = QFrame()
        lay   = QVBoxLayout(panel)
        lay.setContentsMargins(12, 8, 12, 8); lay.setSpacing(8)

        lbl = QLabel("Résultat Détection HOG + OCR")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color:#9999cc;font-size:12px;")
        lay.addWidget(lbl)

        self.img_detect = DrawableImageLabel()
        self.img_detect.zone_changed.connect(self._on_manual_zone_drawn)
        self.img_detect.ocr_zone_changed.connect(self._on_manual_ocr_zone_drawn)
        lay.addWidget(self.img_detect)

        det_frame = QFrame()
        det_frame.setStyleSheet("background-color:#141428;border:1px solid #2a2a40;border-radius:6px;")
        det_lay = QVBoxLayout(det_frame); det_lay.setContentsMargins(12, 10, 12, 10); det_lay.setSpacing(6)

        title = QLabel("Telltales Identifiés (HOG)")
        title.setStyleSheet(
            "font-size:13px;font-weight:bold;color:#e0e0e0;"
            "border:none;border-bottom:1px solid #2a2a40;padding-bottom:6px;"
        )
        det_lay.addWidget(title)

        hdr = QHBoxLayout()
        for txt, w in [("●", 18), ("Label", 0), ("Durée", 55), ("Conf.", 50)]:
            h = QLabel(txt); h.setStyleSheet("color:#9999cc;font-size:10px;font-weight:bold;border:none;")
            if w: h.setFixedWidth(w)
            hdr.addWidget(h)
            if w == 0: hdr.addStretch()
        det_lay.addLayout(hdr)
        self._add_sep(det_lay)

        self.det_scroll_content = QWidget(); self.det_scroll_content.setStyleSheet("background:transparent;")
        self.det_rows_layout = QVBoxLayout(self.det_scroll_content)
        self.det_rows_layout.setContentsMargins(0, 0, 0, 0); self.det_rows_layout.setSpacing(3)
        self.det_rows_layout.addStretch()

        scroll = QScrollArea(); scroll.setWidget(self.det_scroll_content)
        scroll.setWidgetResizable(True); scroll.setMaximumHeight(140)
        det_lay.addWidget(scroll)

        self.det_empty_lbl = QLabel("⏳  En attente de détection...")
        self.det_empty_lbl.setStyleSheet("color:#555577;font-size:11px;border:none;padding:8px 0;")
        self.det_empty_lbl.setAlignment(Qt.AlignCenter)
        det_lay.addWidget(self.det_empty_lbl)

        lay.addWidget(det_frame)
        return panel

    def _build_right_panel(self):
        panel = QFrame(); panel.setObjectName("right_panel"); panel.setFixedWidth(240)
        lay = QVBoxLayout(panel); lay.setContentsMargins(12, 12, 12, 12); lay.setSpacing(10)

        lbl_title = QLabel("Résultats")
        lbl_title.setStyleSheet("font-size:14px;font-weight:bold;color:#e0e0e0;")
        lay.addWidget(lbl_title)

        lay.addWidget(self._slbl("TELLTALES CONFIRMÉS :"))

        self.right_scroll_content = QWidget(); self.right_scroll_content.setStyleSheet("background:transparent;")
        self.right_rows_layout = QVBoxLayout(self.right_scroll_content)
        self.right_rows_layout.setContentsMargins(0, 0, 0, 0); self.right_rows_layout.setSpacing(4)
        self.right_rows_layout.addStretch()

        scroll_right = QScrollArea(); scroll_right.setWidget(self.right_scroll_content)
        scroll_right.setWidgetResizable(True); scroll_right.setMaximumHeight(200)
        lay.addWidget(scroll_right)

        self.right_empty_lbl = QLabel("Aucun résultat")
        self.right_empty_lbl.setStyleSheet(
            "color:#555577;font-size:11px;border:none;padding:8px 0;font-style:italic;"
        )
        self.right_empty_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.right_empty_lbl)

        self._add_sep(lay)
        lay.addWidget(self._slbl("MESSAGE OCR :"))

        self.ocr_label = QLabel("—")
        self.ocr_label.setStyleSheet(
            "background-color:#f0f0f5;color:#1a1a2e;border-radius:4px;"
            "padding:8px 10px;font-weight:bold;font-size:13px;"
        )
        self.ocr_label.setWordWrap(True)
        lay.addWidget(self.ocr_label)

        self._add_sep(lay)
        lay.addWidget(self._slbl("STATUT :"))

        self.status_frame = QFrame()
        self.status_frame.setStyleSheet(
            "background-color:#252540;border:2px solid #444466;border-radius:8px;padding:4px;"
        )
        sf = QVBoxLayout(self.status_frame); sf.setContentsMargins(6, 6, 6, 6); sf.setSpacing(2)

        self.lbl_statut_top = QLabel("STATUT")
        self.lbl_statut_top.setAlignment(Qt.AlignCenter)
        self.lbl_statut_top.setStyleSheet(
            "color:#9999cc;font-size:11px;font-weight:bold;letter-spacing:2px;border:none;"
        )
        self.lbl_statut_val = QLabel("EN ATTENTE")
        self.lbl_statut_val.setAlignment(Qt.AlignCenter)
        self.lbl_statut_val.setStyleSheet(
            "color:#aaaaaa;font-size:18px;font-weight:bold;letter-spacing:2px;border:none;"
        )
        sf.addWidget(self.lbl_statut_top); sf.addWidget(self.lbl_statut_val)
        lay.addWidget(self.status_frame)

        lay.addStretch()
        return panel

    # ══════════════════════════════════════════════════════════════════════════
    #  SLOTS
    # ══════════════════════════════════════════════════════════════════════════

    def _on_detection_type_changed(self, mode: str):
        self._detection_mode = mode
        labels = {"telltales": "🔔 Telltales", "ocr": "💬 OCR", "global": "🔍 Global"}
        self.lbl_zone_active.setText(f"● Mode : {labels.get(mode, mode)}")
        if self._detection_thread and self._detection_thread.isRunning():
            self._detection_thread.detection_mode = mode

    def _on_load_image(self):
        if self._detection_thread and self._detection_thread.isRunning():
            QMessageBox.warning(self, "En cours", "Arrêtez d'abord l'analyse en cours.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Choisir une image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;Tous (*.*)"
        )
        if not path:
            return
        self._source_type = "image"; self._source_path = path
        self.lbl_source.setText(f"Source : Image\n{os.path.basename(path)}")
        frame = cv2.imread(path)
        if frame is not None:
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            self.img_detect.set_pixmap_scaled(QPixmap.fromImage(bgr_to_qimage(frame)))

    def _on_load_video(self):
        if self._detection_thread and self._detection_thread.isRunning():
            QMessageBox.warning(self, "En cours", "Arrêtez d'abord l'analyse en cours.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Choisir une vidéo", "",
            "Vidéos (*.mp4 *.avi *.mov *.mkv *.wmv);;Tous (*.*)"
        )
        if not path:
            return
        self._source_type = "video"; self._source_path = path
        self.lbl_source.setText(f"Source : Vidéo\n{os.path.basename(path)}")
        QMessageBox.information(self, "Vidéo chargée", f"Prête :\n{path}")

    def _on_use_camera(self):
        if self._detection_thread and self._detection_thread.isRunning():
            QMessageBox.warning(self, "En cours", "Arrêtez d'abord l'analyse en cours.")
            return
        self._source_type = "camera"; self._source_path = None
        self.lbl_source.setText("Source : Caméra (index 0)")

    def _on_draw_telltale_zone_toggled(self, checked: bool):
        if checked:
            # Désactiver l'autre bouton
            self.btn_draw_ocr_zone.setChecked(False)
            self.img_detect.set_draw_mode("telltale")
            self.btn_draw_zone.setText("✏ Cliquer-glisser...")
        else:
            self.img_detect.set_draw_mode("none")
            self.btn_draw_zone.setText("✏ Dessiner")

    def _on_draw_ocr_zone_toggled(self, checked: bool):
        if checked:
            # Désactiver l'autre bouton
            self.btn_draw_zone.setChecked(False)
            self.img_detect.set_draw_mode("ocr")
            self.btn_draw_ocr_zone.setText("🔵 Cliquer-glisser...")
        else:
            self.img_detect.set_draw_mode("none")
            self.btn_draw_ocr_zone.setText("✏ Dessiner")

    def _on_manual_zone_drawn(self, x1r, y1r, x2r, y2r):
        self._manual_zone_ratios = (x1r, y1r, x2r, y2r)
        self.btn_draw_zone.setChecked(False)
        pct = lambda v: f"{v * 100:.0f}%"
        self.lbl_manual_zone.setText(f"📐 ({pct(x1r)},{pct(y1r)}) → ({pct(x2r)},{pct(y2r)})")
        self.lbl_manual_zone.setStyleSheet(
            "background-color:#252500;border:1px solid #ffd700;border-radius:4px;"
            "padding:3px 6px;color:#ffd700;font-size:10px;font-weight:bold;"
        )
        if self._detection_thread and self._detection_thread.isRunning():
            self._detection_thread.set_zone_ratios(self._manual_zone_ratios)

    def _on_manual_ocr_zone_drawn(self, x1r, y1r, x2r, y2r):
        self._manual_ocr_zone_ratios = (x1r, y1r, x2r, y2r)
        self.btn_draw_ocr_zone.setChecked(False)
        pct = lambda v: f"{v * 100:.0f}%"
        self.lbl_manual_ocr_zone.setText(f"🔵 ({pct(x1r)},{pct(y1r)}) → ({pct(x2r)},{pct(y2r)})")
        self.lbl_manual_ocr_zone.setStyleSheet(
            "background-color:#001530;border:1px solid #3399ff;border-radius:4px;"
            "padding:3px 6px;color:#66bbff;font-size:10px;font-weight:bold;"
        )
        if self._detection_thread and self._detection_thread.isRunning():
            self._detection_thread.set_ocr_zone_ratios(self._manual_ocr_zone_ratios)

    def _on_clear_manual_zone(self):
        self._manual_zone_ratios = None
        self.img_detect.clear_telltale_zone()
        self.lbl_manual_zone.setText("⬜  Toute l'image (par défaut)")
        self.lbl_manual_zone.setStyleSheet(
            "background-color:#1e1e10;border:1px solid #555500;border-radius:4px;"
            "padding:3px 6px;color:#888855;font-size:10px;font-style:italic;"
        )
        if self._detection_thread and self._detection_thread.isRunning():
            self._detection_thread.set_zone_ratios((0.0, 0.0, 1.0, 1.0))

    def _on_clear_ocr_zone(self):
        self._manual_ocr_zone_ratios = None
        self.img_detect.clear_ocr_zone()
        self.lbl_manual_ocr_zone.setText("⬜  Zone par défaut")
        self.lbl_manual_ocr_zone.setStyleSheet(
            "background-color:#0a0a20;border:1px solid #223366;border-radius:4px;"
            "padding:3px 6px;color:#446688;font-size:10px;font-style:italic;"
        )
        if self._detection_thread and self._detection_thread.isRunning():
            self._detection_thread.set_ocr_zone_ratios(None)

    def _on_lancer_test(self):
        if not self._database and self._detection_mode in ("telltales", "global"):
            QMessageBox.critical(self, "DB manquante", f"Base de données HOG introuvable :\n{DATABASE_PATH}")
            return
        if self._detection_thread and self._detection_thread.isRunning():
            QMessageBox.information(self, "Déjà actif", "Une analyse est déjà en cours.")
            return
        if self._source_type in ("image", "video") and not self._source_path:
            QMessageBox.warning(self, "Source manquante", "Chargez d'abord une image ou une vidéo.")
            return

        self._clear_results_ui()
        self.btn_lancer.setEnabled(False); self.btn_lancer.setText("Analyse en cours...")
        self.btn_stop_test.setVisible(True); self.btn_voir_rapport.setVisible(False)
        self._set_status("EN COURS", "#ffc107", "#4a3a00", "#ffc107")

        self._detection_thread = DetectionThread(
            source_type      = self._source_type,
            source_path      = self._source_path,
            camera_index     = self._camera_index,
            zone_ratios      = self._manual_zone_ratios or (0.0, 0.0, 1.0, 1.0),
            ocr_zone_ratios  = self._manual_ocr_zone_ratios,
            database         = self._database,
            detection_mode   = self._detection_mode,
        )
        self._detection_thread.frame_ready.connect(self._on_frame_ready)
        self._detection_thread.detections_upd.connect(self._on_detections_update)
        self._detection_thread.ocr_update.connect(self._on_ocr_update)
        self._detection_thread.test_finished.connect(self._on_test_finished)
        self._detection_thread.error_signal.connect(self._on_error)
        self._detection_thread.start()

    def _on_stop_test(self):
        if self._detection_thread and self._detection_thread.isRunning():
            self._detection_thread.stop()
            self.btn_stop_test.setVisible(False)
            self.btn_lancer.setText("Sauvegarde...")

    def _on_frame_ready(self, _orig: QImage, disp: QImage):
        self.img_detect.set_pixmap_scaled(QPixmap.fromImage(disp))

    def _on_detections_update(self, data: dict):
        if not data:
            self.det_empty_lbl.setVisible(True)
            self.right_empty_lbl.setVisible(True)
            for lbl in list(self._det_row_widgets.keys()):
                w = self._det_row_widgets.pop(lbl)
                self.det_rows_layout.removeWidget(w); w.deleteLater()
            for lbl in list(self._right_row_widgets.keys()):
                w = self._right_row_widgets.pop(lbl)
                self.right_rows_layout.removeWidget(w); w.deleteLater()
            return

        self.det_empty_lbl.setVisible(False)
        self.right_empty_lbl.setVisible(False)

        for lbl, info in data.items():
            color = TELLTALE_COLORS[info["color_index"]]
            dur   = info["duration"]
            conf  = info["avg_conf"]

            if lbl not in self._det_row_widgets:
                row = self._make_det_row(lbl, color, dur, conf)
                self.det_rows_layout.insertWidget(self.det_rows_layout.count() - 1, row)
                self._det_row_widgets[lbl] = row
            else:
                row_w    = self._det_row_widgets[lbl]
                dur_lbl  = row_w.findChild(QLabel, f"dur_{lbl}")
                conf_lbl = row_w.findChild(QLabel, f"conf_{lbl}")
                if dur_lbl:  dur_lbl.setText(f"{dur:.1f}s")
                if conf_lbl: conf_lbl.setText(f"{conf:.1f}%")

            if lbl not in self._right_row_widgets:
                row = self._make_right_row(lbl, color)
                self.right_rows_layout.insertWidget(self.right_rows_layout.count() - 1, row)
                self._right_row_widgets[lbl] = row

        nb = len(data)
        if nb == 0:
            self._set_status("OK",      "#33ff77", "#0a3a1a", "#28a745")
        elif nb <= 3:
            self._set_status("WARNING", "#ffcc00", "#4a3a00", "#ffc107")
        else:
            self._set_status("ACTIF",   "#3399ff", "#001a4a", "#3399ff")

    def _on_ocr_update(self, text: str):
        self.ocr_label.setText(text if text else "—")

    def _on_test_finished(self, report_path: str):
        self._last_report_path = report_path
        self.btn_lancer.setEnabled(True); self.btn_lancer.setText("▶  Lancer Analyse")
        self.btn_stop_test.setVisible(False); self.btn_voir_rapport.setVisible(True)
        self._set_status("TERMINÉ", "#33ff77", "#0a3a1a", "#28a745")
        QMessageBox.information(self, "✅ Analyse terminée", f"Rapport Excel :\n{report_path}")

    def _on_error(self, msg: str):
        self.btn_lancer.setEnabled(True); self.btn_lancer.setText("▶  Lancer Analyse")
        self.btn_stop_test.setVisible(False)
        self._set_status("ERREUR", "#ff3333", "#5a0a0a", "#dc3545")
        QMessageBox.critical(self, "❌ Erreur", msg)

    def _on_open_report(self):
        if not self._last_report_path or not os.path.exists(self._last_report_path):
            QMessageBox.warning(self, "Introuvable", "Aucun rapport disponible.")
            return
        import subprocess
        try:
            if sys.platform == "win32":    os.startfile(self._last_report_path)
            elif sys.platform == "darwin": subprocess.call(["open", self._last_report_path])
            else:                          subprocess.call(["xdg-open", self._last_report_path])
        except Exception as e:
            QMessageBox.critical(self, "Erreur", str(e))

    def _on_debug_toggled(self, checked: bool):
        global DEBUG_DETECTION
        DEBUG_DETECTION = checked
        status = "activé ⚠️" if checked else "désactivé"
        self.lbl_zone_active.setText(f"● Diagnostic : {status}")
        self.lbl_zone_active.setStyleSheet(
            "background-color:#2a1a00;border:1px solid #ff8800;"
            "border-radius:4px;padding:5px 8px;color:#ff8800;font-size:11px;"
            if checked else
            "background-color:#252550;border:1px solid #6666aa;"
            "border-radius:4px;padding:5px 8px;color:#9999ff;font-size:11px;"
        )

    def closeEvent(self, event):
        if self._detection_thread and self._detection_thread.isRunning():
            self._detection_thread.stop()
            self._detection_thread.wait(3000)
        event.accept()

    # ══════════════════════════════════════════════════════════════════════════
    #  HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    def _clear_results_ui(self):
        self.det_empty_lbl.setVisible(True)
        self.right_empty_lbl.setVisible(True)
        self.ocr_label.setText("—")
        for store, layout in [
            (self._det_row_widgets,  self.det_rows_layout),
            (self._right_row_widgets, self.right_rows_layout),
        ]:
            for lbl in list(store.keys()):
                w = store.pop(lbl); layout.removeWidget(w); w.deleteLater()

    def _make_det_row(self, label: str, color: str, duration: float, conf: float) -> QWidget:
        row_w = QWidget()
        row_w.setStyleSheet("background-color:#1e1e38;border-radius:4px;border:1px solid #2a2a46;")
        row_l = QHBoxLayout(row_w); row_l.setContentsMargins(8, 4, 8, 4); row_l.setSpacing(6)
        dot = QLabel("■"); dot.setStyleSheet(f"color:{color};font-size:14px;border:none;"); dot.setFixedWidth(18)
        row_l.addWidget(dot)
        name_lbl = QLabel(label)
        name_lbl.setStyleSheet("color:#00ff55;font-size:11px;font-weight:bold;border:none;")
        row_l.addWidget(name_lbl); row_l.addStretch()
        dur_lbl = QLabel(f"{duration:.1f}s"); dur_lbl.setObjectName(f"dur_{label}")
        dur_lbl.setFixedWidth(42); dur_lbl.setAlignment(Qt.AlignRight)
        dur_lbl.setStyleSheet("color:#aaaacc;font-size:10px;border:none;")
        row_l.addWidget(dur_lbl)
        conf_lbl = QLabel(f"{conf:.1f}%"); conf_lbl.setObjectName(f"conf_{label}")
        conf_lbl.setFixedWidth(48); conf_lbl.setAlignment(Qt.AlignRight)
        conf_lbl.setStyleSheet(f"color:{color};font-size:10px;font-weight:bold;border:none;")
        row_l.addWidget(conf_lbl)
        return row_w

    def _make_right_row(self, label: str, color: str) -> QWidget:
        row_w = QWidget()
        row_w.setStyleSheet("background-color:#1e1e38;border-radius:4px;border:1px solid #2a2a46;")
        row_l = QHBoxLayout(row_w); row_l.setContentsMargins(8, 4, 8, 4); row_l.setSpacing(6)
        dot = QLabel("●"); dot.setStyleSheet(f"color:{color};font-size:13px;border:none;"); dot.setFixedWidth(16)
        row_l.addWidget(dot)
        name_lbl = QLabel(label)
        name_lbl.setStyleSheet("color:#00ff55;font-size:11px;font-weight:bold;border:none;")
        row_l.addWidget(name_lbl); row_l.addStretch()
        check = QLabel("✓")
        check.setStyleSheet(
            "background-color:#28a745;color:white;border-radius:3px;"
            "padding:2px 6px;font-size:11px;font-weight:bold;border:none;"
        )
        row_l.addWidget(check)
        return row_w

    def _set_status(self, text, text_color, bg_color, border_color):
        self.status_frame.setStyleSheet(
            f"background-color:{bg_color};border:2px solid {border_color};border-radius:8px;padding:4px;"
        )
        self.lbl_statut_val.setText(text)
        self.lbl_statut_val.setStyleSheet(
            f"color:{text_color};font-size:20px;font-weight:bold;letter-spacing:3px;border:none;"
        )

    def _slbl(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("color:#9999cc;font-size:10px;font-weight:bold;letter-spacing:1px;")
        return lbl

    def _add_sep(self, layout):
        sep = QFrame(); sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color:#2a2a40;background-color:#2a2a40;border:none;max-height:1px;")
        layout.addWidget(sep)


# ══════════════════════════════════════════════════════════════════════════════
#  POINT D'ENTRÉE
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = ClusterApp()
    win.show()
    sys.exit(app.exec())