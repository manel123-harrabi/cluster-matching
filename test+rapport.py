import cv2
import numpy as np
import sys
import time
import mss
import os
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from openpyxl import Workbook
from openpyxl.drawing.image import Image
from openpyxl.styles import Font, PatternFill, Alignment
from paddleocr import PaddleOCR
from collections import deque, Counter
from difflib import SequenceMatcher


# ═══════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════
DATABASE_PATH = r"C:\Users\pc\Desktop\cluster matching\datasets(1)"
HOG_SIZE = (64, 64)

MATCH_THRESHOLD = 0.62
MIN_SCORE_GAP   = 0.10

# ── PETITS SYMBOLES : seuils très permissifs ──────────────────────────────────
MIN_AREA           = 80    # était 150 → capte les très petits symboles
MAX_AREA           = 40000
MIN_FOREGROUND_W   = 6     # était 8  → tolère largeur minimale 6px
MIN_FOREGROUND_H   = 6     # était 8  → tolère hauteur minimale 6px
SMALL_SYMBOL_THRESHOLD = 55  # était 50 → seuil élargi

# ── Filtres géométriques assouplis pour les petits ───────────────────────────
MIN_SOLIDITY      = 0.30   # était 0.35 → tolère plus de formes petites
MAX_ASPECT_RATIO  = 5.0    # était 4.0  → tolère symboles allongés
MIN_ASPECT_RATIO  = 0.20   # était 0.25 → tolère symboles plus étroits
MIN_FILL_RATIO    = 0.05   # était 0.08 → tolère zones moins remplies

IMAGE_FOLDER = "detected_symbols"
REPORT_FOLDER = "reports"
ICON_FOLDER = r"C:\Users\pc\Desktop\cluster matching\telltale_icons"

os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# ═══════════════════════════════════════════
# PARAMETRES OCR
# ═══════════════════════════════════════════
ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

ocr_history    = deque(maxlen=8)
ocr_interval   = 0.25
last_ocr_time  = 0
stable_text    = ""
ocr_detections = {}
MIN_MSG_LENGTH = 6

OCR_X1_RATIO = 0.03
OCR_Y1_RATIO = 0.32
OCR_X2_RATIO = 0.62
OCR_Y2_RATIO = 0.63

# ═══════════════════════════════════════════
# VARIABLES GLOBALES
# ═══════════════════════════════════════════
detections   = {}
start_global = None

# ── Couleurs HSV : plages optimisées pour détecter les petits symboles ────────
# La clé : saturation et luminosité min réduites pour capter les teintes ternes
COLORS_HSV = {
    'yellow': [(np.array([15,  80, 100]), np.array([38, 255, 255]))],
    # sat min 80 (était 100) → capte jaune terne des petits symboles
    'orange': [(np.array([8,  100, 100]), np.array([15, 255, 255]))],
    'red':    [(np.array([0,   80,  80]), np.array([10, 255, 255])),
               (np.array([168, 80,  80]), np.array([180,255, 255]))],
    # sat min 80 (était 120) → capte rouge terne
    'green':  [(np.array([38,  60,  60]), np.array([88, 255, 255]))],
    # sat min 60 (était 80) → capte vert terne (ECO, flèches)
    'blue':   [(np.array([95,  60,  60]), np.array([135,255, 255]))],
    # sat min 60 (était 80) → capte bleu terne
    'white':  [(np.array([0,   0,  200]), np.array([180, 25, 255]))],
    # luminosité min 200, sat max 25 → blanc pur seulement (pas les chiffres)
    'cyan':   [(np.array([85,  60,  60]), np.array([95, 255, 255]))],
    # nouvelle couleur : cyan (certains telltales bleu-vert)
}

BOX_COLOR   = (255, 255, 255)
BOX_THICK   = 1
LABEL_COLOR = (255, 255, 255)

_SKIN_LO = np.array([0,  30,  60])
_SKIN_HI = np.array([20, 170, 255])

_HOG   = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))


# ═══════════════════════════════════════════
# OUTILS PRETRAITEMENT HOG
# ═══════════════════════════════════════════

def upscale_if_small(gray):
    """
    Upscale adaptatif renforcé :
    - < 15px  → ×4 (très très petit)
    - < 25px  → ×3
    - < 55px  → ×2
    """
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
    """Pad adaptatif proportionnel à la taille du crop."""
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

    padded = cv2.copyMakeBorder(
        cropped, pad, pad, pad, pad,
        cv2.BORDER_CONSTANT, value=0
    )

    return cv2.resize(padded, HOG_SIZE, interpolation=cv2.INTER_AREA)


def hog_vector(img_gray):
    norm_img = normalize_symbol(img_gray)
    if norm_img is None:
        return None

    feat = _HOG.compute(norm_img).flatten()
    norm = np.linalg.norm(feat)

    return feat / (norm + 1e-8)


def is_skin(roi_bgr):
    if roi_bgr.size == 0:
        return False

    hsv  = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv, _SKIN_LO, _SKIN_HI)

    return cv2.countNonZero(skin) / max(skin.size, 1) > 0.45


# ═══════════════════════════════════════════
# FILTRE CHIFFRES / TEXTE (amélioré)
# ═══════════════════════════════════════════
def is_digit_or_text(gray):
    """
    Rejette les chiffres et textes isolés.
    Pour les très petits symboles on est plus tolérant
    car les filtres agressifs élimineraient de vrais telltales.
    """
    if gray is None or gray.size == 0:
        return False

    h, w = gray.shape[:2]

    # Très petit symbole → on fait confiance au masque couleur
    # et on n'applique pas les filtres stricts qui élimineraient de vrais telltales
    if w < 20 or h < 20:
        return False

    aspect = w / (h + 1e-6)

    _, bw  = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # ── Filtre 1 : chiffres étroits (1, 7, l, I) ──────────────────────────
    if aspect < 0.55 and h > 20:
        if len(cnts) == 1:
            cnt  = cnts[0]
            area = cv2.contourArea(cnt)
            hull = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
            if area / hull > 0.72:
                return True

    # ── Filtre 2 : chiffres ronds (0, 6, 8, 9) ────────────────────────────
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

    # ── Filtre 3 : taux de remplissage suspect ─────────────────────────────
    fill = cv2.countNonZero(bw) / (h * w + 1e-6)
    if fill < 0.04 or fill > 0.94:
        return True

    # ── Filtre 4 : chiffre flottant sans contact avec les bords ───────────
    if h > 20 and w > 15:
        border_mask   = np.zeros_like(bw)
        cv2.rectangle(border_mask, (0, 0), (w - 1, h - 1), 255, 2)
        border_pixels = cv2.countNonZero(cv2.bitwise_and(bw, border_mask))
        if border_pixels < 4:
            return True

    # ── Filtre 5 : un seul contour très convexe de taille modérée ─────────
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


# ═══════════════════════════════════════════
# MASQUE COULEUR AMELIORE POUR PETITS SYMBOLES
# ═══════════════════════════════════════════
def build_color_mask(hsv):
    """
    Masque couleur avec deux passes morphologiques :
    - Passe 1 (kernel petit k3) : préserve les petits symboles
    - Passe 2 (kernel moyen k5) : ferme les trous sans écraser les petits
    Avant : k7 (7×7) écrasait les petits symboles < 30px
    """
    mask = np.zeros(hsv.shape[:2], np.uint8)

    for ranges in COLORS_HSV.values():
        for lo, hi in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))

    # ── CORRECTION CLÉE : kernels plus petits pour ne pas écraser les petits ──
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # Ouverture légère : supprime bruit ponctuel sans toucher les petits symboles
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k2)
    # Fermeture modérée : comble les trous internes
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    # Dilatation légère : relie les pixels proches des petits symboles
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

    x1 = ox + int(xs.min())
    y1 = oy + int(ys.min())
    x2 = ox + int(xs.max())
    y2 = oy + int(ys.max())

    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(W, x2 + pad)
    y2 = min(H, y2 + pad)

    return x1, y1, x2, y2


def nms(symbols, iou_thr=0.35):
    if not symbols:
        return []

    boxes = [
        (
            s['bbox'][0],
            s['bbox'][1],
            s['bbox'][0] + s['bbox'][2],
            s['bbox'][1] + s['bbox'][3]
        )
        for s in symbols
    ]

    areas = [s['area'] for s in symbols]
    order = sorted(range(len(areas)), key=lambda i: areas[i], reverse=True)
    keep  = []

    while order:
        i = order.pop(0)
        keep.append(i)
        remaining = []

        for j in order:
            ix1 = max(boxes[i][0], boxes[j][0])
            iy1 = max(boxes[i][1], boxes[j][1])
            ix2 = min(boxes[i][2], boxes[j][2])
            iy2 = min(boxes[i][3], boxes[j][3])

            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = areas[i] + areas[j] - inter + 1e-6

            if inter / union <= iou_thr:
                remaining.append(j)

        order = remaining

    return [symbols[i] for i in keep]


# ═══════════════════════════════════════════
# EXTRACTION SYMBOLES (pipeline double)
# ═══════════════════════════════════════════
def extract_symbols(frame):
    """
    Pipeline double :
    - Passe normale  : détecte les symboles standards
    - Passe petits   : re-scan avec seuils encore plus bas
    Les deux listes sont fusionnées puis dédupliquées par NMS.
    """
    H, W = frame.shape[:2]

    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    color_mask = build_color_mask(hsv)

    # ── Calcul des zones OCR à exclure ────────────────────────────────────
    ocr_x1 = int(W * OCR_X1_RATIO)
    ocr_y1 = int(H * OCR_Y1_RATIO)
    ocr_x2 = int(W * OCR_X2_RATIO)
    ocr_y2 = int(H * OCR_Y2_RATIO)

    cnts, _ = cv2.findContours(
        color_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    syms = []

    for cnt in cnts:
        area = cv2.contourArea(cnt)

        if not (MIN_AREA <= area <= MAX_AREA):
            continue

        if is_needle(cnt, area):
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)

        aspect = bw / (bh + 1e-6)

        if not (MIN_ASPECT_RATIO <= aspect <= MAX_ASPECT_RATIO):
            continue

        hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
        solidity  = area / hull_area

        if solidity < MIN_SOLIDITY:
            continue

        roi_mask = color_mask[y:y + bh, x:x + bw]
        fill     = cv2.countNonZero(roi_mask) / (bw * bh + 1e-6)

        if fill < MIN_FILL_RATIO:
            continue

        roi_bgr = frame[y:y + bh, x:x + bw]

        if is_skin(roi_bgr):
            continue

        # ── Exclure la zone OCR ────────────────────────────────────────────
        cx = x + bw // 2
        cy = y + bh // 2
        if ocr_x1 <= cx <= ocr_x2 and ocr_y1 <= cy <= ocr_y2:
            continue

        pad_search = 4  # réduit (était 6) pour ne pas fusionner petits symboles
        sx = max(0, x - pad_search)
        sy = max(0, y - pad_search)
        ex = min(W, x + bw + pad_search)
        ey = min(H, y + bh + pad_search)

        gray_patch = gray[sy:ey, sx:ex]

        tight = tight_bbox_from_shape(gray_patch, sx, sy, W, H, pad=1)

        if tight is None:
            tight = (x, y, x + bw, y + bh)

        x1, y1, x2, y2 = tight

        bw_f = x2 - x1
        bh_f = y2 - y1

        if bw_f < MIN_FOREGROUND_W or bh_f < MIN_FOREGROUND_H:
            continue

        roi_gray_final = gray[y1:y2, x1:x2]

        if is_digit_or_text(roi_gray_final):
            continue

        is_small = bw_f < SMALL_SYMBOL_THRESHOLD or bh_f < SMALL_SYMBOL_THRESHOLD

        syms.append({
            'bbox':     (x1, y1, bw_f, bh_f),
            'roi_gray': roi_gray_final,
            'area':     area,
            'small':    is_small,
        })

    return nms(syms)


# ═══════════════════════════════════════════
# FONCTIONS OCR
# ═══════════════════════════════════════════
def most_common_text(texts):
    texts = [t for t in texts if t.strip()]
    if not texts:
        return ""
    return Counter(texts).most_common(1)[0][0]


def extract_text_from_paddle(result):
    text_parts = []

    if not result:
        return ""

    if (
        isinstance(result, list)
        and len(result) == 1
        and isinstance(result[0], list)
        and result[0]
        and isinstance(result[0][0], list)
    ):
        maybe_lines = result[0]
    else:
        maybe_lines = result

    for line in maybe_lines:
        if not line:
            continue

        if isinstance(line, list) and len(line) >= 2:
            second = line[1]

            if isinstance(second, (list, tuple)) and len(second) >= 1:
                text = second[0]
            else:
                continue

            if isinstance(text, (list, tuple)) and len(text) > 0:
                text = text[0]

            text = str(text).strip()

            if text:
                text_parts.append(text)

    return " ".join(text_parts).strip().upper()


def is_valid_message(text):
    if len(text) < MIN_MSG_LENGTH:
        return False

    words = text.split()

    if len(words) < 2:
        return False

    alpha_chars = sum(c.isalpha() for c in text)
    if alpha_chars < 5:
        return False

    return True


def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()


def register_ocr_message(text, now):
    best_match = None
    best_score = 0

    for existing_msg in list(ocr_detections.keys()):
        if existing_msg in text or text in existing_msg:
            score = 1.0
        else:
            score = similarity(text, existing_msg)

        if score > best_score:
            best_score = score
            best_match = existing_msg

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


def process_ocr(frame, display):
    global last_ocr_time, stable_text

    h, w = frame.shape[:2]

    x1_roi = int(w * OCR_X1_RATIO)
    y1_roi = int(h * OCR_Y1_RATIO)
    x2_roi = int(w * OCR_X2_RATIO)
    y2_roi = int(h * OCR_Y2_RATIO)

    roi = frame[y1_roi:y2_roi, x1_roi:x2_roi]

    cv2.rectangle(display, (x1_roi, y1_roi), (x2_roi, y2_roi), (255, 0, 0), 2)

    now = time.time()

    if roi.size > 0 and now - last_ocr_time >= ocr_interval:
        last_ocr_time = now

        result        = ocr.ocr(roi, cls=True)
        detected_text = extract_text_from_paddle(result)

        if detected_text:
            ocr_history.append(detected_text)
            stable_text = most_common_text(ocr_history)

            if is_valid_message(stable_text):
                register_ocr_message(stable_text, now)

    if stable_text:
        text_size = cv2.getTextSize(stable_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        text_x    = (display.shape[1] - text_size[0]) // 2

        cv2.putText(
            display, stable_text, (text_x, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA
        )

    return display


# ═══════════════════════════════════════════
# CHARGEMENT DATABASE
# ═══════════════════════════════════════════
def load_database(db_path):
    db   = Path(db_path)
    data = {}

    if not db.exists():
        print(f"[ERREUR] Database introuvable : {db_path}")
        return data

    for cls_dir in sorted(db.iterdir()):
        if not cls_dir.is_dir():
            continue

        vecs  = []
        files = sorted(cls_dir.glob("clahe_1.png"))

        if not files:
            print(f"[WARN] Pas de clahe_1.png dans {cls_dir.name}, ignorée")
            continue

        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            v = hog_vector(img)

            if v is not None:
                vecs.append(v)

        if vecs:
            data[cls_dir.name] = vecs

    n_classes   = len(data)
    n_templates = sum(len(v) for v in data.values())

    print(f"[DB] {n_classes} classes | {n_templates} templates | HOG précalculé ✓")

    return data


# ═══════════════════════════════════════════
# MATCHING
# ═══════════════════════════════════════════
def match_hog(roi_gray, database):
    h_roi = hog_vector(roi_gray)

    if h_roi is None:
        return []

    results = []
    for cname, vecs in database.items():
        scores    = sorted([float(np.dot(h_roi, v)) for v in vecs], reverse=True)
        top_scores = scores[:3]
        agg_score  = float(np.mean(top_scores))
        results.append((agg_score, cname))

    return sorted(results, reverse=True)


def is_reliable_match(matches, is_small=False):
    if not matches:
        return False

    best_score = matches[0][0]
    # Tolérance renforcée pour les petits symboles
    threshold  = MATCH_THRESHOLD - (0.04 if is_small else 0.0)

    if best_score < threshold:
        return False

    second_score = matches[1][0] if len(matches) > 1 else 0.0
    gap = MIN_SCORE_GAP - (0.03 if is_small else 0.0)

    if (best_score - second_score) < gap:
        return False

    return True


# ═══════════════════════════════════════════
# ICONE OFFICIELLE DU TELLTALE
# ═══════════════════════════════════════════
def get_icon_path(label):
    for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
        path = os.path.join(ICON_FOLDER, f"{label}{ext}")
        if os.path.exists(path):
            return path
    return None


# ═══════════════════════════════════════════
# ENREGISTRER DETECTION TELLTALE POUR EXCEL
# ═══════════════════════════════════════════
def register_detection(frame, sym, name, score):
    global detections

    now  = time.time()
    x, y, w, h = sym["bbox"]

    icon_path = get_icon_path(name)

    if icon_path is not None:
        image_path = icon_path
    else:
        crop = frame[y:y + h, x:x + w]

        if crop is None or crop.size == 0:
            return

        image_path = os.path.join(IMAGE_FOLDER, f"{name}_{int(now)}.png")
        cv2.imwrite(image_path, crop)

    if name not in detections:
        detections[name] = {
            "first": now, "last": now,
            "conf":  [float(score)], "image": image_path
        }
    else:
        detections[name]["last"] = now
        detections[name]["conf"].append(float(score))

        if icon_path is not None:
            detections[name]["image"] = icon_path


# ═══════════════════════════════════════════
# AFFICHAGE TELLTALES
# ═══════════════════════════════════════════
def draw_results(frame, syms, all_matches):
    out = frame.copy()

    for sym, matches in zip(syms, all_matches):
        x, y, bw, bh = sym['bbox']
        is_small = sym.get('small', False)

        if not is_reliable_match(matches, is_small):
            cv2.rectangle(out, (x, y), (x + bw, y + bh), (80, 80, 80), 1)
            continue

        score, name = matches[0]

        register_detection(frame, sym, name, score)

        cv2.rectangle(out, (x, y), (x + bw, y + bh), BOX_COLOR, BOX_THICK)

        label = f"{name}  {score:.0%}"
        fs    = 0.30 if is_small else 0.42   # texte encore plus petit pour petits

        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)

        ly = y - 4 if y > lh + 6 else y + bh + lh + 4

        overlay = out.copy()
        cv2.rectangle(overlay, (x, ly - lh - 3), (x + lw + 4, ly + 2), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)

        cv2.putText(
            out, label, (x + 2, ly),
            cv2.FONT_HERSHEY_SIMPLEX, fs, LABEL_COLOR, 1, cv2.LINE_AA
        )

    return out


# ═══════════════════════════════════════════
# HISTOGRAMME POUR EXCEL
# ═══════════════════════════════════════════
def create_histogram(labels, starts, ends, path, title="Timeline"):
    if len(labels) == 0:
        return

    data = sorted(zip(starts, labels, ends), key=lambda x: x[0])
    starts_sorted, labels_sorted, ends_sorted = zip(*data)
    durations = [e - s for s, e in zip(starts_sorted, ends_sorted)]

    fig, ax = plt.subplots(figsize=(14, max(6, len(labels_sorted) * 0.7)))
    colors  = plt.cm.tab20.colors

    for i, (label, start, duration) in enumerate(zip(labels_sorted, starts_sorted, durations)):
        color = colors[i % len(colors)]
        ax.barh(i, duration, left=start, color=color, edgecolor="black", linewidth=0.5)

        if duration > 2:
            ax.text(start + duration / 2, i, label,
                    ha="center", va="center", fontsize=7, fontweight="bold", color="white")
        else:
            ax.text(start + duration + 0.3, i, label,
                    ha="left", va="center", fontsize=7, fontweight="bold", color="black")

    ax.set_yticks(range(len(labels_sorted)))
    ax.set_yticklabels(labels_sorted, fontsize=8)
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.xaxis.grid(True, linestyle="--", alpha=0.5)

    for i, (start, end) in enumerate(zip(starts_sorted, ends_sorted)):
        ax.text(start, i + 0.38, f"{start:.1f}s", fontsize=6, color="gray")
        ax.text(end,   i + 0.38, f"{end:.1f}s",   fontsize=6, color="gray")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ═══════════════════════════════════════════
# RAPPORT EXCEL TELLTALES + OCR
# ═══════════════════════════════════════════
def generate_excel_report():
    if start_global is None:
        print("[INFO] Aucun temps de départ trouvé.")
        return

    wb  = Workbook()

    # ── FEUILLE 1 : TELLTALES ──────────────────────────────────────────────
    ws1 = wb.active
    ws1.title = "Telltales"

    headers_telltale = [
        "Label", "First Seen", "Last Seen",
        "Duration", "Avg Confidence", "Start(s)", "End(s)", "Image"
    ]
    ws1.append(headers_telltale)

    for col in range(1, 9):
        cell = ws1.cell(row=1, column=col)
        cell.font      = Font(bold=True, color="FFFFFF")
        cell.fill      = PatternFill("solid", fgColor="1F4E79")
        cell.alignment = Alignment(horizontal="center", vertical="center")

    ws1.row_dimensions[1].height     = 25
    ws1.column_dimensions["A"].width = 30
    ws1.column_dimensions["B"].width = 22
    ws1.column_dimensions["C"].width = 22
    ws1.column_dimensions["D"].width = 12
    ws1.column_dimensions["E"].width = 16
    ws1.column_dimensions["F"].width = 12
    ws1.column_dimensions["G"].width = 12
    ws1.column_dimensions["H"].width = 20

    timeline_labels = []
    timeline_starts = []
    timeline_ends   = []

    row_index = 2

    for label, data in detections.items():
        avg_conf = sum(data["conf"]) / len(data["conf"])
        first    = data["first"]
        last     = data["last"]
        duration = last - first
        start_s  = round(first - start_global, 2)
        end_s    = round(last  - start_global, 2)

        ws1.cell(row=row_index, column=1).value = label
        ws1.cell(row=row_index, column=2).value = str(datetime.fromtimestamp(first))
        ws1.cell(row=row_index, column=3).value = str(datetime.fromtimestamp(last))
        ws1.cell(row=row_index, column=4).value = round(duration, 2)
        ws1.cell(row=row_index, column=5).value = round(avg_conf, 2)
        ws1.cell(row=row_index, column=6).value = start_s
        ws1.cell(row=row_index, column=7).value = end_s

        if os.path.exists(data["image"]):
            img        = Image(data["image"])
            img.width  = 120
            img.height = 120
            ws1.row_dimensions[row_index].height = 95
            ws1.add_image(img, f"H{row_index}")

        if row_index % 2 == 0:
            for col in range(1, 8):
                ws1.cell(row=row_index, column=col).fill = PatternFill("solid", fgColor="D6E4F0")

        timeline_labels.append(label)
        timeline_starts.append(start_s)
        timeline_ends.append(end_s)

        row_index += 1

    if len(timeline_labels) > 0:
        hist_path = os.path.join(REPORT_FOLDER, "timeline_telltales.png")
        create_histogram(timeline_labels, timeline_starts, timeline_ends,
                         hist_path, title="Telltales Timeline")
        img        = Image(hist_path)
        img.width  = 900
        img.height = 450
        ws1.add_image(img, "J2")

    # ── FEUILLE 2 : OCR ALERT MESSAGES ────────────────────────────────────
    ws2 = wb.create_sheet(title="Alert Messages")

    headers_ocr = [
        "Message", "First Seen", "Last Seen",
        "Duration (s)", "Start(s)", "End(s)"
    ]
    ws2.append(headers_ocr)

    for col in range(1, 7):
        cell = ws2.cell(row=1, column=col)
        cell.font      = Font(bold=True, color="FFFFFF")
        cell.fill      = PatternFill("solid", fgColor="1F4E79")
        cell.alignment = Alignment(horizontal="center", vertical="center")

    ws2.row_dimensions[1].height     = 25
    ws2.column_dimensions["A"].width = 50
    ws2.column_dimensions["B"].width = 22
    ws2.column_dimensions["C"].width = 22
    ws2.column_dimensions["D"].width = 15
    ws2.column_dimensions["E"].width = 12
    ws2.column_dimensions["F"].width = 12

    ocr_timeline_labels = []
    ocr_timeline_starts = []
    ocr_timeline_ends   = []

    row_ocr = 2

    for message, data in ocr_detections.items():
        first    = data["first"]
        last     = data["last"]
        duration = round(last  - first, 2)
        start_s  = round(first - start_global, 2)
        end_s    = round(last  - start_global, 2)

        ws2.cell(row=row_ocr, column=1).value = message
        ws2.cell(row=row_ocr, column=2).value = str(datetime.fromtimestamp(first))
        ws2.cell(row=row_ocr, column=3).value = str(datetime.fromtimestamp(last))
        ws2.cell(row=row_ocr, column=4).value = duration
        ws2.cell(row=row_ocr, column=5).value = start_s
        ws2.cell(row=row_ocr, column=6).value = end_s

        if row_ocr % 2 == 0:
            for col in range(1, 7):
                ws2.cell(row=row_ocr, column=col).fill = PatternFill("solid", fgColor="D6E4F0")

        ws2.row_dimensions[row_ocr].height = 20

        ocr_timeline_labels.append(message)
        ocr_timeline_starts.append(start_s)
        ocr_timeline_ends.append(end_s)

        row_ocr += 1

    if len(ocr_timeline_labels) > 0:
        hist_ocr_path = os.path.join(REPORT_FOLDER, "timeline_alerts.png")
        create_histogram(ocr_timeline_labels, ocr_timeline_starts, ocr_timeline_ends,
                         hist_ocr_path, title="Alert Messages Timeline")
        img        = Image(hist_ocr_path)
        img.width  = 900
        img.height = 450
        ws2.add_image(img, "H2")

    report_path = os.path.join(
        REPORT_FOLDER,
        f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    )

    wb.save(report_path)
    print("✅ Rapport Excel généré :", report_path)


# ═══════════════════════════════════════════
# SELECTION ZONE
# ═══════════════════════════════════════════
def select_region():
    with mss.mss() as sct:
        monitor = sct.monitors[0]
        raw     = sct.grab(monitor)
        full    = cv2.cvtColor(np.array(raw, np.uint8), cv2.COLOR_BGRA2BGR)

    dark = (full * 0.3).astype(np.uint8)
    WIN  = "SELECTION - Dessine la zone du cluster - ENTREE=valider ESC=annuler"

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    state = {'drawing': False, 'p1': None, 'p2': None}

    def cb(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            state.update(drawing=True, p1=(x, y), p2=(x, y))
        elif event == cv2.EVENT_MOUSEMOVE and state['drawing']:
            state['p2'] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state.update(drawing=False, p2=(x, y))

    cv2.setMouseCallback(WIN, cb)

    H, W   = full.shape[:2]
    result = None

    while True:
        canvas = dark.copy()

        cv2.putText(canvas, "Dessine un rectangle sur la zone du cluster",
                    (W // 2 - 320, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 210, 255), 2)
        cv2.putText(canvas, "ENTREE = valider    ESC = annuler",
                    (W // 2 - 250, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (180, 180, 180), 1)

        if state['p1'] and state['p2']:
            x1, y1 = state['p1']
            x2, y2 = state['p2']
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            canvas[y1:y2, x1:x2] = full[y1:y2, x1:x2]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 210, 255), 2)

        cv2.imshow(WIN, canvas)
        k = cv2.waitKey(20) & 0xFF

        if k == 13 and state['p1'] and state['p2']:
            x1, y1 = state['p1']
            x2, y2 = state['p2']
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)

            if (x2 - x1) > 60 and (y2 - y1) > 60:
                result = {'left': x1, 'top': y1, 'width': x2 - x1, 'height': y2 - y1}
                break
        elif k == 27:
            break

    cv2.destroyAllWindows()
    cv2.waitKey(1)

    return result


def rects_overlap(ax, ay, aw, ah, bx, by, bw, bh):
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def find_safe_window_position(region, screen_w, screen_h, desired_w, desired_h):
    rx, ry = region['left'], region['top']
    rw, rh = region['width'], region['height']

    for s in [1.0, 0.85, 0.7, 0.55, 0.45]:
        ww = max(320, int(desired_w * s))
        wh = max(240, int(desired_h * s))

        positions = [
            (rx, ry + rh + 10), (rx, ry - wh - 10),
            (rx + rw + 10, ry), (rx - ww - 10, ry),
            (0, 0), (screen_w - ww - 10, 0),
            (0, screen_h - wh - 40), (screen_w - ww - 10, screen_h - wh - 40),
        ]

        for x, y in positions:
            x = max(0, min(x, screen_w - ww))
            y = max(0, min(y, screen_h - wh - 30))

            if not rects_overlap(x, y, ww, wh, rx, ry, rw, rh):
                return x, y, ww, wh

    return None


# ═══════════════════════════════════════════
# LIVE : TELLTALES + OCR
# ═══════════════════════════════════════════
def run_live(region, database):
    global start_global

    start_global = time.time()

    WIN = "Telltale + OCR Detection | Q=quitter S=sauvegarder"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    with mss.mss() as sct:
        monitor  = sct.monitors[0]
        screen_w = monitor["width"]
        screen_h = monitor["height"]

        placement = find_safe_window_position(
            region, screen_w, screen_h, region['width'], region['height']
        )

        if placement is None:
            win_x, win_y = 50, 50
            win_w = min(region['width'],  screen_w - 100)
            win_h = min(region['height'], screen_h - 100)
            overlay_mode = True
        else:
            win_x, win_y, win_w, win_h = placement
            overlay_mode = False

        cv2.resizeWindow(WIN, win_w, win_h)
        cv2.moveWindow(WIN, win_x, win_y)

        print("\n[LIVE] Détection Telltales + OCR démarrée")
        print("Q = quitter | S = sauvegarder image\n")

        last_output = None
        frame_count = 0

        while True:
            t0 = time.time()

            if not overlay_mode:
                wx, wy, ww, wh = cv2.getWindowImageRect(WIN)

                if rects_overlap(wx, wy, ww, wh,
                                 region['left'], region['top'],
                                 region['width'], region['height']):
                    placement = find_safe_window_position(
                        region, screen_w, screen_h, region['width'], region['height']
                    )

                    if placement is None:
                        overlay_mode = True
                        win_x, win_y = 50, 50
                        win_w = min(region['width'],  screen_w - 40)
                        win_h = min(region['height'], screen_h - 80)
                    else:
                        win_x, win_y, win_w, win_h = placement

                    cv2.resizeWindow(WIN, win_w, win_h)
                    cv2.moveWindow(WIN, win_x, win_y)
                    continue

            raw   = sct.grab(region)
            frame = cv2.cvtColor(np.array(raw, np.uint8), cv2.COLOR_BGRA2BGR)

            if frame.size == 0:
                continue

            frame_count += 1

            if frame_count % 2 == 0:
                syms        = extract_symbols(frame)
                all_matches = [match_hog(s['roi_gray'], database) for s in syms]
                output      = draw_results(frame, syms, all_matches)
                output      = process_ocr(frame, output)

                n_ok = sum(
                    1 for s, m in zip(syms, all_matches)
                    if is_reliable_match(m, s.get('small', False))
                )

                fps = 1.0 / max(time.time() - t0, 1e-4)

                cv2.putText(
                    output, f"FPS {fps:.1f} | {n_ok} telltale(s)",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 120), 1
                )

                last_output = output
            else:
                if last_output is None:
                    last_output = frame.copy()

            cv2.imshow(WIN, last_output)

            k = cv2.waitKey(1) & 0xFF

            if k in (ord('q'), 27):
                break
            elif k == ord('s'):
                fn = f"telltale_ocr_{int(time.time())}.png"
                cv2.imwrite(fn, last_output)
                print(f"[SAUVEGARDE] {fn}")

    cv2.destroyAllWindows()
    generate_excel_report()


# ═══════════════════════════════════════════
# IMAGE STATIQUE : TELLTALES + OCR
# ═══════════════════════════════════════════
def process_image(path, database, out_path=None):
    global start_global

    start_global = time.time()

    frame = cv2.imread(path)

    if frame is None:
        print(f"[ERREUR] Impossible de lire : {path}")
        return

    syms        = extract_symbols(frame)
    all_matches = [match_hog(s['roi_gray'], database) for s in syms]
    output      = draw_results(frame, syms, all_matches)
    output      = process_ocr(frame, output)

    print(f"\n[IMAGE] {path} -> {len(syms)} symbole(s) détecté(s)")

    for sym, matches in zip(syms, all_matches):
        is_small = sym.get('small', False)

        if is_reliable_match(matches, is_small):
            print(f"  ✓ {matches[0][1]:40s} {matches[0][0]:.0%}"
                  f"  {'[petit]' if is_small else ''}")
        elif matches:
            print(f"  ? non identifié  meilleur : {matches[0][1]} à {matches[0][0]:.0%}")

    if out_path:
        cv2.imwrite(out_path, output)
        print(f"[SAUVEGARDE] {out_path}")
    else:
        cv2.imshow("Telltale + OCR Detection", output)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    generate_excel_report()


# ═══════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════
def main():
    db_path  = sys.argv[3] if len(sys.argv) > 3 else DATABASE_PATH
    database = load_database(db_path)

    if not database:
        print("[ERREUR] Database vide.")
        sys.exit(1)

    if len(sys.argv) >= 2:
        out = sys.argv[2] if len(sys.argv) >= 3 else "output_detection.png"
        process_image(sys.argv[1], database, out)
        return

    print("\n[ETAPE 1] Sélectionne la zone du cluster...")
    region = select_region()

    if region is None:
        print("[INFO] Annulé.")
        return

    print("[ETAPE 2] Démarrage de la détection Telltales + OCR...")
    run_live(region, database)


if __name__ == "__main__":
    main()