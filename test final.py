import cv2
import numpy as np
import sys
import time
import mss
from pathlib import Path

# ═══════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════
DATABASE_PATH   = r"C:\Users\pc\Desktop\cluster matching\datasets(1)"
HOG_SIZE        = (64, 64)

MATCH_THRESHOLD = 0.58
MIN_SCORE_GAP   = 0.06

# ── Filtres de forme ─────────────────────────────────────────────────────────
MIN_AREA               = 200       # ↑ élimine petites taches (bruit, points)
MAX_AREA               = 40000
MIN_FOREGROUND_W       = 12
MIN_FOREGROUND_H       = 12
SMALL_SYMBOL_THRESHOLD = 40

# ── Filtres anti-chiffre / anti-aiguille ─────────────────────────────────────
MIN_SOLIDITY           = 0.25     # formes trop fragmentées = rejetées
MAX_ASPECT_RATIO       = 4.0      # aiguilles très allongées = rejetées
MIN_ASPECT_RATIO       = 0.25     # idem verticalement

# Remplissage minimum de la bbox (les chiffres isolés ont souvent fill faible)
MIN_FILL_RATIO         = 0.08

# ── Couleurs HSV des telltales (localisation) ─────────────────────────────────
# On cherche d'abord des régions colorées (jaune/rouge/vert/bleu/orange/blanc)
# puis on recalcule la bbox serrée sur la forme à l'intérieur.
COLORS_HSV = {
    'yellow': [(np.array([15, 100, 120]), np.array([38, 255, 255]))],
    'orange': [(np.array([8,  120, 120]), np.array([15, 255, 255]))],
    'red':    [(np.array([0,  120, 100]), np.array([10, 255, 255])),
               (np.array([168,120, 100]), np.array([180,255, 255]))],
    'green':  [(np.array([38,  80,  80]), np.array([88, 255, 255]))],
    'blue':   [(np.array([95,  80,  80]), np.array([135,255, 255]))],
    'white':  [(np.array([0,    0, 180]), np.array([180,  40, 255]))],
}

# Couleur du rectangle d'affichage : toujours blanc fin
BOX_COLOR    = (255, 255, 255)   # blanc
BOX_THICK    = 1                 # fine
LABEL_COLOR  = (255, 255, 255)   # texte blanc

_SKIN_LO = np.array([0,  30,  60])
_SKIN_HI = np.array([20, 170, 255])

_HOG   = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))


# ═══════════════════════════════════════════
# 1. OUTILS PRÉ-TRAITEMENT HOG
# ═══════════════════════════════════════════
def upscale_if_small(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    if w < SMALL_SYMBOL_THRESHOLD or h < SMALL_SYMBOL_THRESHOLD:
        return cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    return gray


def tight_crop_binary(bin_img: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(bin_img > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    if (x2 - x1 + 1) < MIN_FOREGROUND_W or (y2 - y1 + 1) < MIN_FOREGROUND_H:
        return None
    return bin_img[y1:y2 + 1, x1:x2 + 1]


def normalize_symbol(gray: np.ndarray) -> np.ndarray | None:
    if gray is None or gray.size == 0:
        return None
    gray = upscale_if_small(gray)
    g = cv2.resize(gray, HOG_SIZE)
    g = _CLAHE.apply(g)
    _, bin_img = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cropped = tight_crop_binary(bin_img)
    if cropped is None:
        return None
    pad = max(4, min(8, cropped.shape[0] // 6))
    padded = cv2.copyMakeBorder(cropped, pad, pad, pad, pad,
                                cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(padded, HOG_SIZE, interpolation=cv2.INTER_AREA)


def hog_vector(img_gray: np.ndarray) -> np.ndarray | None:
    norm_img = normalize_symbol(img_gray)
    if norm_img is None:
        return None
    feat = _HOG.compute(norm_img).flatten()
    norm = np.linalg.norm(feat)
    return feat / (norm + 1e-8)


def is_skin(roi_bgr: np.ndarray) -> bool:
    if roi_bgr.size == 0:
        return False
    hsv  = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv, _SKIN_LO, _SKIN_HI)
    return cv2.countNonZero(skin) / max(skin.size, 1) > 0.45


# ═══════════════════════════════════════════
# FILTRE ANTI-CHIFFRE  (basé sur la forme)
# ═══════════════════════════════════════════
def is_digit_or_text(gray: np.ndarray) -> bool:
    """
    Retourne True si le ROI ressemble à un chiffre ou du texte.
    Critères :
      - Trop peu de composantes connexes (chiffre isolé = 1 ou 2 blobs simples)
        associées à une solidity très haute (cercle/rectangle parfait)
      - Rapport hauteur/largeur trop "portrait" (chiffre debout)
      - Histogramme trop bimodal (fond noir + contour blanc = chiffre sur fond uni)
    """
    if gray is None or gray.size == 0:
        return False

    h, w = gray.shape[:2]
    aspect = w / (h + 1e-6)

    # Les chiffres sont souvent plus hauts que larges (aspect < 0.85)
    # et de taille modeste
    if aspect < 0.55 and h > 20:
        # Vérification supplémentaire : blob unique très solide = chiffre
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(cnts) == 1:
            cnt  = cnts[0]
            area = cv2.contourArea(cnt)
            hull = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
            if area / hull > 0.72:
                return True   # blob unique très solide + portrait → chiffre

    # Vérification générale : trop peu de contours internes (texte/chiffre simple)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # HOG normalisé : si très peu de pixels actifs → chiffre fin sur fond noir
    fill = cv2.countNonZero(bw) / (h * w + 1e-6)
    if fill < 0.06:
        return True

    return False


# ═══════════════════════════════════════════
# FILTRE ANTI-AIGUILLE
# ═══════════════════════════════════════════
def is_needle(cnt: np.ndarray, area: float) -> bool:
    """
    Détecte les aiguilles de jauge :
    - Très allongées (aspect >> 1 ou << 1)
    - Solidity très faible (forme fine et diagonale)
    - Ou ellipse très excentrique
    """
    _, (mw, mh), _ = cv2.minAreaRect(cnt)
    if mw == 0 or mh == 0:
        return False
    elongation = max(mw, mh) / (min(mw, mh) + 1e-6)
    if elongation > 5.0:      # très allongé → aiguille
        return True
    hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
    solidity  = area / hull_area
    if elongation > 3.0 and solidity < 0.35:
        return True
    return False


# ═══════════════════════════════════════════
# 2. CHARGEMENT DE LA DATABASE
# ═══════════════════════════════════════════
def load_database(db_path: str) -> dict:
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
# 3. MASQUE COULEUR — localise les régions
# ═══════════════════════════════════════════
def build_color_mask(hsv: np.ndarray) -> np.ndarray:
    """
    Masque HSV sur les couleurs typiques des telltales.
    UNIQUEMENT pour localiser les régions candidates.
    Le cadre final sera recalculé sur la forme.
    """
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for ranges in COLORS_HSV.values():
        for lo, hi in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))

    # Nettoyage : kernels petits pour ne pas fusionner deux symboles proches
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k3)   # bruit
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k7)   # trous internes
    return mask


# ═══════════════════════════════════════════
# 4. BBOX SERRÉE SUR LA FORME
# ═══════════════════════════════════════════
def tight_bbox_from_shape(gray_roi: np.ndarray,
                           ox: int, oy: int,
                           W: int, H: int,
                           pad: int = 2) -> tuple | None:
    """
    À partir du patch en niveaux de gris (extrait autour de la région colorée),
    recalcule la bbox serrée sur les pixels du symbole par contraste local.

    Retourne (x1, y1, x2, y2) absolus, ou None si rien trouvé.
    """
    if gray_roi is None or gray_roi.size == 0:
        return None

    # Amélioration contraste local
    clahe   = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_roi)

    # Seuillage Otsu → pixels du symbole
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


# ═══════════════════════════════════════════
# 5. NMS
# ═══════════════════════════════════════════
def nms(symbols: list, iou_thr: float = 0.35) -> list:
    if not symbols:
        return []
    boxes = [(s['bbox'][0], s['bbox'][1],
              s['bbox'][0] + s['bbox'][2],
              s['bbox'][1] + s['bbox'][3]) for s in symbols]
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
# 6. EXTRACTION DES SYMBOLES
# ═══════════════════════════════════════════
def extract_symbols(frame: np.ndarray) -> list:
    """
    Pipeline :
      1. Masque couleur HSV  → localise les régions candidates
      2. findContours sur le masque → bboxes grossières
      3. Filtre aiguille (elongation)
      4. Filtre aspect ratio / solidité
      5. tight_bbox_from_shape → recalcule bbox serrée sur la forme du symbole
      6. Filtre chiffre/texte sur le ROI final
      7. Filtre peau
    """
    H, W = frame.shape[:2]
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    color_mask = build_color_mask(hsv)

    cnts, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)

    syms = []
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if not (MIN_AREA <= area <= MAX_AREA):
            continue

        # ── Filtre aiguille ───────────────────────────────────────────────────
        if is_needle(cnt, area):
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)

        # ── Filtre aspect ratio ───────────────────────────────────────────────
        aspect = bw / (bh + 1e-6)
        if not (MIN_ASPECT_RATIO <= aspect <= MAX_ASPECT_RATIO):
            continue

        # ── Filtre solidité (formes trop fragmentées) ─────────────────────────
        hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
        solidity  = area / hull_area
        if solidity < MIN_SOLIDITY:
            continue

        # ── Filtre fill ratio dans la bbox du masque ──────────────────────────
        roi_mask = color_mask[y:y+bh, x:x+bw]
        fill = cv2.countNonZero(roi_mask) / (bw * bh + 1e-6)
        if fill < MIN_FILL_RATIO:
            continue

        # ── Filtre peau ───────────────────────────────────────────────────────
        roi_bgr = frame[y:y+bh, x:x+bw]
        if is_skin(roi_bgr):
            continue

        # ── Bbox serrée recalculée sur la FORME (pas la couleur) ─────────────
        # On extrait un patch gris légèrement élargi autour de la région colorée
        pad_search = 6
        sx = max(0, x - pad_search)
        sy = max(0, y - pad_search)
        ex = min(W, x + bw + pad_search)
        ey = min(H, y + bh + pad_search)
        gray_patch = gray[sy:ey, sx:ex]

        tight = tight_bbox_from_shape(gray_patch, sx, sy, W, H, pad=2)
        if tight is None:
            tight = (x, y, x+bw, y+bh)   # fallback bbox couleur

        x1, y1, x2, y2 = tight
        bw_f = x2 - x1
        bh_f = y2 - y1

        if bw_f < MIN_FOREGROUND_W or bh_f < MIN_FOREGROUND_H:
            continue

        # ── Filtre chiffre/texte sur le ROI final ─────────────────────────────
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
# 7. MATCHING HOG
# ═══════════════════════════════════════════
def match_hog(roi_gray: np.ndarray, database: dict) -> list:
    h_roi = hog_vector(roi_gray)
    if h_roi is None:
        return []
    results = [(max(float(np.dot(h_roi, v)) for v in vecs), cname)
               for cname, vecs in database.items()]
    return sorted(results, reverse=True)


def is_reliable_match(matches: list, is_small: bool = False) -> bool:
    if not matches:
        return False
    best_score = matches[0][0]
    threshold  = MATCH_THRESHOLD - (0.04 if is_small else 0.0)
    if best_score < threshold:
        return False
    second_score = matches[1][0] if len(matches) > 1 else 0.0
    gap = MIN_SCORE_GAP - (0.02 if is_small else 0.0)
    if (best_score - second_score) < gap:
        return False
    return True


# ═══════════════════════════════════════════
# 8. AFFICHAGE — cadre blanc fin uniquement
# ═══════════════════════════════════════════
def draw_results(frame: np.ndarray, syms: list, all_matches: list) -> np.ndarray:
    out = frame.copy()
    for sym, matches in zip(syms, all_matches):
        x, y, bw, bh = sym['bbox']
        is_small = sym.get('small', False)

        if not is_reliable_match(matches, is_small):
            # Symbole détecté mais non identifié → cadre gris très fin discret
            cv2.rectangle(out, (x, y), (x+bw, y+bh), (80, 80, 80), 1)
            continue

        score, name = matches[0]

        # ── Cadre blanc fin autour du symbole ─────────────────────────────────
        cv2.rectangle(out, (x, y), (x+bw, y+bh), BOX_COLOR, BOX_THICK)

        # ── Label blanc ───────────────────────────────────────────────────────
        label = f"{name}  {score:.0%}"
        fs    = 0.35 if is_small else 0.42
        (lw, lh), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)

        # Position label : au-dessus si place, sinon en-dessous
        ly = y - 4 if y > lh + 6 else y + bh + lh + 4

        # Fond semi-transparent noir derrière le texte pour lisibilité
        overlay = out.copy()
        cv2.rectangle(overlay, (x, ly - lh - 3), (x + lw + 4, ly + 2),
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)

        cv2.putText(out, label, (x + 2, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, LABEL_COLOR, 1, cv2.LINE_AA)

    return out


# ═══════════════════════════════════════════
# 9. SÉLECTION DE ZONE
# ═══════════════════════════════════════════
def select_region() -> dict | None:
    with mss.mss() as sct:
        monitor = sct.monitors[0]
        raw  = sct.grab(monitor)
        full = cv2.cvtColor(np.array(raw, np.uint8), cv2.COLOR_BGRA2BGR)

    dark = (full * 0.3).astype(np.uint8)
    WIN  = "SELECTION — Dessine la zone du cluster — ENTREE=valider ESC=annuler"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    state = {'drawing': False, 'p1': None, 'p2': None}

    def cb(event, x, y, flags, _):
        if   event == cv2.EVENT_LBUTTONDOWN:
            state.update(drawing=True,  p1=(x, y), p2=(x, y))
        elif event == cv2.EVENT_MOUSEMOVE and state['drawing']:
            state['p2'] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state.update(drawing=False, p2=(x, y))

    cv2.setMouseCallback(WIN, cb)
    H, W = full.shape[:2]
    result = None

    while True:
        canvas = dark.copy()
        cv2.putText(canvas, "Dessine un rectangle sur la zone du cluster",
                    (W//2-320, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 210, 255), 2)
        cv2.putText(canvas, "ENTREE = valider    ESC = annuler",
                    (W//2-250, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (180, 180, 180), 1)

        if state['p1'] and state['p2']:
            x1, y1 = state['p1']; x2, y2 = state['p2']
            x1, x2 = min(x1,x2), max(x1,x2)
            y1, y2 = min(y1,y2), max(y1,y2)
            canvas[y1:y2, x1:x2] = full[y1:y2, x1:x2]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 210, 255), 2)
            cv2.putText(canvas, f"{x2-x1}x{y2-y1} px", (x1, max(20, y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 210, 255), 1)

        cv2.imshow(WIN, canvas)
        k = cv2.waitKey(20) & 0xFF

        if k == 13 and state['p1'] and state['p2']:
            x1, y1 = state['p1']; x2, y2 = state['p2']
            x1, x2 = min(x1,x2), max(x1,x2)
            y1, y2 = min(y1,y2), max(y1,y2)
            if (x2-x1) > 60 and (y2-y1) > 60:
                result = {'left': x1, 'top': y1,
                          'width': x2-x1, 'height': y2-y1}
                break
        elif k == 27:
            break

    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return result


# ═══════════════════════════════════════════
# 10. ANTI-MIROIR
# ═══════════════════════════════════════════
def rects_overlap(ax, ay, aw, ah, bx, by, bw, bh):
    return not (ax+aw <= bx or bx+bw <= ax or ay+ah <= by or by+bh <= ay)


def find_safe_window_position(region, screen_w, screen_h, desired_w, desired_h):
    rx, ry, rw, rh = (region['left'], region['top'],
                      region['width'], region['height'])
    for s in [1.0, 0.85, 0.7, 0.55, 0.45]:
        ww = max(320, int(desired_w * s))
        wh = max(240, int(desired_h * s))
        for x, y in [
            (rx, ry+rh+10), (rx, ry-wh-10),
            (rx+rw+10, ry), (rx-ww-10, ry),
            (0, 0), (screen_w-ww-10, 0),
            (0, screen_h-wh-40), (screen_w-ww-10, screen_h-wh-40),
        ]:
            x = max(0, min(x, screen_w-ww))
            y = max(0, min(y, screen_h-wh-30))
            if not rects_overlap(x, y, ww, wh, rx, ry, rw, rh):
                return x, y, ww, wh
    return None


# ═══════════════════════════════════════════
# 11. LIVE
# ═══════════════════════════════════════════
def run_live(region: dict, database: dict):
    WIN = "Telltale Detection | Q=quitter S=sauvegarder"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    with mss.mss() as sct:
        monitor  = sct.monitors[0]
        screen_w = monitor["width"]
        screen_h = monitor["height"]

        placement = find_safe_window_position(
            region, screen_w, screen_h, region['width'], region['height'])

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

        print(f"\n[LIVE] ROI : {region['width']}x{region['height']} px")
        print(f"[LIVE] Fenêtre : x={win_x}, y={win_y}, w={win_w}, h={win_h}")
        print("Q = quitter | S = sauvegarder\n")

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
                        region, screen_w, screen_h,
                        region['width'], region['height'])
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

                n_ok = sum(1 for s, m in zip(syms, all_matches)
                           if is_reliable_match(m, s.get('small', False)))
                fps  = 1.0 / max(time.time() - t0, 1e-4)

                cv2.putText(output, f"FPS {fps:.1f} | {n_ok} telltale(s)",
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.50, (0, 255, 120), 1)
                last_output = output
            else:
                if last_output is None:
                    last_output = frame.copy()

            cv2.imshow(WIN, last_output)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('q'), 27):
                break
            elif k == ord('s'):
                fn = f"telltale_{int(time.time())}.png"
                cv2.imwrite(fn, last_output)
                print(f"[SAUVEGARDE] {fn}")

    cv2.destroyAllWindows()


# ═══════════════════════════════════════════
# 12. IMAGE STATIQUE
# ═══════════════════════════════════════════
def process_image(path: str, database: dict, out_path: str = None):
    frame = cv2.imread(path)
    if frame is None:
        print(f"[ERREUR] Impossible de lire : {path}"); return

    syms        = extract_symbols(frame)
    all_matches = [match_hog(s['roi_gray'], database) for s in syms]
    output      = draw_results(frame, syms, all_matches)

    print(f"\n[IMAGE] {path} -> {len(syms)} symbole(s) détecté(s)")
    for sym, matches in zip(syms, all_matches):
        is_small = sym.get('small', False)
        if is_reliable_match(matches, is_small):
            print(f"  ✓ {matches[0][1]:40s} {matches[0][0]:.0%}"
                  f"  {'[petit]' if is_small else ''}")
        elif matches:
            print(f"  ? non identifié"
                  f" (meilleur : {matches[0][1]} à {matches[0][0]:.0%})")

    if out_path:
        cv2.imwrite(out_path, output)
        print(f"[SAUVEGARDE] {out_path}")
    else:
        cv2.imshow("Telltale Detection", output)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ═══════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════
def main():
    db_path  = sys.argv[3] if len(sys.argv) > 3 else DATABASE_PATH
    database = load_database(db_path)
    if not database:
        print("[ERREUR] Database vide."); sys.exit(1)

    if len(sys.argv) >= 2:
        out = sys.argv[2] if len(sys.argv) >= 3 else "output_detection.png"
        process_image(sys.argv[1], database, out)
        return

    print("\n[ETAPE 1] Sélectionne la zone du cluster...")
    region = select_region()
    if region is None:
        print("[INFO] Annulé."); return

    print("[ETAPE 2] Démarrage de la détection...")
    run_live(region, database)


if __name__ == "__main__":
    main()