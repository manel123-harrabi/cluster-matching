"""
Telltale Symbol Matcher v6
==========================
CORRECTIONS MAJEURES vs v5 :
  1. Détection du rectangle de l'écran du téléphone (perspective warp)
  2. Masque couleur appliqué UNIQUEMENT dans le crop écran
  3. Extraction du plus grand composant connexe = symbole
  4. Resize avec padding pour garder les proportions
  5. Score de confiance plus strict (seuil HIGH = 0.72)
  6. Fallback intelligent si pas d'écran détecté

UTILISATION:
  python test_matching_v6.py              → caméra temps réel
  python test_matching_v6.py --image x.png → image statique
  python test_matching_v6.py --camera 1   → autre caméra
"""

import cv2
import numpy as np
import argparse
import time
from pathlib import Path

# ─────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────
DB_PATH     = r"C:\Users\pc\Desktop\cluster matching\database_processed"
TARGET_SIZE = (128, 128)
SCREEN_SIZE = (256, 256)

WEIGHTS = {
    "edge_template": 0.45,
    "hu_moments":    0.30,
    "hog":           0.25,
}

CONFIDENCE_THRESHOLDS = {"HIGH": 0.72, "MEDIUM": 0.52, "LOW": 0.35}
MIN_SCORE_DISPLAY     = 0.32
MIN_SYMBOL_PX         = 30

COLOR_HIGH   = (0, 220, 0)
COLOR_MEDIUM = (0, 165, 255)
COLOR_LOW    = (0, 0, 255)
COLOR_BG     = (10, 10, 10)
COLOR_YELLOW = (0, 230, 230)
COLOR_GRAY   = (130, 130, 130)


# ═══════════════════════════════════════════════════════════════════
#  ÉTAPE 1 : DÉTECTER L'ÉCRAN DU TÉLÉPHONE
# ═══════════════════════════════════════════════════════════════════

def order_points(pts):
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_screen(frame):
    fh, fw = frame.shape[:2]
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    med = np.median(blurred)
    lo  = max(0,   int(0.6 * med))
    hi  = min(255, int(1.4 * med))
    edges = cv2.Canny(blurred, lo, hi)

    k     = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, k, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    best_quad = None
    best_area = 0
    min_area  = 0.04 * fw * fh
    max_area  = 0.90 * fw * fh

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            if not cv2.isContourConvex(approx):
                continue
            pts  = approx.reshape(4, 2).astype(np.float32)
            rect = order_points(pts)
            w_top = np.linalg.norm(rect[1] - rect[0])
            w_bot = np.linalg.norm(rect[2] - rect[3])
            h_lft = np.linalg.norm(rect[3] - rect[0])
            h_rgt = np.linalg.norm(rect[2] - rect[1])
            avg_w = (w_top + w_bot) / 2
            avg_h = (h_lft + h_rgt) / 2
            if avg_w < 30 or avg_h < 30:
                continue
            ratio = avg_w / avg_h
            if ratio < 0.25 or ratio > 4.0:
                continue
            if area > best_area:
                best_area = area
                best_quad = pts

    if best_quad is None:
        return None, None

    rect   = order_points(best_quad)
    sw, sh = SCREEN_SIZE
    dst    = np.array([[0, 0], [sw-1, 0], [sw-1, sh-1], [0, sh-1]],
                      dtype=np.float32)
    M      = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(frame, M, (sw, sh))
    return warped, rect


def detect_screen_v2(frame):
    fh, fw = frame.shape[:2]
    gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    _, dark_mask = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN,  k)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    best_quad = None
    best_area = 0
    min_area  = 0.04 * fw * fh

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            if area > best_area:
                best_area = area
                best_quad = approx.reshape(4, 2).astype(np.float32)

    if best_quad is None:
        return None, None

    rect   = order_points(best_quad)
    sw, sh = SCREEN_SIZE
    dst    = np.array([[0, 0], [sw-1, 0], [sw-1, sh-1], [0, sh-1]],
                      dtype=np.float32)
    M      = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(frame, M, (sw, sh))
    return warped, rect


def get_screen_crop(frame):
    """
    Retourne (crop, corners, method) — toujours 3 valeurs.
    """
    crop, corners = detect_screen(frame)
    if crop is not None:
        return crop, corners, "contour"

    crop, corners = detect_screen_v2(frame)
    if crop is not None:
        return crop, corners, "dark"

    fh, fw = frame.shape[:2]
    mx, my = fw // 6, fh // 6
    crop   = frame[my:fh-my, mx:fw-mx]
    crop   = cv2.resize(crop, SCREEN_SIZE)
    return crop, None, "fallback"


# ═══════════════════════════════════════════════════════════════════
#  ÉTAPE 2 : EXTRAIRE LE SYMBOLE DANS LE CROP ÉCRAN
# ═══════════════════════════════════════════════════════════════════

def resize_with_padding(img, target_size):
    th, tw = target_size
    ih, iw = img.shape[:2]
    scale  = min(tw / iw, th / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    resized = cv2.resize(img, (nw, nh))
    out = np.zeros((th, tw), dtype=np.uint8)
    x0  = (tw - nw) // 2
    y0  = (th - nh) // 2
    out[y0:y0+nh, x0:x0+nw] = resized
    return out


def extract_symbol_from_screen(screen_crop):
    sh, sw = screen_crop.shape[:2]
    hsv    = cv2.cvtColor(screen_crop, cv2.COLOR_BGR2HSV)
    gray   = cv2.cvtColor(screen_crop, cv2.COLOR_BGR2GRAY)

    mask_yellow = cv2.inRange(hsv, (15, 60, 80),  (38, 255, 255))
    mask_orange = cv2.inRange(hsv, (5,  60, 80),  (18, 255, 255))
    mask_white  = cv2.inRange(hsv, (0,  0,  180), (180, 50, 255))
    mask_red1   = cv2.inRange(hsv, (0,  100, 100),(8,  255, 255))
    mask_red2   = cv2.inRange(hsv, (168,100, 100),(180,255, 255))

    mask_color  = cv2.bitwise_or(mask_yellow, mask_orange)
    mask_color  = cv2.bitwise_or(mask_color,  mask_white)
    mask_color  = cv2.bitwise_or(mask_color,  mask_red1)
    mask_color  = cv2.bitwise_or(mask_color,  mask_red2)

    bg_level = np.percentile(gray, 20)
    thresh   = max(80, bg_level + 60)
    _, mask_bright = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)

    mask = cv2.bitwise_or(mask_color, mask_bright)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask    = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8)

    results = []
    for lid in range(1, num_labels):
        area = stats[lid, cv2.CC_STAT_AREA]
        if area < 200:
            continue
        if area > 0.65 * sw * sh:
            continue

        lx = stats[lid, cv2.CC_STAT_LEFT]
        ly = stats[lid, cv2.CC_STAT_TOP]
        lw = stats[lid, cv2.CC_STAT_WIDTH]
        lh = stats[lid, cv2.CC_STAT_HEIGHT]

        ratio = lw / lh if lh > 0 else 0
        if ratio < 0.15 or ratio > 6.5:
            continue
        if lw < MIN_SYMBOL_PX or lh < MIN_SYMBOL_PX:
            continue

        pad = 10
        x1  = max(0,  lx - pad)
        y1  = max(0,  ly - pad)
        x2  = min(sw, lx + lw + pad)
        y2  = min(sh, ly + lh + pad)

        symbol_mask = np.zeros((sh, sw), dtype=np.uint8)
        symbol_mask[labels == lid] = 255
        crop_mask = symbol_mask[y1:y2, x1:x2]

        if crop_mask.size == 0:
            continue

        edges = cv2.Canny(crop_mask, 50, 150)
        k     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        edges = cv2.dilate(edges, k, iterations=1)
        shape = resize_with_padding(edges, TARGET_SIZE)

        crop_color = screen_crop[y1:y2, x1:x2]

        results.append({
            "shape":      shape,
            "box":        (x1, y1, x2-x1, y2-y1),
            "area":       area,
            "mask_crop":  crop_mask,
            "color_crop": crop_color,
        })

    results.sort(key=lambda r: r["area"], reverse=True)

    filtered = []
    for r in results:
        bx, by, bw, bh = r["box"]
        dup = False
        for f in filtered:
            fx, fy, fw2, fh2 = f["box"]
            ix    = max(0, min(bx+bw, fx+fw2) - max(bx, fx))
            iy    = max(0, min(by+bh, fy+fh2) - max(by, fy))
            inter = ix * iy
            union = bw*bh + fw2*fh2 - inter
            if union > 0 and inter/union > 0.45:
                dup = True
                break
        if not dup:
            filtered.append(r)

    return filtered[:4]


# ═══════════════════════════════════════════════════════════════════
#  FEATURES + MATCHING
# ═══════════════════════════════════════════════════════════════════

def extract_hu(shape):
    m  = cv2.moments(shape)
    hu = cv2.HuMoments(m).flatten()
    return np.array([-np.sign(v) * np.log10(abs(v)) if v != 0 else 0
                     for v in hu])


def extract_hog(shape):
    hog = cv2.HOGDescriptor(
        _winSize=(128, 128), _blockSize=(32, 32),
        _blockStride=(16, 16), _cellSize=(16, 16), _nbins=9)
    return hog.compute(shape).flatten()


def extract_features(shape):
    return {
        "edge": shape,
        "hu":   extract_hu(shape),
        "hog":  extract_hog(shape),
    }


def score_edge_multi_rot(e_query, e_ref):
    best = score_edge(e_query, e_ref)
    for angle in [-15, -10, -5, 5, 10, 15]:
        M   = cv2.getRotationMatrix2D((64, 64), angle, 1.0)
        rot = cv2.warpAffine(e_query, M, TARGET_SIZE)
        s   = score_edge(rot, e_ref)
        if s > best:
            best = s
    flipped = cv2.flip(e_query, 1)
    s = score_edge(flipped, e_ref)
    if s > best:
        best = s
    return best


def score_edge(e1, e2):
    res = cv2.matchTemplate(e1, e2, cv2.TM_CCOEFF_NORMED)
    return float(np.clip(cv2.minMaxLoc(res)[1], 0, 1))


def score_hu(h1, h2):
    return float(np.exp(-np.linalg.norm(h1 - h2) / 5.0))


def score_hog(g1, g2):
    n1, n2 = np.linalg.norm(g1), np.linalg.norm(g2)
    return float(np.dot(g1, g2) / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def combined_score(fq, fr):
    se = score_edge_multi_rot(fq["edge"], fr["edge"])
    sh = score_hu (fq["hu"],  fr["hu"])
    sg = score_hog(fq["hog"], fr["hog"])
    t  = (WEIGHTS["edge_template"] * se +
          WEIGHTS["hu_moments"]    * sh +
          WEIGHTS["hog"]           * sg)
    return {"total": round(t, 4), "edge": round(se, 4),
            "hu":    round(sh, 4), "hog":  round(sg, 4)}


def match_shape(query_feat, database, top_k=5):
    results = []
    for cls_name, refs in database.items():
        best = None
        for ref in refs:
            sc = combined_score(query_feat, ref["features"])
            if best is None or sc["total"] > best["total"]:
                best = {**sc, "ref_file": ref["file"]}
        results.append({"class": cls_name, **best})

    results.sort(key=lambda x: x["total"], reverse=True)
    top   = results[:top_k]
    score = top[0]["total"]

    if   score >= CONFIDENCE_THRESHOLDS["HIGH"]:   conf = "HIGH"
    elif score >= CONFIDENCE_THRESHOLDS["MEDIUM"]: conf = "MEDIUM"
    elif score >= CONFIDENCE_THRESHOLDS["LOW"]:    conf = "LOW"
    else:                                           conf = "VERY LOW"

    return {"best_match": top[0]["class"], "score": score,
            "confidence": conf, "top_k": top, "detail": top[0]}


# ═══════════════════════════════════════════════════════════════════
#  BASE DE DONNÉES
# ═══════════════════════════════════════════════════════════════════

def features_from_db_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Introuvable : {path}")

    candidates = extract_symbol_from_screen(img)
    if candidates:
        return extract_features(candidates[0]["shape"])

    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enh   = clahe.apply(gray)
    edges = cv2.Canny(enh, 40, 120)
    shape = resize_with_padding(edges, TARGET_SIZE)
    return extract_features(shape)


def build_database(db_path=DB_PATH):
    db_path  = Path(db_path)
    database = {}
    print(f"\n{'='*60}")
    print(f"  Chargement base de données v6")
    print(f"{'='*60}")
    classes = sorted([d for d in db_path.iterdir() if d.is_dir()])
    print(f"  {len(classes)} classes\n")

    for cls_dir in classes:
        cls_name = cls_dir.name
        refs = []
        for fname in ["clahe_1.png", "clahe_2.png",
                      "color_1.png", "color_2.png"]:
            fpath = cls_dir / fname
            if fpath.exists():
                try:
                    feat = features_from_db_image(fpath)
                    refs.append({"file": fname, "features": feat})
                except Exception as e:
                    print(f"    [WARN] {cls_name}/{fname} : {e}")
        if refs:
            database[cls_name] = refs
            print(f"  ✓  {cls_name:<45} ({len(refs)} refs)")
        else:
            print(f"  ✗  {cls_name:<45} — vide/erreur")

    print(f"\n  Base prête : {len(database)} classes")
    print(f"{'='*60}\n")
    return database


# ═══════════════════════════════════════════════════════════════════
#  PIPELINE PRINCIPAL
# ═══════════════════════════════════════════════════════════════════

def process_frame(frame, database):
    """
    Retourne (detections, screen_crop, corners, method) — 4 valeurs.
    """
    screen_crop, corners, method = get_screen_crop(frame)
    candidates = extract_symbol_from_screen(screen_crop)
    detections = []

    for cand in candidates:
        shape  = cand["shape"]
        feat   = extract_features(shape)
        result = match_shape(feat, database, top_k=5)

        if result["score"] >= MIN_SCORE_DISPLAY:
            box_in_crop = cand["box"]
            if corners is not None:
                box_frame = remap_box_to_frame(
                    box_in_crop, corners, SCREEN_SIZE, frame.shape)
            else:
                fh, fw = frame.shape[:2]
                mx, my = fw // 6, fh // 6
                bx, by, bw, bh = box_in_crop
                sx = (fw - 2*mx) / SCREEN_SIZE[0]
                sy = (fh - 2*my) / SCREEN_SIZE[1]
                box_frame = (int(mx + bx*sx), int(my + by*sy),
                             int(bw*sx), int(bh*sy))

            detections.append({
                "box":        box_frame,
                "box_crop":   box_in_crop,
                "result":     result,
                "shape":      shape,
                "mask_crop":  cand["mask_crop"],
                "color_crop": cand["color_crop"],
            })

    return detections, screen_crop, corners, method


def remap_box_to_frame(box_crop, corners, screen_size, frame_shape):
    sw, sh = screen_size
    bx, by, bw, bh = box_crop

    pts_crop = np.array([
        [bx,    by],
        [bx+bw, by],
        [bx+bw, by+bh],
        [bx,    by+bh]
    ], dtype=np.float32)

    rect  = order_points(corners)
    dst   = np.array([[0, 0], [sw-1, 0], [sw-1, sh-1], [0, sh-1]],
                     dtype=np.float32)
    M_inv = cv2.getPerspectiveTransform(dst, rect)

    pts_frame = cv2.perspectiveTransform(
        pts_crop.reshape(1, -1, 2), M_inv).reshape(-1, 2)

    x1 = int(np.min(pts_frame[:, 0]))
    y1 = int(np.min(pts_frame[:, 1]))
    x2 = int(np.max(pts_frame[:, 0]))
    y2 = int(np.max(pts_frame[:, 1]))

    fh, fw = frame_shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    return (x1, y1, x2-x1, y2-y1)


# ═══════════════════════════════════════════════════════════════════
#  AFFICHAGE
# ═══════════════════════════════════════════════════════════════════

def draw_screen_contour(frame, corners, method):
    if corners is None:
        return
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    col = (0, 200, 255) if method == "contour" else \
          (200, 200, 0) if method == "dark"    else (100, 100, 100)
    cv2.polylines(frame, [pts], True, col, 2)
    tl = corners[0].astype(int)
    cv2.putText(frame, f"[ecran:{method}]",
                (tl[0]+4, tl[1]+18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1)


def draw_yolo_box(frame, det):
    x, y, w, h = det["box"]
    result      = det["result"]
    shape_img   = det["shape"]

    score = result["score"]
    conf  = result["confidence"]
    name  = result["best_match"]

    color = (COLOR_HIGH   if "HIGH"   in conf else
             COLOR_MEDIUM if "MEDIUM" in conf else COLOR_LOW)
    thick = 3 if "HIGH" in conf else 2

    cv2.rectangle(frame, (x, y), (x+w, y+h), color, thick)

    cl = max(12, min(w, h) // 6)
    for cx, cy, dx, dy in [(x, y, 1, 1), (x+w, y, -1, 1),
                            (x, y+h, 1, -1), (x+w, y+h, -1, -1)]:
        cv2.line(frame, (cx, cy), (cx+dx*cl, cy),  color, thick+1)
        cv2.line(frame, (cx, cy), (cx, cy+dy*cl),  color, thick+1)

    label = f"  {name}  {score*100:.1f}%  "
    font  = cv2.FONT_HERSHEY_DUPLEX
    fsc   = 0.72
    fth   = 2
    (lw2, lh2), bl = cv2.getTextSize(label, font, fsc, fth)

    ly = y - 8
    if ly - lh2 - bl - 8 < 0:
        ly = y + h + lh2 + 10

    cv2.rectangle(frame, (x, ly-lh2-bl-8), (x+lw2+4, ly+bl-2), color, -1)
    cv2.putText(frame, label, (x+2, ly-bl), font, fsc, COLOR_BG, fth)
    cv2.putText(frame, f"[{conf}]", (x+6, y+h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)

    bar_y = y + h + 6
    if bar_y + 10 < frame.shape[0]:
        cv2.rectangle(frame, (x, bar_y), (x+w, bar_y+7), (40, 40, 40), -1)
        cv2.rectangle(frame, (x, bar_y),
                      (x+int(w*score), bar_y+7), color, -1)
        cv2.putText(frame, f"{score*100:.0f}%",
                    (x+w+5, bar_y+7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

    if shape_img is not None and w > 60:
        try:
            ps    = 56
            prev  = cv2.resize(shape_img, (ps, ps))
            col_p = np.zeros((ps, ps, 3), dtype=np.uint8)
            col_p[:, :, 0] = prev * (color[0] / 255)
            col_p[:, :, 1] = prev * (color[1] / 255)
            col_p[:, :, 2] = prev * (color[2] / 255)
            px, py = x + 4, y + 4
            if py+ps < frame.shape[0] and px+ps < frame.shape[1]:
                cv2.rectangle(frame, (px-2, py-2),
                              (px+ps+2, py+ps+2), color, 1)
                frame[py:py+ps, px:px+ps] = col_p
        except Exception:
            pass
    return frame


def draw_hud(frame, detections, fps, method="?"):
    fh, fw = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (fw, 46), COLOR_BG, -1)
    cv2.putText(frame, f"TELLTALE DETECTOR v6  [{method}]",
                (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.72, COLOR_YELLOW, 1)

    n    = len(detections)
    stxt = f"{n} symbole(s)" if n > 0 else "Recherche ecran..."
    scol = COLOR_HIGH if n > 0 else COLOR_GRAY
    cv2.putText(frame, stxt, (fw//2-80, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, scol, 1)
    cv2.putText(frame, f"FPS {fps:4.1f}", (fw-110, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_GRAY, 1)

    if detections:
        ph = 30 + len(detections) * 24
        cv2.rectangle(frame, (0, fh-ph-8), (500, fh), COLOR_BG, -1)
        cv2.putText(frame, "Resultats :", (10, fh-ph+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_GRAY, 1)
        for i, det in enumerate(detections):
            r   = det["result"]
            c   = r["confidence"]
            col = (COLOR_HIGH   if "HIGH"   in c else
                   COLOR_MEDIUM if "MEDIUM" in c else COLOR_LOW)
            d   = r["detail"]
            txt = (f"  {i+1}. {r['best_match']:<32} "
                   f"{r['score']*100:.1f}%  "
                   f"[E:{d['edge']*100:.0f} "
                   f"H:{d['hu']*100:.0f} "
                   f"G:{d['hog']*100:.0f}]")
            cv2.putText(frame, txt, (10, fh-ph+22+i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

    cv2.putText(frame, "Q=quitter  D=debug  S=screen",
                (fw-240, fh-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_GRAY, 1)


def show_debug(frame, screen_crop, detections, method):
    hsv  = cv2.cvtColor(screen_crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(screen_crop, cv2.COLOR_BGR2GRAY)

    mask_y = cv2.inRange(hsv, (15, 60, 80),  (38, 255, 255))
    mask_o = cv2.inRange(hsv, (5,  60, 80),  (18, 255, 255))
    mask_w = cv2.inRange(hsv, (0,  0,  180), (180, 50, 255))
    mask_combined = cv2.bitwise_or(mask_y, mask_o)
    mask_combined = cv2.bitwise_or(mask_combined, mask_w)

    bg_level = np.percentile(gray, 20)
    thresh   = max(80, bg_level + 60)
    _, mask_bright = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    mask_all = cv2.bitwise_or(mask_combined, mask_bright)

    k_c        = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_o        = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_morph = cv2.morphologyEx(mask_all,   cv2.MORPH_CLOSE, k_c)
    mask_morph = cv2.morphologyEx(mask_morph, cv2.MORPH_OPEN,  k_o)

    overlay = screen_crop.copy()
    overlay[mask_morph > 0] = [0, 230, 230]

    nw, nh = 320, 320
    panels = [
        (f"Crop ecran ({method})", screen_crop),
        ("Masque couleur+luminosite",
         cv2.cvtColor(mask_all,   cv2.COLOR_GRAY2BGR)),
        ("Apres morphologie",
         cv2.cvtColor(mask_morph, cv2.COLOR_GRAY2BGR)),
        ("Overlay symbole", overlay),
    ]

    row1, row2 = [], []
    for i, (lbl, img) in enumerate(panels):
        p = cv2.resize(img, (nw, nh))
        cv2.putText(p, lbl, (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, (0, 230, 230), 1)
        (row1 if i < 2 else row2).append(p)

    cv2.imshow("DEBUG v6 — Screen pipeline",
               np.vstack([np.hstack(row1), np.hstack(row2)]))


def show_screen_window(screen_crop, method):
    disp = screen_crop.copy()
    cv2.putText(disp, f"Ecran detecte ({method})",
                (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 230), 1)
    cv2.imshow("Ecran detecte v6", disp)


# ═══════════════════════════════════════════════════════════════════
#  MODE CAMÉRA
# ═══════════════════════════════════════════════════════════════════

def run_camera(db, camera_id=0):
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir la caméra {camera_id}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\n" + "="*60)
    print("  DÉTECTION v6 — Screen crop + Matching propre")
    print("  Q = quitter  |  D = debug  |  S = screen window")
    print("="*60 + "\n")

    fps, t_prev  = 0.0, time.time()
    last_dets    = []
    last_screen  = np.zeros((*SCREEN_SIZE, 3), dtype=np.uint8)
    last_corners = None
    last_method  = "?"
    frame_count  = 0
    MATCH_EVERY  = 3
    debug_mode   = False
    screen_mode  = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        t_now  = time.time()
        fps    = 0.9*fps + 0.1 / (max(t_now - t_prev, 1e-6))
        t_prev = t_now

        if frame_count % MATCH_EVERY == 0:
            last_dets, last_screen, last_corners, last_method = \
                process_frame(frame, db)

        display = frame.copy()

        # ── CORRECTION : get_screen_crop retourne 3 valeurs ──────
        _, corners, meth = get_screen_crop(frame)
        draw_screen_contour(display, corners, meth)

        for det in last_dets:
            draw_yolo_box(display, det)
        draw_hud(display, last_dets, fps, last_method)

        cv2.imshow("Telltale Detector v6", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('d'):
            debug_mode = not debug_mode
            if not debug_mode:
                cv2.destroyWindow("DEBUG v6 — Screen pipeline")
        elif key == ord('s'):
            screen_mode = not screen_mode
            if not screen_mode:
                cv2.destroyWindow("Ecran detecte v6")

        if debug_mode:
            show_debug(frame, last_screen, last_dets, last_method)
        if screen_mode:
            show_screen_window(last_screen, last_method)

    cap.release()
    cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════
#  MODE IMAGE STATIQUE
# ═══════════════════════════════════════════════════════════════════

def run_image(db, image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERREUR] Introuvable : {image_path}")
        return

    print(f"\n  Analyse : {image_path}")
    t0   = time.time()
    dets, screen_crop, corners, method = process_frame(frame, db)
    ms   = (time.time() - t0) * 1000

    print(f"\n  Méthode détection écran : {method}")
    print(f"  {len(dets)} symbole(s) détecté(s)  ({ms:.0f} ms)\n")

    for det in dets:
        bx, by, bw, bh = det["box"]
        r = det["result"]
        d = r["detail"]
        print(f"  ┌─ Box frame : ({bx},{by})  {bw}×{bh}px")
        print(f"  │  Symbole      : {r['best_match']}")
        print(f"  │  Score total  : {r['score']*100:.1f}%")
        print(f"  │  Confiance    : {r['confidence']}")
        print(f"  │  Edge/Hu/HOG  : "
              f"{d['edge']*100:.0f}% / "
              f"{d['hu']*100:.0f}% / "
              f"{d['hog']*100:.0f}%")
        print(f"  └─ Top 5 :")
        for tk in r["top_k"]:
            mark = " ◀" if tk is r["top_k"][0] else ""
            print(f"       {tk['class']:<40} {tk['total']*100:.1f}%{mark}")

    display = frame.copy()
    draw_screen_contour(display, corners, method)
    for det in dets:
        draw_yolo_box(display, det)
    draw_hud(display, dets, 0, method)

    show_debug(frame, screen_crop, dets, method)
    show_screen_window(screen_crop, method)

    for i, det in enumerate(dets):
        sh = det["shape"]
        mc = det["mask_crop"]
        cc = det.get("color_crop")
        w  = 430 if (cc is not None and cc.size > 0) else 290
        dbg = np.zeros((140, w, 3), dtype=np.uint8)

        big_s = cv2.resize(sh, (130, 130))
        dbg[5:135, 5:135] = cv2.cvtColor(big_s, cv2.COLOR_GRAY2BGR)
        cv2.putText(dbg, "Forme (edges)", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_YELLOW, 1)

        big_m = cv2.resize(mc, (130, 130))
        dbg[5:135, 155:285] = cv2.cvtColor(big_m, cv2.COLOR_GRAY2BGR)
        cv2.putText(dbg, "Mask source", (158, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_YELLOW, 1)

        if cc is not None and cc.size > 0:
            big_c = cv2.resize(cc, (130, 130))
            dbg[5:135, 300:430] = big_c
            cv2.putText(dbg, "Couleur", (303, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_YELLOW, 1)

        cv2.imshow(f"Symbole {i+1} — {det['result']['best_match']}", dbg)

    dh, dw = display.shape[:2]
    if dw < 800:
        sc      = 800 / dw
        display = cv2.resize(display, (800, int(dh*sc)))

    cv2.imshow("Telltale Detector v6", display)
    print("\n  Appuyez sur une touche pour quitter...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Telltale Detector v6 — Screen crop + Symbol extraction")
    parser.add_argument("--image",  type=str, default=None)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--db",     type=str, default=DB_PATH)
    args = parser.parse_args()

    db = build_database(args.db)

    if args.image:
        run_image(db, args.image)
    else:
        run_camera(db, args.camera)