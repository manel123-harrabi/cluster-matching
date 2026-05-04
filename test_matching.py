import cv2
import numpy as np
import time
from pathlib import Path
import mss

# =========================================================
# CONFIGURATION
# =========================================================
DB_PATH = r"C:\Users\pc\Desktop\cluster matching\database_processed"

TARGET_SIZE = (128, 128)
SCREEN_SIZE = (256, 256)

WEIGHTS = {
    "edge_template": 0.45,
    "hu_moments": 0.30,
    "hog": 0.25,
}

CONFIDENCE_THRESHOLDS = {"HIGH": 0.72, "MEDIUM": 0.52, "LOW": 0.35}
MIN_SCORE_DISPLAY = 0.30
MIN_SYMBOL_PX = 25

COLOR_HIGH = (0, 220, 0)
COLOR_MEDIUM = (0, 165, 255)
COLOR_LOW = (0, 0, 255)

WINDOW_NAME = "Screen Live"

# =========================================================
# OUTILS GÉOMÉTRIQUES
# =========================================================
def order_points(pts):
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


# =========================================================
# DÉTECTION DE ZONE SOMBRE / ÉCRAN
# =========================================================
def detect_phone_screen(frame):
    fh, fw = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (11, 11), 0)
    _, dark = cv2.threshold(blurred, 70, 255, cv2.THRESH_BINARY_INV)

    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k_close)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k_open)

    contours_dark, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    edges = cv2.Canny(blurred, 30, 100)
    k_d = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, k_d, iterations=2)
    contours_canny, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    all_contours = list(contours_dark) + list(contours_canny)

    best_quad = None
    best_area = 0
    min_area = 0.03 * fw * fh
    max_area = 0.85 * fw * fh

    for cnt in all_contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)

        if len(approx) == 4:
            if not cv2.isContourConvex(approx):
                continue

            pts = approx.reshape(4, 2).astype(np.float32)
            rect = order_points(pts)

            w_top = np.linalg.norm(rect[1] - rect[0])
            w_bot = np.linalg.norm(rect[2] - rect[3])
            h_lft = np.linalg.norm(rect[3] - rect[0])
            h_rgt = np.linalg.norm(rect[2] - rect[1])

            avg_w = (w_top + w_bot) / 2
            avg_h = (h_lft + h_rgt) / 2

            if avg_w < 40 or avg_h < 40:
                continue

            ratio = avg_w / avg_h
            if ratio < 0.20 or ratio > 5.0:
                continue

            if area > best_area:
                best_area = area
                best_quad = pts

    if best_quad is None:
        return None, None

    rect = order_points(best_quad)
    sw, sh = SCREEN_SIZE
    dst = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(frame, M, (sw, sh))
    return warped, rect


def get_screen_crop(frame):
    crop, corners = detect_phone_screen(frame)
    if crop is not None:
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        mean_val = np.mean(gray_crop)
        if mean_val < 140:
            return crop, corners, "screen"

    fh, fw = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    best_crop = None
    best_dark = 999
    block_w = fw // 3
    block_h = fh // 3

    for row in range(3):
        for col in range(3):
            x1 = col * block_w
            y1 = row * block_h
            x2 = x1 + block_w
            y2 = y1 + block_h
            block = gray[y1:y2, x1:x2]
            mean_block = np.mean(block)
            if mean_block < best_dark:
                best_dark = mean_block
                best_crop = frame[y1:y2, x1:x2]

    if best_crop is not None and best_dark < 120:
        crop = cv2.resize(best_crop, SCREEN_SIZE)
        return crop, None, "darkblock"

    mx = fw // 5
    my = fh // 5
    crop = frame[my:fh - my, mx:fw - mx]
    crop = cv2.resize(crop, SCREEN_SIZE)
    return crop, None, "center"


# =========================================================
# EXTRACTION DU SYMBOLE
# =========================================================
def resize_with_padding(img, target_size):
    th, tw = target_size
    ih, iw = img.shape[:2]

    if iw == 0 or ih == 0:
        return np.zeros((th, tw), dtype=np.uint8)

    scale = min(tw / iw, th / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = cv2.resize(img, (nw, nh))

    out = np.zeros((th, tw), dtype=np.uint8)
    x0 = (tw - nw) // 2
    y0 = (th - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    return out


def extract_symbol_from_screen(screen_crop):
    sh, sw = screen_crop.shape[:2]
    hsv = cv2.cvtColor(screen_crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(screen_crop, cv2.COLOR_BGR2GRAY)

    mask_yellow = cv2.inRange(hsv, (15, 60, 80), (38, 255, 255))
    mask_orange = cv2.inRange(hsv, (5, 60, 80), (18, 255, 255))
    mask_white = cv2.inRange(hsv, (0, 0, 170), (180, 45, 255))
    mask_red1 = cv2.inRange(hsv, (0, 100, 100), (8, 255, 255))
    mask_red2 = cv2.inRange(hsv, (168, 100, 100), (180, 255, 255))

    mask_color = cv2.bitwise_or(mask_yellow, mask_orange)
    mask_color = cv2.bitwise_or(mask_color, mask_white)
    mask_color = cv2.bitwise_or(mask_color, mask_red1)
    mask_color = cv2.bitwise_or(mask_color, mask_red2)

    bg_level = np.percentile(gray, 15)
    symbol_thresh = min(200, max(70, bg_level + 55))
    _, mask_bright = cv2.threshold(gray, symbol_thresh, 255, cv2.THRESH_BINARY)

    if bg_level > 100:
        mask = mask_color
    else:
        mask = cv2.bitwise_or(mask_color, mask_bright)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    results = []
    for lid in range(1, num_labels):
        area = stats[lid, cv2.CC_STAT_AREA]
        if area < 150 or area > 0.70 * sw * sh:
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
        x1 = max(0, lx - pad)
        y1 = max(0, ly - pad)
        x2 = min(sw, lx + lw + pad)
        y2 = min(sh, ly + lh + pad)

        sym_mask = np.zeros((sh, sw), dtype=np.uint8)
        sym_mask[labels == lid] = 255
        crop_mask = sym_mask[y1:y2, x1:x2]
        if crop_mask.size == 0:
            continue

        edges = cv2.Canny(crop_mask, 50, 150)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        edges = cv2.dilate(edges, k, iterations=1)
        shape = resize_with_padding(edges, TARGET_SIZE)

        results.append({
            "shape": shape,
            "box": (x1, y1, x2 - x1, y2 - y1),
            "area": area,
        })

    results.sort(key=lambda r: r["area"], reverse=True)
    return results[:4]


# =========================================================
# FEATURES
# =========================================================
def extract_hu(shape):
    m = cv2.moments(shape)
    hu = cv2.HuMoments(m).flatten()
    return np.array([
        -np.sign(v) * np.log10(abs(v)) if v != 0 else 0
        for v in hu
    ])


def extract_hog(shape):
    hog = cv2.HOGDescriptor(
        _winSize=(128, 128),
        _blockSize=(32, 32),
        _blockStride=(16, 16),
        _cellSize=(16, 16),
        _nbins=9
    )
    return hog.compute(shape).flatten()


def extract_features(shape):
    return {
        "edge": shape,
        "hu": extract_hu(shape),
        "hog": extract_hog(shape),
    }


# =========================================================
# MATCHING
# =========================================================
def score_edge(e1, e2):
    res = cv2.matchTemplate(e1, e2, cv2.TM_CCOEFF_NORMED)
    return float(np.clip(cv2.minMaxLoc(res)[1], 0, 1))


def score_edge_multi_rot(e_query, e_ref):
    best = score_edge(e_query, e_ref)

    for angle in [-15, -10, -5, 5, 10, 15]:
        M = cv2.getRotationMatrix2D((64, 64), angle, 1.0)
        rot = cv2.warpAffine(e_query, M, TARGET_SIZE)
        s = score_edge(rot, e_ref)
        if s > best:
            best = s

    s = score_edge(cv2.flip(e_query, 1), e_ref)
    if s > best:
        best = s

    return best


def score_hu(h1, h2):
    return float(np.exp(-np.linalg.norm(h1 - h2) / 5.0))


def score_hog(g1, g2):
    n1, n2 = np.linalg.norm(g1), np.linalg.norm(g2)
    return float(np.dot(g1, g2) / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def combined_score(fq, fr):
    se = score_edge_multi_rot(fq["edge"], fr["edge"])
    sh = score_hu(fq["hu"], fr["hu"])
    sg = score_hog(fq["hog"], fr["hog"])

    t = (
        WEIGHTS["edge_template"] * se +
        WEIGHTS["hu_moments"] * sh +
        WEIGHTS["hog"] * sg
    )

    return {
        "total": round(t, 4),
        "edge": round(se, 4),
        "hu": round(sh, 4),
        "hog": round(sg, 4),
    }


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
    top = results[:top_k]
    score = top[0]["total"]

    if score >= CONFIDENCE_THRESHOLDS["HIGH"]:
        conf = "HIGH"
    elif score >= CONFIDENCE_THRESHOLDS["MEDIUM"]:
        conf = "MEDIUM"
    elif score >= CONFIDENCE_THRESHOLDS["LOW"]:
        conf = "LOW"
    else:
        conf = "VERY LOW"

    return {
        "best_match": top[0]["class"],
        "score": score,
        "confidence": conf,
        "top_k": top,
        "detail": top[0],
    }


# =========================================================
# BASE DE DONNÉES
# =========================================================
def features_from_db_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Introuvable : {path}")

    candidates = extract_symbol_from_screen(img)
    if candidates:
        return extract_features(candidates[0]["shape"])

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enh = clahe.apply(gray)
    edges = cv2.Canny(enh, 40, 120)
    shape = resize_with_padding(edges, TARGET_SIZE)
    return extract_features(shape)


def build_database(db_path=DB_PATH):
    db_path = Path(db_path)
    database = {}

    classes = sorted([d for d in db_path.iterdir() if d.is_dir()])
    print(f"{len(classes)} classes trouvees")

    for cls_dir in classes:
        cls_name = cls_dir.name
        refs = []

        for fname in ["clahe_1.png", "clahe_2.png", "color_1.png", "color_2.png"]:
            fpath = cls_dir / fname
            if fpath.exists():
                try:
                    feat = features_from_db_image(fpath)
                    refs.append({"file": fname, "features": feat})
                except Exception as e:
                    print(f"[WARN] {cls_name}/{fname}: {e}")

        if refs:
            database[cls_name] = refs
            print(f"[OK] {cls_name} -> {len(refs)} refs")

    return database


# =========================================================
# ANALYSE
# =========================================================
def remap_box_to_frame(box_crop, corners, screen_size, frame_shape):
    sw, sh = screen_size
    bx, by, bw, bh = box_crop
    pts_crop = np.array(
        [[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]],
        dtype=np.float32
    )

    rect = order_points(corners)
    dst = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], dtype=np.float32)
    M_inv = cv2.getPerspectiveTransform(dst, rect)

    pts_f = cv2.perspectiveTransform(pts_crop.reshape(1, -1, 2), M_inv).reshape(-1, 2)

    x1 = max(0, int(np.min(pts_f[:, 0])))
    y1 = max(0, int(np.min(pts_f[:, 1])))
    x2 = min(frame_shape[1], int(np.max(pts_f[:, 0])))
    y2 = min(frame_shape[0], int(np.max(pts_f[:, 1])))

    return (x1, y1, x2 - x1, y2 - y1)


def analyse_image(frame, database):
    screen_crop, corners, method = get_screen_crop(frame)
    candidates = extract_symbol_from_screen(screen_crop)
    detections = []

    for cand in candidates:
        feat = extract_features(cand["shape"])
        result = match_shape(feat, database, top_k=5)

        if result["score"] < MIN_SCORE_DISPLAY:
            continue

        if corners is not None:
            box_frame = remap_box_to_frame(cand["box"], corners, SCREEN_SIZE, frame.shape)
        else:
            fh, fw = frame.shape[:2]
            mx, my = fw // 5, fh // 5
            bx, by, bw, bh = cand["box"]
            sx = (fw - 2 * mx) / SCREEN_SIZE[0]
            sy = (fh - 2 * my) / SCREEN_SIZE[1]
            box_frame = (int(mx + bx * sx), int(my + by * sy), int(bw * sx), int(bh * sy))

        detections.append({
            "box": box_frame,
            "result": result,
        })

    return detections, corners, method


# =========================================================
# AFFICHAGE
# =========================================================
def draw_screen_contour(frame, corners, method):
    if corners is None:
        return

    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    if method == "screen":
        col = (0, 200, 255)
    elif method == "darkblock":
        col = (200, 200, 0)
    else:
        col = (100, 100, 100)

    cv2.polylines(frame, [pts], True, col, 2)


def draw_detection(frame, det):
    x, y, w, h = det["box"]
    result = det["result"]
    score = result["score"]
    conf = result["confidence"]
    name = result["best_match"]

    if conf == "HIGH":
        color = COLOR_HIGH
        thick = 3
    elif conf == "MEDIUM":
        color = COLOR_MEDIUM
        thick = 2
    else:
        color = COLOR_LOW
        thick = 2

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thick)
    cv2.putText(
        frame,
        f"{name} {score * 100:.1f}%",
        (x, max(25, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )


def analyse_and_show(frame, database):
    t0 = time.time()
    detections, corners, method = analyse_image(frame, database)
    ms = (time.time() - t0) * 1000

    display = frame.copy()
    draw_screen_contour(display, corners, method)

    for det in detections:
        draw_detection(display, det)

    cv2.putText(
        display,
        f"Temps: {ms:.0f} ms",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    return display


# =========================================================
# CAPTURE D'ÉCRAN : UNE SEULE FENÊTRE
# =========================================================
def run_screen_capture_mode(database):
    with mss.mss() as sct:
        mon = sct.monitors[1]
        screen_w = mon["width"]
        screen_h = mon["height"]
        screen_left = mon["left"]
        screen_top = mon["top"]

        # On capture seulement la partie gauche de l'écran
        capture_region = {
            "left": screen_left,
            "top": screen_top,
            "width": int(screen_w * 0.65),
            "height": screen_h,
        }

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 900, 700)
        cv2.moveWindow(WINDOW_NAME, screen_left + int(screen_w * 0.68), screen_top + 20)

        print("Capture ecran active")
        print("C = ON/OFF detection")
        print("Q = quitter")
        print("IMPORTANT: mets les symboles dans la zone GAUCHE de l'ecran")

        detection_active = False

        while True:
            screenshot = sct.grab(capture_region)
            frame = np.array(screenshot)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            if detection_active:
                display = analyse_and_show(frame, database)
                status_text = "Detection : ON"
                status_color = (0, 255, 0)
            else:
                display = frame.copy()
                status_text = "Detection : OFF"
                status_color = (0, 0, 255)

            cv2.putText(
                display,
                "C = ON/OFF detection | Q = quitter",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display,
                status_text,
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                status_color,
                2
            )

            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("c"):
                detection_active = not detection_active
            elif key == ord("q"):
                break

        cv2.destroyAllWindows()


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    db = build_database(DB_PATH)
    run_screen_capture_mode(db)