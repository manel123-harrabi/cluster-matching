"""
Cluster Telltale Detector — GUI + Détection précise
=====================================================
Lance le script → une fenêtre s'ouvre pour choisir une image.
Détecte chaque symbole individuellement avec un box précis.

UTILISATION:
  python cluster_detector_gui.py            → dialogue de sélection
  python cluster_detector_gui.py --image x  → image directe
  python cluster_detector_gui.py --camera 0 → webcam
  python cluster_detector_gui.py --folder x → dossier (ESPACE=suivante)
"""

import cv2
import numpy as np
import argparse
import time
import tkinter as tk
from tkinter import filedialog
from pathlib import Path

# ─────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────
DB_PATH     = r"C:\Users\pc\Desktop\cluster matching\database_processed"
TARGET_SIZE = (128, 128)

WEIGHTS = {
    "edge_template": 0.45,
    "hu_moments":    0.30,
    "hog":           0.25,
}
CONFIDENCE_THRESHOLDS = {"HIGH": 0.72, "MEDIUM": 0.50, "LOW": 0.33}
MIN_SCORE_DISPLAY     = 0.28

# Taille des symboles dans le cluster (pixels)
# Ajuster selon la résolution de votre image
SYM_MIN_W, SYM_MIN_H = 18,  18
SYM_MAX_W, SYM_MAX_H = 180, 180

# Couleurs BGR
COLOR_HIGH   = (0, 220, 0)
COLOR_MEDIUM = (0, 165, 255)
COLOR_LOW    = (0, 0, 220)
COLOR_BG     = (10, 10, 10)
COLOR_YELLOW = (0, 230, 230)
COLOR_GRAY   = (130, 130, 130)


# ═══════════════════════════════════════════════════════════════════
#  GUI — SÉLECTION FICHIER
# ═══════════════════════════════════════════════════════════════════

def pick_image_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Choisir une capture de cluster",
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp"),
                   ("Tous",   "*.*")])
    root.destroy()
    return path if path else None

def pick_folder():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askdirectory(title="Choisir un dossier d'images")
    root.destroy()
    return path if path else None


# ═══════════════════════════════════════════════════════════════════
#  ÉTAPE 1 — DÉTECTER LES SYMBOLES DANS LE CLUSTER
# ═══════════════════════════════════════════════════════════════════

def detect_symbols(frame):
    """
    Détecte chaque symbole individuellement dans une image de cluster.
    Stratégie :
      - Masque couleur (jaune, orange, rouge, vert, blanc)
      - Connected Components pour séparer chaque symbole
      - Filtrage par taille et forme
      - Regroupement des composantes proches (même symbole)
      - Retourne liste de dicts {box, crop_color, crop_mask}
    """
    fh, fw = frame.shape[:2]
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ── Masques couleur ───────────────────────────────────────────
    mask_yellow = cv2.inRange(hsv, (15, 50,  80), (38, 255, 255))
    mask_orange = cv2.inRange(hsv, ( 5, 50,  80), (18, 255, 255))
    mask_red1   = cv2.inRange(hsv, ( 0, 80,  80), (10, 255, 255))
    mask_red2   = cv2.inRange(hsv, (170,80,  80), (180,255, 255))
    mask_green  = cv2.inRange(hsv, (35, 40,  60), (90, 255, 255))
    mask_white  = cv2.inRange(hsv, ( 0,  0, 190), (180,  25, 255))
    mask_blue   = cv2.inRange(hsv, (90, 40,  50), (140, 255, 255))

    mask = (mask_yellow | mask_orange | mask_red1 |
            mask_red2   | mask_green  | mask_white | mask_blue)

    # ── Morphologie légère (relier pixels du même symbole) ────────
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
    mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_small)
    mask    = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2,2)))

    # ── Connected Components ──────────────────────────────────────
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    # Collecter les composantes valides (taille symbole)
    raw = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        x    = stats[i, cv2.CC_STAT_LEFT]
        y    = stats[i, cv2.CC_STAT_TOP]
        w    = stats[i, cv2.CC_STAT_WIDTH]
        h    = stats[i, cv2.CC_STAT_HEIGHT]
        if w < SYM_MIN_W or h < SYM_MIN_H: continue
        if w > SYM_MAX_W or h > SYM_MAX_H: continue
        ratio = w / h if h > 0 else 0
        if ratio < 0.2 or ratio > 5.0:     continue
        if area < 150:                      continue
        raw.append((x, y, w, h, area, i))

    if not raw:
        return []

    # ── Fusionner les composantes proches (= même symbole) ────────
    # Un symbole peut être en plusieurs morceaux (ex: lettres ABS)
    MERGE_DIST = 35   # px — distance max entre deux morceaux

    def boxes_close(b1, b2):
        x1,y1,w1,h1 = b1
        x2,y2,w2,h2 = b2
        cx1,cy1 = x1+w1//2, y1+h1//2
        cx2,cy2 = x2+w2//2, y2+h2//2
        return abs(cx1-cx2) < (w1+w2)//2 + MERGE_DIST and \
               abs(cy1-cy2) < (h1+h2)//2 + MERGE_DIST

    # Union-Find simple
    n    = len(raw)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)

    for i in range(n):
        for j in range(i+1, n):
            b1 = raw[i][:4]
            b2 = raw[j][:4]
            if boxes_close(b1, b2):
                union(i, j)

    # Regrouper par cluster
    groups = {}
    for i in range(n):
        root = find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(i)

    # Créer le bounding box fusionné pour chaque groupe
    PAD = 8
    candidates = []
    for root, members in groups.items():
        xs = [raw[m][0] for m in members]
        ys = [raw[m][1] for m in members]
        x2s= [raw[m][0]+raw[m][2] for m in members]
        y2s= [raw[m][1]+raw[m][3] for m in members]
        total_area = sum(raw[m][4] for m in members)

        x1 = max(0,  min(xs)  - PAD)
        y1 = max(0,  min(ys)  - PAD)
        x2 = min(fw, max(x2s) + PAD)
        y2 = min(fh, max(y2s) + PAD)
        w  = x2 - x1
        h  = y2 - y1

        # Ignorer si résultat trop grand (fond) ou trop petit
        if w > SYM_MAX_W*1.5 or h > SYM_MAX_H*1.5: continue
        if w < SYM_MIN_W     or h < SYM_MIN_H:      continue

        # Masque du groupe (pixels exactement de ce symbole)
        sym_mask = np.zeros((fh, fw), dtype=np.uint8)
        for m in members:
            sym_mask[labels == raw[m][5]] = 255

        crop_color = frame[y1:y2, x1:x2].copy()
        crop_mask  = sym_mask[y1:y2, x1:x2]

        candidates.append({
            "box":        (x1, y1, w, h),
            "crop_color": crop_color,
            "crop_mask":  crop_mask,
            "area":       total_area,
        })

    # Trier par taille
    candidates.sort(key=lambda c: c["area"], reverse=True)

    # NMS final : supprimer les boîtes qui se chevauchent trop
    filtered = []
    for c in candidates:
        bx, by, bw, bh = c["box"]
        dup = False
        for f in filtered:
            fx, fy, fw2, fh2 = f["box"]
            ix    = max(0, min(bx+bw, fx+fw2) - max(bx, fx))
            iy    = max(0, min(by+bh, fy+fh2) - max(by, fy))
            inter = ix * iy
            union = bw*bh + fw2*fh2 - inter
            if union > 0 and inter/union > 0.35:
                dup = True
                break
        if not dup:
            filtered.append(c)

    return filtered


# ═══════════════════════════════════════════════════════════════════
#  ÉTAPE 2 — EXTRAIRE LA FORME PURE DU SYMBOLE
# ═══════════════════════════════════════════════════════════════════

def resize_with_padding(img, size=TARGET_SIZE):
    """Resize en gardant le ratio, avec padding noir"""
    th, tw = size
    ih, iw = img.shape[:2]
    if iw == 0 or ih == 0:
        return np.zeros((th, tw), dtype=np.uint8)
    scale   = min(tw/iw, th/ih) * 0.9
    nw, nh  = max(1, int(iw*scale)), max(1, int(ih*scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out     = np.zeros((th, tw), dtype=np.uint8)
    x0      = (tw - nw) // 2
    y0      = (th - nh) // 2
    out[y0:y0+nh, x0:x0+nw] = resized
    return out


def extract_shape(crop_color, crop_mask):
    """
    Extrait la forme pure du symbole (fond = noir, symbole = contours blancs).
    Applique le masque pour supprimer l'arrière-plan.
    """
    # Appliquer le masque couleur → garder seulement les pixels du symbole
    masked = np.zeros_like(crop_color)
    masked[crop_mask > 0] = crop_color[crop_mask > 0]

    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)

    # Agrandir le crop pour avoir plus de détails (upscale × 3)
    scale_factor = max(1, min(4, int(80 / max(gray.shape[0], gray.shape[1], 1)) + 1))
    if scale_factor > 1:
        gray = cv2.resize(gray, (gray.shape[1]*scale_factor,
                                 gray.shape[0]*scale_factor),
                          interpolation=cv2.INTER_CUBIC)

    # CLAHE pour améliorer le contraste
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    enh   = clahe.apply(gray)

    # Edges
    edges = cv2.Canny(enh, 30, 100)

    # Normaliser à TARGET_SIZE avec padding
    shape = resize_with_padding(edges, TARGET_SIZE)
    return shape


# ═══════════════════════════════════════════════════════════════════
#  ÉTAPE 3 — FEATURES
# ═══════════════════════════════════════════════════════════════════

def extract_hu(shape):
    m  = cv2.moments(shape)
    hu = cv2.HuMoments(m).flatten()
    return np.array([-np.sign(v)*np.log10(abs(v)) if v != 0 else 0 for v in hu])

def extract_hog(shape):
    hog = cv2.HOGDescriptor(
        _winSize=(128,128), _blockSize=(32,32),
        _blockStride=(16,16), _cellSize=(16,16), _nbins=9)
    return hog.compute(shape).flatten()

def extract_features(shape):
    return {"edge": shape, "hu": extract_hu(shape), "hog": extract_hog(shape)}


# ═══════════════════════════════════════════════════════════════════
#  ÉTAPE 4 — SCORES
# ═══════════════════════════════════════════════════════════════════

def score_edge(e1, e2):
    res = cv2.matchTemplate(e1, e2, cv2.TM_CCOEFF_NORMED)
    return float(np.clip(cv2.minMaxLoc(res)[1], 0, 1))

def score_edge_robust(e_query, e_ref):
    """Edge matching avec rotations légères pour robustesse"""
    best = score_edge(e_query, e_ref)
    for angle in (-10, -5, 5, 10):
        M   = cv2.getRotationMatrix2D((64, 64), angle, 1.0)
        rot = cv2.warpAffine(e_query, M, TARGET_SIZE)
        s   = score_edge(rot, e_ref)
        if s > best: best = s
    # flip horizontal
    s = score_edge(cv2.flip(e_query, 1), e_ref)
    if s > best: best = s
    return best

def score_hu(h1, h2):
    return float(np.exp(-np.linalg.norm(h1-h2) / 5.0))

def score_hog(g1, g2):
    n1, n2 = np.linalg.norm(g1), np.linalg.norm(g2)
    return float(np.dot(g1,g2)/(n1*n2)) if n1>0 and n2>0 else 0.0

def combined_score(fq, fr):
    se = score_edge_robust(fq["edge"], fr["edge"])
    sh = score_hu (fq["hu"],  fr["hu"])
    sg = score_hog(fq["hog"], fr["hog"])
    t  = (WEIGHTS["edge_template"]*se +
          WEIGHTS["hu_moments"]   *sh +
          WEIGHTS["hog"]          *sg)
    return {"total":round(t,4), "edge":round(se,4),
            "hu":round(sh,4), "hog":round(sg,4)}


# ═══════════════════════════════════════════════════════════════════
#  ÉTAPE 5 — BASE DE DONNÉES
# ═══════════════════════════════════════════════════════════════════

def features_from_db_path(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(str(path))
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enh   = clahe.apply(gray)
    edges = cv2.Canny(enh, 40, 120)
    shape = resize_with_padding(edges, TARGET_SIZE)
    return extract_features(shape)

def build_database(db_path=DB_PATH):
    db_path  = Path(db_path)
    database = {}
    print(f"\n{'='*60}")
    print(f"  Chargement base de données")
    print(f"{'='*60}")
    classes = sorted([d for d in db_path.iterdir() if d.is_dir()])
    print(f"  {len(classes)} classes\n")
    for cls_dir in classes:
        cls_name = cls_dir.name
        refs     = []
        for fname in ["clahe_1.png","clahe_2.png","color_1.png","color_2.png"]:
            fpath = cls_dir / fname
            if fpath.exists():
                try:
                    refs.append({"file": fname,
                                 "features": features_from_db_path(fpath)})
                except Exception as e:
                    pass
        if refs:
            database[cls_name] = refs
            print(f"  ✓  {cls_name:<45} ({len(refs)} refs)")
        else:
            print(f"  ✗  {cls_name:<45} — vide")
    print(f"\n  Base prête : {len(database)} classes")
    print(f"{'='*60}\n")
    return database


# ═══════════════════════════════════════════════════════════════════
#  ÉTAPE 6 — MATCHING
# ═══════════════════════════════════════════════════════════════════

def match_symbol(feat, database, top_k=3):
    results = []
    for cls_name, refs in database.items():
        best = None
        for ref in refs:
            sc = combined_score(feat, ref["features"])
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
#  PIPELINE COMPLET
# ═══════════════════════════════════════════════════════════════════

def process_frame(frame, database):
    """Détecte + matche tous les symboles d'une image"""
    candidates = detect_symbols(frame)
    detections = []
    for cand in candidates:
        shape  = extract_shape(cand["crop_color"], cand["crop_mask"])
        feat   = extract_features(shape)
        result = match_symbol(feat, database, top_k=3)
        if result["score"] >= MIN_SCORE_DISPLAY:
            detections.append({
                "box":    cand["box"],
                "result": result,
                "shape":  shape,
                "crop":   cand["crop_color"],
            })
    return detections


# ═══════════════════════════════════════════════════════════════════
#  AFFICHAGE — BOUNDING BOX STYLE YOLO
# ═══════════════════════════════════════════════════════════════════

def draw_detections(frame, detections):
    for det in detections:
        x, y, w, h = det["box"]
        r     = det["result"]
        score = r["score"]
        conf  = r["confidence"]
        name  = r["best_match"]

        color = (COLOR_HIGH   if "HIGH"   in conf else
                 COLOR_MEDIUM if "MEDIUM" in conf else COLOR_LOW)

        # Bounding box
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

        # Coins décoratifs YOLO
        cl = max(6, min(w,h)//5)
        for cx,cy,dx,dy in [(x,y,1,1),(x+w,y,-1,1),
                             (x,y+h,1,-1),(x+w,y+h,-1,-1)]:
            cv2.line(frame,(cx,cy),(cx+dx*cl,cy),   color,2)
            cv2.line(frame,(cx,cy),(cx,cy+dy*cl),   color,2)

        # Label : nom + score
        label = f"{name}  {score*100:.0f}%"
        font  = cv2.FONT_HERSHEY_SIMPLEX
        fs    = 0.45
        (lw2, lh2), bl = cv2.getTextSize(label, font, fs, 1)

        # Placer le label au-dessus ou en-dessous selon la place
        ly = y - 6 if y - lh2 - 8 >= 0 else y + h + lh2 + 4
        cv2.rectangle(frame, (x, ly-lh2-3), (x+lw2+6, ly+3), color, -1)
        cv2.putText(frame, label, (x+3, ly), font, fs, COLOR_BG, 1)

        # Badge confiance dans le box
        cv2.putText(frame, f"[{conf}]", (x+3, y+h-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, color, 1)

    return frame


def draw_hud(frame, detections, fps=0, info=""):
    fh, fw = frame.shape[:2]

    # Bandeau titre
    cv2.rectangle(frame, (0,0),(fw,42), COLOR_BG, -1)
    cv2.putText(frame, "CLUSTER TELLTALE DETECTOR",
                (10,28), cv2.FONT_HERSHEY_DUPLEX, 0.72, COLOR_YELLOW, 1)

    n    = len(detections)
    stxt = f"{n} symbole(s)" if n > 0 else "Aucun symbole detecte"
    scol = COLOR_HIGH if n > 0 else COLOR_GRAY
    cv2.putText(frame, stxt, (fw//2-80, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, scol, 1)

    if fps > 0:
        cv2.putText(frame, f"FPS {fps:.1f}", (fw-90,28),
                    cv2.FONT_HERSHEY_SIMPLEX,0.48, COLOR_GRAY,1)
    if info:
        cv2.putText(frame, info, (10, fh-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_GRAY, 1)

    # Liste des résultats en bas
    if detections:
        ph = 18 + n*20
        cv2.rectangle(frame,(0,fh-ph-4),(fw,fh), COLOR_BG,-1)
        for i, det in enumerate(detections):
            r   = det["result"]
            d   = r["detail"]
            col = (COLOR_HIGH   if "HIGH"   in r["confidence"] else
                   COLOR_MEDIUM if "MEDIUM" in r["confidence"] else COLOR_LOW)
            bx,by,bw,bh = det["box"]
            txt = (f"  {i+1}. {r['best_match']:<35} "
                   f"{r['score']*100:.1f}%  "
                   f"[E:{d['edge']*100:.0f}% "
                   f"H:{d['hu']*100:.0f}% "
                   f"G:{d['hog']*100:.0f}%]  "
                   f"box({bx},{by} {bw}×{bh})")
            cv2.putText(frame, txt,(8,fh-ph+14+i*20),
                        cv2.FONT_HERSHEY_SIMPLEX,0.38, col,1)

    cv2.putText(frame, "ESPACE=suivante  R=precedente  D=debug  Q=quitter",
                (fw-350, fh-8), cv2.FONT_HERSHEY_SIMPLEX,0.35, COLOR_GRAY,1)
    return frame


def show_debug(frame, title="Debug"):
    """Fenêtre de debug : masque couleur + composantes"""
    fh, fw = frame.shape[:2]
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    mask_y  = cv2.inRange(hsv,(15,50,80),(38,255,255))
    mask_o  = cv2.inRange(hsv,(5,50,80),(18,255,255))
    mask_r1 = cv2.inRange(hsv,(0,80,80),(10,255,255))
    mask_r2 = cv2.inRange(hsv,(170,80,80),(180,255,255))
    mask_g  = cv2.inRange(hsv,(35,40,60),(90,255,255))
    mask_w  = cv2.inRange(hsv,(0,0,190),(180,25,255))
    mask_b  = cv2.inRange(hsv,(90,40,50),(140,255,255))
    mask = mask_y|mask_o|mask_r1|mask_r2|mask_g|mask_w|mask_b

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(4,4))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    vis = frame.copy()
    vis[mask == 0] = (vis[mask == 0] * 0.25).astype(np.uint8)
    # Coloriser les pixels détectés en cyan
    cyan_layer = np.zeros_like(frame)
    cyan_layer[mask > 0] = [200, 200, 0]
    vis = cv2.addWeighted(vis, 0.7, cyan_layer, 0.3, 0)
    cv2.putText(vis, "DEBUG: pixels detectes (cyan)",
                (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,230,230),1)
    cv2.imshow(title, vis)


def show_crops_grid(detections, max_cols=8):
    """Grille de tous les crops avec leur nom"""
    if not detections: return
    cell = 90
    n    = len(detections)
    cols = min(n, max_cols)
    rows = (n + cols - 1) // cols
    grid = np.zeros((rows*cell, cols*cell, 3), dtype=np.uint8)

    for i, det in enumerate(detections):
        r  = i // cols
        c  = i %  cols
        cr = det["crop"]
        if cr.size > 0:
            res = cv2.resize(cr, (cell-4, cell-4))
            grid[r*cell+2:(r+1)*cell-2, c*cell+2:(c+1)*cell-2] = res

        res2  = det["result"]
        name  = res2["best_match"].split("-")[-1][:12]
        score = res2["score"]
        conf  = res2["confidence"]
        col   = (COLOR_HIGH   if "HIGH"   in conf else
                 COLOR_MEDIUM if "MEDIUM" in conf else COLOR_LOW)
        cv2.putText(grid, name,          (c*cell+3, r*cell+12),
                    cv2.FONT_HERSHEY_SIMPLEX,0.30, col, 1)
        cv2.putText(grid, f"{score*100:.0f}%", (c*cell+3, r*cell+24),
                    cv2.FONT_HERSHEY_SIMPLEX,0.30, col, 1)
        cv2.rectangle(grid,(c*cell+1,r*cell+1),((c+1)*cell-1,(r+1)*cell-1),col,1)

    cv2.imshow("Symboles detectes", grid)


# ═══════════════════════════════════════════════════════════════════
#  MODE IMAGE STATIQUE
# ═══════════════════════════════════════════════════════════════════

def run_image(db, image_path):
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"[ERREUR] Introuvable : {image_path}")
        return

    name = Path(image_path).name
    print(f"\n  Image : {name}")
    t0   = time.time()
    dets = process_frame(frame, db)
    ms   = (time.time()-t0)*1000

    print(f"\n  ✦ {len(dets)} symbole(s) détecté(s)  ({ms:.0f} ms)\n")
    for i, det in enumerate(dets):
        r  = det["result"]
        d  = r["detail"]
        bx,by,bw,bh = det["box"]
        print(f"  [{i+1}] {r['best_match']:<38} "
              f"{r['score']*100:.1f}%  [{r['confidence']}]")
        print(f"       Edge:{d['edge']*100:.0f}%  "
              f"Hu:{d['hu']*100:.0f}%  HOG:{d['hog']*100:.0f}%")
        print(f"       Box : ({bx},{by})  {bw}×{bh}px")
        print(f"       Top3: "
              + " | ".join(f"{t['class']} {t['total']*100:.0f}%"
                           for t in r["top_k"]))
        print()

    display = frame.copy()
    draw_detections(display, dets)
    draw_hud(display, dets, info=name)
    show_debug(frame, "Debug masque couleur")
    show_crops_grid(dets)

    # Redimensionner si trop grande
    dh, dw = display.shape[:2]
    max_w  = 1400
    if dw > max_w:
        sc      = max_w / dw
        display = cv2.resize(display, (max_w, int(dh*sc)))

    cv2.imshow("Cluster Detector", display)
    print("  → Appuyez sur une touche pour fermer")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════
#  MODE DOSSIER
# ═══════════════════════════════════════════════════════════════════

def run_folder(db, folder_path):
    folder = Path(folder_path)
    exts   = {".png",".jpg",".jpeg",".bmp",".webp"}
    images = sorted([f for f in folder.iterdir() if f.suffix.lower() in exts])
    if not images:
        print(f"[ERREUR] Aucune image dans {folder}")
        return

    print(f"\n  {len(images)} image(s)  —  ESPACE=suivante  R=précédente  Q=quitter\n")
    debug = False
    idx   = 0

    while 0 <= idx < len(images):
        img_path = images[idx]
        frame    = cv2.imread(str(img_path))
        if frame is None:
            idx += 1
            continue

        print(f"\n  [{idx+1}/{len(images)}] {img_path.name}")
        t0   = time.time()
        dets = process_frame(frame, db)
        ms   = (time.time()-t0)*1000
        print(f"  {len(dets)} symbole(s)  ({ms:.0f} ms)")
        for det in dets:
            r = det["result"]
            print(f"    → {r['best_match']:<38} "
                  f"{r['score']*100:.1f}% [{r['confidence']}]")

        display = frame.copy()
        draw_detections(display, dets)
        draw_hud(display, dets, info=img_path.name)

        if debug:
            show_debug(frame, "Debug")
        show_crops_grid(dets)

        dh, dw = display.shape[:2]
        if dw > 1400:
            sc      = 1400/dw
            display = cv2.resize(display,(1400,int(dh*sc)))

        cv2.imshow("Cluster Detector", display)
        key = cv2.waitKey(0) & 0xFF
        if   key in (ord('q'), 27):  break
        elif key == ord('r'):         idx = max(0, idx-1)
        elif key == ord('d'):
            debug = not debug
            if not debug: cv2.destroyWindow("Debug")
        else:                         idx += 1

    cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════
#  MODE CAMÉRA
# ═══════════════════════════════════════════════════════════════════

def run_camera(db, camera_id=0):
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERREUR] Caméra {camera_id} inaccessible")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    fps, t_prev  = 0.0, time.time()
    last_dets    = []
    frame_count  = 0
    debug        = False
    EVERY        = 2

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame_count += 1
        t_now  = time.time()
        fps    = 0.9*fps + 0.1/(max(t_now-t_prev,1e-6))
        t_prev = t_now

        if frame_count % EVERY == 0:
            last_dets = process_frame(frame, db)

        display = frame.copy()
        draw_detections(display, last_dets)
        draw_hud(display, last_dets, fps)
        cv2.imshow("Cluster Detector", display)

        if debug:
            show_debug(frame, "Debug")

        key = cv2.waitKey(1) & 0xFF
        if   key in (ord('q'),27):  break
        elif key == ord('d'):
            debug = not debug
            if not debug: cv2.destroyWindow("Debug")

    cap.release()
    cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cluster Detector — dialogue si aucun argument")
    parser.add_argument("--image",  type=str, default=None)
    parser.add_argument("--folder", type=str, default=None)
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--db",     type=str, default=DB_PATH)
    args = parser.parse_args()

    db = build_database(args.db)

    # ── Aucun argument → dialogue interactif ──────────────────────
    if not args.image and not args.folder and args.camera is None:
        print("\n" + "="*50)
        print("  CLUSTER DETECTOR — Sélection du mode")
        print("="*50)
        print("\n  [1] Choisir une image (dialogue)")
        print("  [2] Choisir un dossier d'images (dialogue)")
        print("  [3] Caméra webcam (index 0)")
        print("  [4] Caméra index 1")
        choix = input("\n  Votre choix (1/2/3/4) : ").strip()

        if choix == "1":
            path = pick_image_file()
            if path: run_image(db, path)
            else:    print("  Annulé.")
        elif choix == "2":
            path = pick_folder()
            if path: run_folder(db, path)
            else:    print("  Annulé.")
        elif choix == "3":
            run_camera(db, 0)
        elif choix == "4":
            run_camera(db, 1)
        else:
            print("  Choix invalide.")

    elif args.image:
        run_image(db, args.image)
    elif args.folder:
        run_folder(db, args.folder)
    else:
        run_camera(db, args.camera)