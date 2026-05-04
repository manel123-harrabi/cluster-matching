"""
Pipeline universel d'isolation de symbole coloré
═══════════════════════════════════════════════════
Fonctionne sur TOUTES les couleurs (orange, rouge, jaune, vert, bleu, cyan, magenta…)
Détecte automatiquement la couleur dominante du symbole et préserve sa couleur d'origine.
Gère les images bruitées ou à faible contraste.

Usage — image unique :
    python pipeline_symbole_universel.py -i chemin/image.jpg -o ./output

Usage — dossier entier (récursif, toutes sous-catégories) :
    python pipeline_symbole_universel.py -i "database matching" -o ./output --batch

Sorties générées pour chaque image (dans output/<sous-dossier>/) :
    <nom>_symbol_color.png   ← résultat principal : symbole isolé, couleur préservée
    <nom>_dashboard.png      ← tableau de bord complet (toutes les étapes)
    <nom>_mask.png           ← masque binaire nettoyé
    <nom>_contours.png       ← contours épaissis
    <nom>_binary.png         ← image binarisée (Otsu)
    <nom>_clahe.png          ← niveaux de gris avec CLAHE

Dépendances :
    pip install opencv-python numpy matplotlib
"""

import cv2
import numpy as np
import os
import argparse
import matplotlib
matplotlib.use("Agg")          # Pas de fenêtre GUI — sauvegarde directe en PNG
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ══════════════════════════════════════════════════════════
#  CHEMINS PAR DÉFAUT  (modifiez ici si besoin)
# ══════════════════════════════════════════════════════════
DEFAULT_INPUT  = r"C:\Users\pc\Desktop\cluster matching\database matching"    # Dossier ou image d'entrée
DEFAULT_OUTPUT = r"C:\Users\pc\Desktop\cluster matching\datasets(1)"               # Dossier de sortie


# ══════════════════════════════════════════════════════════
#  PARAMÈTRES DU PIPELINE  (ajustables)
# ══════════════════════════════════════════════════════════
OUTPUT_SIZE    = 64        # Côté des miniatures finales (pixels)
CLAHE_CLIP     = 3.0       # Contraste limit pour CLAHE
CLAHE_GRID     = (8, 8)    # Grille CLAHE
MORPH_KERNEL   = 5         # Noyau morphologique (doit être impair)
CONTOUR_THICK  = 3         # Épaisseur des contours dessinés
MIN_AREA_RATIO = 0.0005    # Surface min du symbole = 0.05 % de l'image (adaptatif)

# Seuils HSV pour considérer un pixel comme "coloré" (non gris/noir)
S_MIN = 50    # Saturation minimale
V_MIN = 30    # Luminosité minimale
V_MAX = 250   # Luminosité maximale (évite le blanc pur)
HUE_MARGIN = 20  # Marge (±°) autour du pic de teinte détecté

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ══════════════════════════════════════════════════════════
#  ÉTAPE 1 — CHARGEMENT
# ══════════════════════════════════════════════════════════
def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image introuvable : {path}")
    return img


# ══════════════════════════════════════════════════════════
#  ÉTAPE 2 — DÉBRUITAGE
# ══════════════════════════════════════════════════════════
def denoise(img: np.ndarray) -> np.ndarray:
    """Filtre bilatéral : lisse le bruit sans détruire les contours."""
    return cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)


# ══════════════════════════════════════════════════════════
#  ÉTAPE 3 — DÉTECTION AUTOMATIQUE DE LA COULEUR DOMINANTE
# ══════════════════════════════════════════════════════════
def detect_dominant_hue_range(img_bgr: np.ndarray) -> tuple:
    """
    Analyse l'histogramme de teinte (H) sur les pixels saturés.
    Retourne (lower_hsv, upper_hsv, hue_center).
    Gère automatiquement le cas particulier du rouge (wrap-around à 0/180).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Sélectionner uniquement les pixels colorés (saturés + lumineux)
    colored = cv2.inRange(hsv,
                          np.array([0, S_MIN, V_MIN]),
                          np.array([180, 255, V_MAX]))
    hues = hsv[:, :, 0][colored > 0]

    if len(hues) == 0:
        # Aucun pixel coloré → plage neutre (gris/blanc)
        return np.array([0, 0, 80]), np.array([180, 50, 255]), -1

    # Histogramme de teinte sur [0, 180) avec 36 bins (= 5° par bin)
    hist, edges = np.histogram(hues, bins=36, range=(0, 180))
    peak_bin   = int(np.argmax(hist))
    h_center   = int(edges[peak_bin] + edges[peak_bin + 1]) // 2

    lower = np.array([max(0,   h_center - HUE_MARGIN), S_MIN, V_MIN])
    upper = np.array([min(180, h_center + HUE_MARGIN), 255,   V_MAX])
    return lower, upper, h_center


def hue_to_color_name(h_center: int) -> str:
    """Convertit un centre de teinte HSV OpenCV (0–180) en nom français."""
    if h_center < 0:
        return "gris/blanc"
    deg = h_center * 2   # OpenCV H ∈ [0,180] → réel ∈ [0,360]
    if deg < 15 or deg >= 345:  return "rouge"
    if deg < 45:                return "orange"
    if deg < 75:                return "jaune"
    if deg < 150:               return "vert"
    if deg < 195:               return "cyan"
    if deg < 255:               return "bleu"
    if deg < 345:               return "magenta/rose"
    return "rouge"


# ══════════════════════════════════════════════════════════
#  ÉTAPE 4 — SEGMENTATION COULEUR (masque brut)
# ══════════════════════════════════════════════════════════
def create_color_mask(img_bgr: np.ndarray,
                      lower: np.ndarray,
                      upper: np.ndarray) -> np.ndarray:
    """
    Masque binaire HSV.
    Gère le cas rouge : wrap-around en fusionnant [0..upper] et [155..180].
    """
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)

    # Cas rouge (teinte proche de 0)
    if int(lower[0]) == 0 and int(upper[0]) < 25:
        lower_wrap = np.array([155, int(lower[1]), int(lower[2])])
        upper_wrap = np.array([180, 255,           int(upper[2])])
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower_wrap, upper_wrap))

    return mask


# ══════════════════════════════════════════════════════════
#  ÉTAPE 5 — NETTOYAGE DU MASQUE (morphologie)
# ══════════════════════════════════════════════════════════
def clean_mask(mask: np.ndarray) -> np.ndarray:
    """
    1. Fermeture morphologique → comble les petits trous
    2. Ouverture morphologique → supprime les artefacts isolés
    3. Filtre les petits contours (surface < MIN_AREA_RATIO × taille image)
    """
    total_px = mask.shape[0] * mask.shape[1]
    min_area = max(100, int(total_px * MIN_AREA_RATIO))

    k      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (MORPH_KERNEL, MORPH_KERNEL))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN,  k, iterations=1)

    cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean   = np.zeros_like(opened)
    for cnt in cnts:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(clean, [cnt], -1, 255, cv2.FILLED)
    return clean


# ══════════════════════════════════════════════════════════
#  ÉTAPE 6 — CONTOURS
# ══════════════════════════════════════════════════════════
def draw_contours(mask: np.ndarray, thickness: int = CONTOUR_THICK) -> np.ndarray:
    """Dessine les contours du masque sur fond noir (image BGR)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    canvas  = np.zeros((*mask.shape, 3), dtype=np.uint8)
    cv2.drawContours(canvas, cnts, -1, (255, 255, 255), thickness=thickness)
    return canvas


# ══════════════════════════════════════════════════════════
#  ÉTAPE 7 — CLAHE + BINARISATION OTSU
# ══════════════════════════════════════════════════════════
def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    return clahe.apply(gray)


def otsu_binary(clahe_gray: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(clahe_gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


# ══════════════════════════════════════════════════════════
#  ÉTAPE 8 — ISOLATION DU SYMBOLE COLORÉ (résultat final)
# ══════════════════════════════════════════════════════════
def isolate_symbol(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Applique le masque → symbole sur fond noir, couleur d'origine préservée."""
    return cv2.bitwise_and(img_bgr, img_bgr, mask=mask)


# ══════════════════════════════════════════════════════════
#  UTILITAIRES
# ══════════════════════════════════════════════════════════
def resize_sq(img: np.ndarray, size: int = OUTPUT_SIZE) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def compute_info(mask: np.ndarray, h_center: int) -> dict:
    pixels = int(np.count_nonzero(mask))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    aspect  = 1.0
    if cnts:
        x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        aspect = round(w / max(h, 1), 2)
    return {
        "Couleur détectée": hue_to_color_name(h_center),
        "Aspect ratio":     aspect,
        "Pixels symbole":   pixels,
    }


# ══════════════════════════════════════════════════════════
#  VISUALISATION — TABLEAU DE BORD
# ══════════════════════════════════════════════════════════
def save_dashboard(results: dict, out_path: str):
    def bgr2rgb(img):
        return img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(22, 14), facecolor="#0d0d0d")
    fig.suptitle("RÉSULTAT DU PIPELINE AMÉLIORÉ",
                 color="#7fff00", fontsize=18, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(3, 6, figure=fig,
                           hspace=0.45, wspace=0.1,
                           left=0.02, right=0.98, top=0.93, bottom=0.02)

    # Ligne 1 — étapes intermédiaires
    top_items = [
        ("Image Originale",          results["original"],    False),
        ("Masque Initial (brut)",    results["mask_raw"],    True),
        ("Masque Nettoyé",           results["mask_clean"],  True),
        ("Contours",                 results["contours"],    False),
        ("Niveaux de Gris\n(CLAHE)", results["clahe"],      True),
        ("Binaire Final",            results["binary"],      True),
    ]
    for col, (title, img, gray) in enumerate(top_items):
        ax = fig.add_subplot(gs[0, col])
        ax.set_title(title, color="white", fontsize=8, pad=4)
        ax.imshow(bgr2rgb(img), cmap="gray" if gray else None)
        ax.axis("off")

    # Ligne 2 — résultats principaux
    ax_sym = fig.add_subplot(gs[1, :3])
    ax_sym.set_title("SYMBOLE COULEUR ISOLÉ (AMÉLIORÉ)",
                     color="#7fff00", fontsize=11, fontweight="bold", pad=6)
    ax_sym.imshow(bgr2rgb(results["symbol_color"]))
    ax_sym.axis("off")

    ax_cnt = fig.add_subplot(gs[1, 3:])
    ax_cnt.set_title("CONTOURS AMÉLIORÉS (ÉPAISSIS)",
                     color="#7fff00", fontsize=11, fontweight="bold", pad=6)
    ax_cnt.imshow(bgr2rgb(results["contours_thick"]))
    ax_cnt.axis("off")

    # Ligne 3 — miniatures 64×64 + info
    mini_items = [
        ("Masque 64×64",        "mask64",     True),
        ("Contours 64×64",      "contours64", False),
        ("Gris (CLAHE) 64×64",  "clahe64",    True),
        ("Binaire 64×64",       "binary64",   True),
        ("Couleur 64×64",       "color64",    False),
    ]
    for col, (lbl, key, gray) in enumerate(mini_items):
        ax = fig.add_subplot(gs[2, col])
        ax.set_title(lbl, color="white", fontsize=7, pad=3)
        ax.imshow(bgr2rgb(results[key]), cmap="gray" if gray else None)
        ax.axis("off")

    ax_info = fig.add_subplot(gs[2, 5])
    ax_info.axis("off")
    info_text = "INFORMATIONS\n\n" + \
                "\n".join(f"{k} : {v}" for k, v in results["info"].items())
    ax_info.text(0.05, 0.95, info_text, color="white", fontsize=8,
                 va="top", ha="left", transform=ax_info.transAxes,
                 bbox=dict(boxstyle="round", facecolor="#1a1a1a",
                           edgecolor="#7fff00", linewidth=1.5))

    plt.savefig(out_path, dpi=110, bbox_inches="tight", facecolor="#0d0d0d")
    plt.close(fig)


# ══════════════════════════════════════════════════════════
#  PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════
def run_pipeline(input_path: str, output_dir: str) -> dict | None:
    """
    Exécute toutes les étapes du pipeline sur une image.
    Sauvegarde les résultats dans output_dir.
    Retourne le dict des résultats (ou None si erreur).
    """
    # ── Chargement
    try:
        original = load_image(input_path)
    except FileNotFoundError as e:
        print(f"  [ERREUR] {e}")
        return None

    # ── Débruitage
    denoised = denoise(original)

    # ── Détection automatique de la couleur dominante
    lower, upper, h_center = detect_dominant_hue_range(denoised)

    # ── Segmentation couleur
    mask_raw   = create_color_mask(denoised, lower, upper)

    # ── Nettoyage du masque
    mask_clean = clean_mask(mask_raw)

    # ── Contours
    contours_img   = draw_contours(mask_clean, thickness=2)
    contours_thick = draw_contours(mask_clean, thickness=CONTOUR_THICK)

    # ── CLAHE + Binarisation
    clahe_img  = apply_clahe(denoised)
    binary_img = otsu_binary(clahe_img)

    # ── Isolation du symbole coloré (résultat principal)
    symbol_color = isolate_symbol(denoised, mask_clean)

    # ── Miniatures 64×64
    results = {
        "original":       original,
        "mask_raw":       mask_raw,
        "mask_clean":     mask_clean,
        "contours":       contours_img,
        "contours_thick": contours_thick,
        "clahe":          clahe_img,
        "binary":         binary_img,
        "symbol_color":   symbol_color,
        "mask64":         resize_sq(mask_clean),
        "contours64":     resize_sq(contours_img),
        "clahe64":        resize_sq(clahe_img),
        "binary64":       resize_sq(binary_img),
        "color64":        resize_sq(symbol_color),
        "info":           compute_info(mask_clean, h_center),
    }

    # ── Sauvegarde
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(input_path))[0]

    cv2.imwrite(os.path.join(output_dir, f"{base}_symbol_color.png"), symbol_color)
    cv2.imwrite(os.path.join(output_dir, f"{base}_mask.png"),         mask_clean)
    cv2.imwrite(os.path.join(output_dir, f"{base}_contours.png"),     contours_thick)
    cv2.imwrite(os.path.join(output_dir, f"{base}_binary.png"),       binary_img)
    cv2.imwrite(os.path.join(output_dir, f"{base}_clahe.png"),        clahe_img)
    save_dashboard(results, os.path.join(output_dir, f"{base}_dashboard.png"))

    return results


# ══════════════════════════════════════════════════════════
#  MODE BATCH — TRAITEMENT D'UN DOSSIER ENTIER
# ══════════════════════════════════════════════════════════
def batch_process(input_root: str, output_root: str):
    """
    Parcourt input_root récursivement.
    Pour chaque image, reproduit l'arborescence dans output_root.
    """
    all_images = []
    for dirpath, _, filenames in os.walk(input_root):
        for f in filenames:
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                all_images.append(os.path.join(dirpath, f))

    total = len(all_images)
    print(f"\n{'═'*70}")
    print(f"  MODE BATCH — {total} images trouvées")
    print(f"  Entrée  : {input_root}")
    print(f"  Sortie  : {output_root}")
    print(f"{'═'*70}")

    ok = 0
    for i, img_path in enumerate(sorted(all_images), 1):
        # Reproduit la structure de sous-dossiers
        rel    = os.path.relpath(os.path.dirname(img_path), input_root)
        outd   = os.path.join(output_root, rel)

        r = run_pipeline(img_path, outd)
        if r:
            color  = r["info"]["Couleur détectée"]
            pixels = r["info"]["Pixels symbole"]
            print(f"  [{i:3d}/{total}] {os.path.basename(img_path)[:55]:55s}"
                  f" | {color:10s} | px={pixels:7d}")
            ok += 1
        else:
            print(f"  [{i:3d}/{total}] {os.path.basename(img_path)[:55]:55s} | ERREUR")

    print(f"\n{'═'*70}")
    print(f"  Terminé : {ok}/{total} images traitées avec succès.")
    print(f"  Résultats dans : {output_root}")
    print(f"{'═'*70}\n")


# ══════════════════════════════════════════════════════════
#  POINT D'ENTRÉE CLI
# ══════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(
        description="Pipeline universel d'isolation de symbole coloré.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples :
  # Image unique
  python pipeline_symbole_universel.py -i image.jpg -o ./output

  # Dossier entier (récursif)
  python pipeline_symbole_universel.py -i "database matching" -o ./output --batch

  # Ajuster la détection (ex: symboles très peu saturés)
  python pipeline_symbole_universel.py -i image.jpg -o ./output --s-min 30
        """
    )
    p.add_argument("--input",  "-i",
                   default=DEFAULT_INPUT,
                   help=f"Image ou dossier d'entrée (défaut: {DEFAULT_INPUT})")
    p.add_argument("--output", "-o",
                   default=DEFAULT_OUTPUT,
                   help=f"Dossier de sortie (défaut: {DEFAULT_OUTPUT})")
    p.add_argument("--batch",  "-b", action="store_true",
                   help="Traiter tout le dossier --input récursivement")
    p.add_argument("--s-min",  type=int, default=S_MIN,
                   help=f"Saturation minimale pour détecter une couleur (défaut {S_MIN})")
    p.add_argument("--v-min",  type=int, default=V_MIN,
                   help=f"Luminosité minimale (défaut {V_MIN})")
    p.add_argument("--margin", type=int, default=HUE_MARGIN,
                   help=f"Marge ±° autour du pic de teinte (défaut {HUE_MARGIN})")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Appliquer les paramètres CLI aux variables globales
    S_MIN      = args.s_min
    V_MIN      = args.v_min
    HUE_MARGIN = args.margin

    if args.batch or os.path.isdir(args.input):
        batch_process(args.input, args.output)
    else:
        print(f"\nTraitement de : {args.input}")
        r = run_pipeline(args.input, args.output)
        if r:
            print("\n── INFORMATIONS ──")
            for k, v in r["info"].items():
                print(f"   {k} : {v}")
            print(f"\n   Résultats sauvegardés dans : {args.output}/")