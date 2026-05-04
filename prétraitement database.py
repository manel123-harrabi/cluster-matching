import cv2
import numpy as np
from pathlib import Path
import shutil

# =========================================================
# CONFIGURATION
# =========================================================

INPUT_DB = r"C:\Users\pc\Desktop\cluster matching\database matching"
OUTPUT_DB = r"C:\Users\pc\Desktop\cluster matching\database_processed_simple"

TARGET_SIZE = 128
MIN_AREA = 20


# =========================================================
# OUTILS
# =========================================================

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def is_image_file(path):
    return path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def choose_first_image(image_files):
    return image_files[0]


# =========================================================
# PIPELINE SIMPLE
# =========================================================

def preprocess_one_image(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # masque couleur orange / jaune
    mask1 = cv2.inRange(hsv, (5, 50, 50), (25, 255, 255))
    mask2 = cv2.inRange(hsv, (15, 50, 80), (40, 255, 255))
    mask = mask1 | mask2

    # nettoyage
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # garder composants importants
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean_mask = np.zeros_like(mask)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area > MIN_AREA:
            clean_mask[labels == i] = 255

    # si aucun symbole détecté
    if cv2.countNonZero(clean_mask) == 0:
        return None

    # image finale : fond noir + symbole orange
    result = np.zeros_like(img)
    result[clean_mask > 0] = (0, 140, 255)

    # crop
    ys, xs = np.where(clean_mask > 0)

    x1, y1 = xs.min(), ys.min()
    x2, y2 = xs.max(), ys.max()

    result = result[y1:y2 + 1, x1:x2 + 1]

    # resize final
    result = cv2.resize(result, (TARGET_SIZE, TARGET_SIZE))

    return result


# =========================================================
# TRAITEMENT DATABASE
# =========================================================

def process_database(input_db, output_db):
    input_root = Path(input_db)
    output_root = Path(output_db)

    if not input_root.exists():
        print("ERREUR : dossier database introuvable")
        print(input_root)
        return

    if output_root.exists():
        shutil.rmtree(output_root)

    ensure_dir(output_root)

    class_dirs = sorted([d for d in input_root.iterdir() if d.is_dir()])

    print(f"{len(class_dirs)} classes trouvées")

    for class_dir in class_dirs:
        class_name = class_dir.name

        image_files = sorted([
            f for f in class_dir.iterdir()
            if f.is_file() and is_image_file(f)
        ])

        if not image_files:
            print(f"[WARN] aucune image dans : {class_name}")
            continue

        img_path = choose_first_image(image_files)

        print("=" * 60)
        print(f"Classe : {class_name}")
        print(f"Image utilisée : {img_path.name}")

        img = cv2.imread(str(img_path))

        if img is None:
            print("Image non lisible")
            continue

        processed = preprocess_one_image(img)

        if processed is None:
            print("Aucun symbole détecté")
            continue

        out_class_dir = output_root / class_name
        ensure_dir(out_class_dir)

        out_path = out_class_dir / f"{class_name}_reference.png"

        cv2.imwrite(str(out_path), processed)

        print(f"OK sauvegardé : {out_path}")

    print("\nFIN")
    print(f"Database processed créée ici : {output_root}")


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    process_database(INPUT_DB, OUTPUT_DB)