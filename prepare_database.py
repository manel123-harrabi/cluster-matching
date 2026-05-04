import cv2
import os
import numpy as np

input_root = r"C:\Users\pc\Desktop\cluster matching\database matching"
output_root = r"C:\Users\pc\Desktop\cluster matching\database_processed"

os.makedirs(output_root, exist_ok=True)

valid_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
target_size = 64

for class_name in os.listdir(input_root):
    class_input_path = os.path.join(input_root, class_name)

    if not os.path.isdir(class_input_path):
        continue

    class_output_path = os.path.join(output_root, class_name)
    os.makedirs(class_output_path, exist_ok=True)

    image_index = 1

    for file_name in os.listdir(class_input_path):
        if not file_name.lower().endswith(valid_extensions):
            continue

        input_image_path = os.path.join(class_input_path, file_name)
        img = cv2.imread(input_image_path)

        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # flou léger pour réduire bruit
        blur = cv2.GaussianBlur(gray, (3, 3), 0)

        # masque du symbole lumineux
        _, mask = cv2.threshold(
            blur, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # nettoyage morphologique
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # trouver contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            continue

        # garder le plus grand contour = symbole
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)

        # crop symbole
        crop_gray = gray[y:y+h, x:x+w]
        crop_mask = mask[y:y+h, x:x+w]

        # appliquer masque
        symbol = cv2.bitwise_and(crop_gray, crop_gray, mask=crop_mask)

        # créer canvas carré
        size = max(w, h)
        canvas = np.zeros((size, size), dtype=np.uint8)

        x_offset = (size - w) // 2
        y_offset = (size - h) // 2

        canvas[y_offset:y_offset+h, x_offset:x_offset+w] = symbol

        # resize normalisé
        final = cv2.resize(canvas, (target_size, target_size))

        save_path = os.path.join(
            class_output_path,
            f"symbol_{image_index}.png"
        )

        cv2.imwrite(save_path, final)

        image_index += 1

print("Done: database processed cleaned.")