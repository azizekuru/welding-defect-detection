"""Create a contact sheet of the 30 development images with their ground-truth labels.

Run from the repository root:
    .\.venv\Scripts\python.exe scripts\create_labeled_contact_sheet.py
"""
from pathlib import Path
import csv
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "outputs" / "development" / "private_manifest.csv"
IMAGE_DIR = ROOT / "outputs" / "development" / "images"
OUTPUT = ROOT / "outputs" / "development" / "labeled_contact_sheet.jpg"

CLASSES = ("pore", "deposit", "discontinuity", "stain")
COLS = 3
CELL_W = 560
CELL_H = 210
IMAGE_W = 520
IMAGE_H = 100
SCALE = 4

def main():
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)
    rows = list(csv.DictReader(MANIFEST.open("r", newline="", encoding="utf-8-sig")))
    if not rows:
        raise RuntimeError("Manifest is empty.")

    canvas = np.full((len(rows) // COLS * CELL_H + (len(rows) % COLS != 0) * CELL_H,
                      COLS * CELL_W, 3), 248, dtype=np.uint8)

    for i, row in enumerate(rows):
        image_path = IMAGE_DIR / f'{row["sample_id"]}.png'
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(image_path)

        # Enlarge tiny source crops without inventing image detail.
        enlarged = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        h, w = enlarged.shape
        if w > IMAGE_W or h > IMAGE_H:
            factor = min(IMAGE_W / w, IMAGE_H / h)
            enlarged = cv2.resize(enlarged, (int(w * factor), int(h * factor)),
                                  interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(enlarged, cv2.COLOR_GRAY2BGR)

        x = (i % COLS) * CELL_W
        y = (i // COLS) * CELL_H
        cv2.rectangle(canvas, (x + 8, y + 8), (x + CELL_W - 8, y + CELL_H - 8),
                      (220, 220, 220), 1)
        cv2.putText(canvas, row["sample_id"], (x + 18, y + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)

        ih, iw = rgb.shape[:2]
        px = x + 18
        py = y + 48
        canvas[py:py + ih, px:px + iw] = rgb

        labels = [name for name in CLASSES if row.get(name, "0") == "1"]
        label_text = ", ".join(labels) if labels else "NO ANNOTATED DEFECT"
        cv2.putText(canvas, label_text, (x + 18, y + 178),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 30, 30), 1, cv2.LINE_AA)
        dims = f'{row["width"]}x{row["height"]}'
        cv2.putText(canvas, dims, (x + CELL_W - 105, y + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(OUTPUT), canvas):
        raise RuntimeError(f"Could not write {OUTPUT}")
    print(f"Created: {OUTPUT}")
    print(f"Images: {len(rows)}")
    print("Labels come from the annotation manifest; image enlargement is nearest-neighbor only.")

if __name__ == "__main__":
    main()
