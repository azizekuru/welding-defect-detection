"""30-image matched development comparison for contrast/illumination methods.

Run from the repository root:
    .\.venv\Scripts\python.exe scripts\run_contrast_illumination_development.py --dry-run
    .\.venv\Scripts\python.exe scripts\run_contrast_illumination_development.py

Classical preprocessing is performed with OpenCV. Gemini receives only anonymous
processed images; labels remain local for offline evaluation.
"""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "development" / "images"
INPUT = ROOT / "outputs" / "contrast-illumination-development-input"
SEED_RUN = ROOT / "outputs" / "gemini-contrast-illumination-pilot-v1"
OUTPUT = ROOT / "outputs" / "gemini-contrast-illumination-development-v1"
MODEL = "gemini-3.1-flash-lite"

VARIANTS = (
    "original",
    "clahe",
    "gamma_0_8",
    "linear_normalization",
    "gaussian_background_correction",
)
GAMMA = 0.8
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
BACKGROUND_SIGMA = 7.0

def prepare_images():
    import cv2
    import numpy as np

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID,
    )
    for variant in VARIANTS:
        (INPUT / variant).mkdir(parents=True, exist_ok=True)

    for i in range(1, 31):
        sample = f"dev_{i:03d}"
        source_path = SOURCE / f"{sample}.png"
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        image = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.dtype != np.uint8:
            raise RuntimeError(f"Expected uint8 grayscale image: {source_path}")

        background = cv2.GaussianBlur(
            image, (0, 0), sigmaX=BACKGROUND_SIGMA, sigmaY=BACKGROUND_SIGMA
        )
        corrected = image.astype(np.float32) - background.astype(np.float32) + 128.0

        outputs = {
            "original": image,
            "clahe": clahe.apply(image),
            "gamma_0_8": np.clip(
                np.power(image.astype(np.float32) / 255.0, GAMMA) * 255.0,
                0, 255
            ).astype(np.uint8),
            "linear_normalization": cv2.normalize(
                image, None, 0, 255, cv2.NORM_MINMAX
            ),
            "gaussian_background_correction": np.clip(
                corrected, 0, 255
            ).astype(np.uint8),
        }

        for variant, result in outputs.items():
            destination = INPUT / variant / f"{sample}.png"
            # Pilot files are preserved byte-for-byte if they already exist;
            # verify them rather than silently changing a seeded input.
            if destination.exists():
                existing = cv2.imread(str(destination), cv2.IMREAD_GRAYSCALE)
                if existing is None or not np.array_equal(existing, result):
                    raise RuntimeError(
                        f"Existing prepared image differs; refusing to overwrite: {destination}"
                    )
            else:
                if not cv2.imwrite(str(destination), result):
                    raise RuntimeError(f"Could not write {destination}")

    print(f"Prepared/verified 30 images x {len(VARIANTS)} variants.")
    print(f"Input: {INPUT}")
    print(f"Seed pilot: {SEED_RUN}")
    print(f"Development output: {OUTPUT}")

def run_development(dry_run=False):
    import run_development as engine

    # run_development builds its task matrix from pilot.VARIANTS.
    engine.pilot.VARIANTS = VARIANTS
    sys.argv = [
        "run_development.py",
        "--model", MODEL,
        "--input", str(INPUT),
        "--seed-run", str(SEED_RUN),
        "--output", str(OUTPUT),
        "--truth", str(ROOT / "outputs" / "development" / "private_manifest.csv"),
        "--interval", "6",
        "--timeout", "300",
        "--max-retries", "2",
    ]
    if dry_run:
        sys.argv.append("--dry-run")
    return engine.main()

if __name__ == "__main__":
    dry = "--dry-run" in sys.argv[1:]
    prepare_images()
    raise SystemExit(run_development(dry))
