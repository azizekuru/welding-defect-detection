"""Pilot: contrast and illumination preprocessing for weld-seam crops.

Run from the repository root:
    .\.venv\Scripts\python.exe scripts\run_contrast_illumination_pilot.py

This script uses classical OpenCV operations only. Gemini is used only for
image-level multi-label classification, with the existing pilot runner.
"""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ("dev_002", "dev_014", "dev_015")
SOURCE = ROOT / "outputs" / "development" / "images"
INPUT = ROOT / "outputs" / "contrast-illumination-pilot-input"
OUTPUT = ROOT / "outputs" / "gemini-contrast-illumination-pilot-v1"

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

def prepare():
    import cv2
    import numpy as np

    for variant in VARIANTS:
        (INPUT / variant).mkdir(parents=True, exist_ok=True)

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID,
    )

    for sample in SAMPLES:
        source_path = SOURCE / f"{sample}.png"
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        image = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.dtype != np.uint8:
            raise RuntimeError(f"Could not read uint8 grayscale image: {source_path}")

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
        }

        # Estimate slowly varying illumination, subtract it, and recenter
        # intensities. This is a classical image-processing operation.
        background = cv2.GaussianBlur(
            image, (0, 0), sigmaX=BACKGROUND_SIGMA, sigmaY=BACKGROUND_SIGMA
        )
        corrected = image.astype(np.float32) - background.astype(np.float32) + 128.0
        outputs["gaussian_background_correction"] = np.clip(
            corrected, 0, 255
        ).astype(np.uint8)

        for variant, result in outputs.items():
            destination = INPUT / variant / f"{sample}.png"
            if not cv2.imwrite(str(destination), result):
                raise RuntimeError(f"Could not write {destination}")

    print(f"Prepared {len(SAMPLES)} images x {len(VARIANTS)} variants.")
    print(f"CLAHE: clipLimit={CLAHE_CLIP_LIMIT}, tileGrid={CLAHE_TILE_GRID}")
    print(f"Gamma: {GAMMA}; Gaussian background sigma: {BACKGROUND_SIGMA}")
    print(f"Input: {INPUT}")

def run():
    import run_gemini_pilot as engine

    engine.VARIANTS = VARIANTS
    sys.argv = [
        "run_gemini_pilot.py",
        "--model", "gemini-3.1-flash-lite",
        "--samples", *SAMPLES,
        "--variants", *VARIANTS,
        "--input", str(INPUT),
        "--output", str(OUTPUT),
        "--interval", "6",
        "--timeout", "300",
    ]
    # Resume an interrupted run without deleting successful responses.
    if (OUTPUT / "run_config.json").is_file():
        sys.argv.append("--resume")

    engine.main()
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "evaluate_pilot.py"),
            "--run", str(OUTPUT),
        ],
        cwd=ROOT,
        check=True,
    )

if __name__ == "__main__":
    prepare()
    run()
