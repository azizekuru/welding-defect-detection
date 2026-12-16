"""Pilot comparison: Gaussian blur, black-hat, and their combination."""
from __future__ import annotations
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_gemini_pilot as engine

MODEL = "gemini-3.1-flash-lite"
SAMPLES = ["dev_001", "dev_004", "dev_006", "dev_008"]
VARIANTS = ["original", "gaussian_blur", "blackhat_only", "gaussian_blackhat"]
SOURCE_DIR = ROOT / "outputs/development/images"
INPUT_DIR = ROOT / "outputs/gaussian-blackhat-pilot-input"
OUTPUT_DIR = ROOT / "outputs/gemini-gaussian-blackhat-pilot-v1"

# Parameters carried forward from the experiment plan:
GAUSSIAN_KERNEL = (3, 3)
GAUSSIAN_SIGMA = 0.5
BLACKHAT_KERNEL_SIZE = (9, 9)
BLACKHAT_KERNEL = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, BLACKHAT_KERNEL_SIZE
)

def apply_method(gray: np.ndarray, variant: str) -> np.ndarray:
    if variant == "original":
        return gray.copy()

    if variant == "gaussian_blur":
        return cv2.GaussianBlur(
            gray, GAUSSIAN_KERNEL, sigmaX=GAUSSIAN_SIGMA,
            sigmaY=GAUSSIAN_SIGMA, borderType=cv2.BORDER_REFLECT
        )

    if variant == "blackhat_only":
        return cv2.morphologyEx(
            gray, cv2.MORPH_BLACKHAT, BLACKHAT_KERNEL,
            iterations=1, borderType=cv2.BORDER_REFLECT
        )

    if variant == "gaussian_blackhat":
        blurred = cv2.GaussianBlur(
            gray, GAUSSIAN_KERNEL, sigmaX=GAUSSIAN_SIGMA,
            sigmaY=GAUSSIAN_SIGMA, borderType=cv2.BORDER_REFLECT
        )
        return cv2.morphologyEx(
            blurred, cv2.MORPH_BLACKHAT, BLACKHAT_KERNEL,
            iterations=1, borderType=cv2.BORDER_REFLECT
        )

    raise ValueError(f"Unknown variant: {variant}")

def prepare():
    for variant in VARIANTS:
        folder = INPUT_DIR / variant
        folder.mkdir(parents=True, exist_ok=True)
        for sample in SAMPLES:
            source = SOURCE_DIR / f"{sample}.png"
            if not source.is_file():
                raise FileNotFoundError(source)
            gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"Cannot read {source}")
            processed = apply_method(gray, variant)
            ok, encoded = cv2.imencode(".png", processed)
            if not ok:
                raise RuntimeError(f"Could not encode {sample}/{variant}")
            destination = folder / f"{sample}.png"
            data = encoded.tobytes()
            if destination.exists() and destination.read_bytes() != data:
                raise RuntimeError(
                    f"Prepared image differs; refusing overwrite: {destination}"
                )
            if not destination.exists():
                destination.write_bytes(data)

    print(
        f"Prepared {len(SAMPLES)} images x {len(VARIANTS)} conditions "
        f"= {len(SAMPLES) * len(VARIANTS)} tasks."
    )
    print(f"Input: {INPUT_DIR}")
    print(f"Pilot output: {OUTPUT_DIR}")

def run():
    engine.VARIANTS = VARIANTS
    sys.argv = [
        str(ROOT / "scripts/run_gemini_pilot.py"),
        "--model", MODEL,
        "--samples", *SAMPLES,
        "--variants", *VARIANTS,
        "--input", str(INPUT_DIR),
        "--output", str(OUTPUT_DIR),
        "--interval", "6",
        "--timeout", "300",
    ]
    if (OUTPUT_DIR / "run_config.json").is_file():
        sys.argv.append("--resume")
    engine.main()

if __name__ == "__main__":
    prepare()
    run()
