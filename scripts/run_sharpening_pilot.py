"""Pilot comparison of classical sharpening / edge-enhancement methods."""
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
VARIANTS = ["original", "unsharp_mask", "high_boost", "laplacian_sharpen"]
SOURCE_DIR = ROOT / "outputs/development/images"
INPUT_DIR = ROOT / "outputs/sharpening-pilot-input"
OUTPUT_DIR = ROOT / "outputs/gemini-sharpening-pilot-v1"

def apply_sharpening(gray, variant):
    image = gray.astype(np.float32)
    if variant == "original":
        return gray.copy()
    if variant in ("unsharp_mask", "high_boost"):
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0, sigmaY=1.0)
        amount = 0.8 if variant == "unsharp_mask" else 1.5
        return np.clip(image + amount * (image - blurred), 0, 255).astype(np.uint8)
    if variant == "laplacian_sharpen":
        lap = cv2.Laplacian(image, cv2.CV_32F, ksize=3, borderType=cv2.BORDER_REFLECT)
        return np.clip(image - 0.3 * lap, 0, 255).astype(np.uint8)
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
            ok, encoded = cv2.imencode(".png", apply_sharpening(gray, variant))
            if not ok:
                raise RuntimeError(f"Could not encode {sample}/{variant}")
            destination = folder / f"{sample}.png"
            data = encoded.tobytes()
            if destination.exists() and destination.read_bytes() != data:
                raise RuntimeError(f"Prepared image differs; refusing overwrite: {destination}")
            if not destination.exists():
                destination.write_bytes(data)
    print(f"Prepared {len(SAMPLES)} images x {len(VARIANTS)} conditions = {len(SAMPLES)*len(VARIANTS)} tasks.")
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
