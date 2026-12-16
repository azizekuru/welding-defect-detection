"""Pilot: compare original, global, Otsu and adaptive thresholding together."""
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
VARIANTS = [
    "original",
    "global_threshold_127",
    "otsu_threshold",
    "adaptive_gaussian_threshold",
]
SOURCE_DIR = ROOT / "outputs/development/images"
INPUT_DIR = ROOT / "outputs/thresholding-pilot-input"
OUTPUT_DIR = ROOT / "outputs/gemini-thresholding-pilot-v1"


def apply_threshold(gray: np.ndarray, variant: str) -> np.ndarray:
    if variant == "original":
        return gray.copy()
    if variant == "global_threshold_127":
        _, out = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        return out
    if variant == "otsu_threshold":
        _, out = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return out
    if variant == "adaptive_gaussian_threshold":
        # 11x11 neighborhood is suitable for these short weld-bead crops.
        # C=2 is a deliberately mild local threshold offset.
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
    raise ValueError(f"Unknown threshold variant: {variant}")


def prepare() -> None:
    for variant in VARIANTS:
        folder = INPUT_DIR / variant
        folder.mkdir(parents=True, exist_ok=True)
        for sample in SAMPLES:
            source = SOURCE_DIR / f"{sample}.png"
            if not source.is_file():
                raise FileNotFoundError(f"Missing pilot image: {source}")
            gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"Cannot read image: {source}")
            result = apply_threshold(gray, variant)
            ok, encoded = cv2.imencode(".png", result)
            if not ok:
                raise RuntimeError(f"Could not encode {sample}/{variant}")
            data = encoded.tobytes()
            dest = folder / f"{sample}.png"
            if dest.exists() and dest.read_bytes() != data:
                raise ValueError(
                    f"Existing prepared image differs; refusing overwrite: {dest}"
                )
            if not dest.exists():
                dest.write_bytes(data)
    print(
        f"Prepared {len(SAMPLES)} images x {len(VARIANTS)} conditions "
        f"({len(SAMPLES) * len(VARIANTS)} tasks).",
        flush=True,
    )


def run() -> None:
    engine.VARIANTS = VARIANTS
    args = [
        str(ROOT / "scripts/run_gemini_pilot.py"),
        "--model", MODEL,
        "--input", str(INPUT_DIR),
        "--output", str(OUTPUT_DIR),
        "--interval", "6",
        "--timeout", "300",
        "--resume",
    ]
    # The runner builds its argument parser after VARIANTS is overridden.
    sys.argv = args
    engine.main()


if __name__ == "__main__":
    prepare()
    run()
