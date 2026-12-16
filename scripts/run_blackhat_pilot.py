"""
Black-hat preprocessing pilot for three diagnostic development images.

Creates:
- original: unchanged grayscale image
- blackhat_only: morphological black-hat response
- blackhat_enhanced: original + weighted black-hat response

Then calls the existing Gemini pilot engine and evaluates predictions offline.
Run from repository root:
    .\.venv\Scripts\python.exe scripts\run_blackhat_pilot.py

This is a 3-image diagnostic pilot, not a final accuracy experiment.
"""
from pathlib import Path
import sys
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ("dev_002", "dev_014", "dev_015")
SOURCE = ROOT / "outputs" / "development" / "images"
INPUT_ROOT = ROOT / "outputs" / "blackhat-pilot-input"
OUTPUT = ROOT / "outputs" / "gemini-blackhat-pilot-v1"

KERNEL_SIZE = 9
ENHANCEMENT_WEIGHT = 0.75
VARIANTS = ("original", "blackhat_only", "blackhat_enhanced")


def prepare_inputs():
    import cv2
    import numpy as np

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (KERNEL_SIZE, KERNEL_SIZE)
    )

    for variant in VARIANTS:
        (INPUT_ROOT / variant).mkdir(parents=True, exist_ok=True)

    for sample in SAMPLES:
        source_path = SOURCE / f"{sample}.png"
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing development image: {source_path}")

        image = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.dtype != np.uint8:
            raise RuntimeError(f"Could not read an 8-bit grayscale image: {source_path}")

        shutil.copy2(source_path, INPUT_ROOT / "original" / f"{sample}.png")

        blackhat = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)
        enhanced = cv2.addWeighted(
            image, 1.0, blackhat, ENHANCEMENT_WEIGHT, 0
        )

        outputs = {
            "blackhat_only": blackhat,
            "blackhat_enhanced": enhanced,
        }
        for variant, result in outputs.items():
            target = INPUT_ROOT / variant / f"{sample}.png"
            if not cv2.imwrite(str(target), result):
                raise RuntimeError(f"Could not write transformed image: {target}")

    print("Preprocessing complete.")
    print(f"Samples: {', '.join(SAMPLES)}")
    print(
        f"Black-hat: elliptical kernel {KERNEL_SIZE}x{KERNEL_SIZE}; "
        f"enhancement weight={ENHANCEMENT_WEIGHT}"
    )
    print("Variants: original, blackhat_only, blackhat_enhanced")
    print(f"Pilot inputs: {INPUT_ROOT}")


def run_pilot():
    import run_gemini_pilot as pilot

    pilot.VARIANTS = VARIANTS
    sys.argv = [
        str(Path(__file__).resolve()),
        "--model", "gemini-3.1-flash-lite",
        "--samples", *SAMPLES,
        "--variants", *VARIANTS,
        "--input", str(INPUT_ROOT),
        "--output", str(OUTPUT),
        "--interval", "6",
        "--timeout", "300",
    ]
    print("\nStarting Gemini pilot. The API key will be requested securely.")
    result = pilot.main()
    if result not in (None, 0):
        raise RuntimeError(f"Gemini pilot exited with status {result}")


def evaluate():
    command = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate_pilot.py"),
        "--run", str(OUTPUT),
    ]
    print("\nRunning offline evaluation (no API calls)...")
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    prepare_inputs()
    run_pilot()
    evaluate()
    print("\nBlack-hat pilot completed.")
    print(f"Predictions and evaluation: {OUTPUT}")


if __name__ == "__main__":
    main()
