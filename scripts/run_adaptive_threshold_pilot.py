"""
Automated adaptive-threshold pilot:
1. Creates two classical OpenCV variants for three diagnostic development images.
2. Runs the existing Gemini pilot engine on original + both variants.
3. Evaluates predictions offline against the private development labels.

Run from the repository root:
    .\.venv\Scripts\python.exe scripts\run_adaptive_threshold_pilot.py

This is a 3-image diagnostic pilot, not a final accuracy experiment.
"""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ("dev_002", "dev_014", "dev_015")
SOURCE = ROOT / "outputs" / "development" / "images"
INPUT_ROOT = ROOT / "outputs" / "adaptive-threshold-pilot-input"
OUTPUT = ROOT / "outputs" / "gemini-adaptive-threshold-pilot-v1"
BLOCK_SIZE = 11
C_VALUE = 2


def prepare_inputs():
    import cv2

    for variant in ("original", "adaptive_binary", "adaptive_binary_inv"):
        (INPUT_ROOT / variant).mkdir(parents=True, exist_ok=True)

    for sample in SAMPLES:
        source_path = SOURCE / f"{sample}.png"
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing development image: {source_path}")

        image = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.dtype != "uint8":
            raise RuntimeError(f"Could not read an 8-bit grayscale image: {source_path}")

        shutil.copy2(source_path, INPUT_ROOT / "original" / f"{sample}.png")

        for variant, threshold_type in (
            ("adaptive_binary", cv2.THRESH_BINARY),
            ("adaptive_binary_inv", cv2.THRESH_BINARY_INV),
        ):
            transformed = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                threshold_type, BLOCK_SIZE, C_VALUE
            )
            target = INPUT_ROOT / variant / f"{sample}.png"
            if not cv2.imwrite(str(target), transformed):
                raise RuntimeError(f"Could not write image: {target}")

    print("Preprocessing complete.")
    print(f"Samples: {', '.join(SAMPLES)}")
    print(f"Method: Adaptive Gaussian Threshold; blockSize={BLOCK_SIZE}, C={C_VALUE}")
    print("Variants: original, adaptive_binary, adaptive_binary_inv")
    print(f"Pilot inputs: {INPUT_ROOT}")


def run_pilot():
    import run_gemini_pilot as pilot

    pilot.VARIANTS = ("original", "adaptive_binary", "adaptive_binary_inv")
    sys.argv = [
        str(Path(__file__).resolve()),
        "--model", "gemini-3.1-flash-lite",
        "--samples", *SAMPLES,
        "--variants", "original", "adaptive_binary", "adaptive_binary_inv",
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
    print("\nExperiment completed.")
    print(f"Predictions and evaluation: {OUTPUT}")


if __name__ == "__main__":
    main()
