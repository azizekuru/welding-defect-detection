"""
30-image Adaptive Gaussian Threshold development experiment.

Creates original, adaptive_binary and adaptive_binary_inv variants for dev_001..dev_030,
then runs the existing development pipeline and offline evaluator.

Run from repository root:
    .\.venv\Scripts\python.exe scripts\run_adaptive_threshold_development.py --dry-run
    .\.venv\Scripts\python.exe scripts\run_adaptive_threshold_development.py

The existing 3-image adaptive pilot is used as a seed, so its 9 successful
(image, variant) responses are reused if their hashes/settings match.
"""
from pathlib import Path
import sys
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "development" / "images"
INPUT_ROOT = ROOT / "outputs" / "adaptive-threshold-development-input"
SEED_RUN = ROOT / "outputs" / "gemini-adaptive-threshold-pilot-v1"
OUTPUT = ROOT / "outputs" / "gemini-adaptive-threshold-development-v1"
MODEL = "gemini-3.1-flash-lite"
BLOCK_SIZE = 11
C_VALUE = 2
VARIANTS = ("original", "adaptive_binary", "adaptive_binary_inv")


def prepare_all_30():
    import cv2

    for variant in VARIANTS:
        (INPUT_ROOT / variant).mkdir(parents=True, exist_ok=True)

    for i in range(1, 31):
        sample = f"dev_{i:03d}"
        source_path = SOURCE / f"{sample}.png"
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing development image: {source_path}")

        image = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.dtype != "uint8":
            raise RuntimeError(f"Could not read an 8-bit grayscale image: {source_path}")

        original_target = INPUT_ROOT / "original" / f"{sample}.png"
        if not original_target.exists() or original_target.read_bytes() != source_path.read_bytes():
            shutil.copy2(source_path, original_target)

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

    print("Prepared 30 images x 3 variants = 90 tasks.")
    print(f"Input folder: {INPUT_ROOT}")
    print(f"Seed pilot: {SEED_RUN}")
    print(f"Development output: {OUTPUT}")


def run_development(dry_run):
    import run_development as development

    development.pilot.VARIANTS = VARIANTS
    sys.argv = [
        str(Path(__file__).resolve()),
        "--model", MODEL,
        "--input", str(INPUT_ROOT),
        "--seed-run", str(SEED_RUN),
        "--output", str(OUTPUT),
        "--interval", "6",
        "--timeout", "300",
    ]
    if dry_run:
        sys.argv.append("--dry-run")
    return development.main()


def main():
    dry_run = "--dry-run" in sys.argv[1:]
    prepare_all_30()
    return run_development(dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
