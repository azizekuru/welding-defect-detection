"""Pilot: Original, Black-hat, linear normalization, and Black-hat + linear normalization."""
import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_gemini_pilot as engine

MODEL = "gemini-3.1-flash-lite"
SAMPLES = ["dev_001", "dev_004", "dev_006", "dev_008"]
VARIANTS = ["original", "blackhat_only", "linear_normalization", "blackhat_linear"]
SOURCE_DIR = ROOT / "outputs/development/images"
INPUT_DIR = ROOT / "outputs/blackhat-linear-pilot-input"
OUTPUT_DIR = ROOT / "outputs/gemini-blackhat-linear-pilot-v1"
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

def transform(img, variant):
    if variant == "original":
        return img.copy()
    if variant == "blackhat_only":
        return cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, KERNEL, iterations=1)
    if variant == "linear_normalization":
        return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    if variant == "blackhat_linear":
        bh = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, KERNEL, iterations=1)
        return cv2.normalize(bh, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    raise ValueError(variant)

def prepare():
    for variant in VARIANTS:
        folder = INPUT_DIR / variant
        folder.mkdir(parents=True, exist_ok=True)
        for sample in SAMPLES:
            src = SOURCE_DIR / f"{sample}.png"
            if not src.is_file():
                raise FileNotFoundError(src)
            img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Cannot read {src}")
            ok, enc = cv2.imencode(".png", transform(img, variant))
            if not ok:
                raise RuntimeError(f"Encoding failed: {sample}/{variant}")
            dst = folder / f"{sample}.png"
            data = enc.tobytes()
            if dst.exists() and dst.read_bytes() != data:
                raise RuntimeError(f"Refusing to overwrite changed image: {dst}")
            if not dst.exists():
                dst.write_bytes(data)
    print(f"Prepared {len(SAMPLES)} images x {len(VARIANTS)} conditions = {len(SAMPLES)*len(VARIANTS)} tasks.")
    print(f"Input: {INPUT_DIR}")
    print(f"Pilot output: {OUTPUT_DIR}")

def run():
    engine.VARIANTS = VARIANTS
    sys.argv = [
        str(ROOT / "scripts/run_gemini_pilot.py"),
        "--model", MODEL, "--samples", *SAMPLES, "--variants", *VARIANTS,
        "--input", str(INPUT_DIR), "--output", str(OUTPUT_DIR),
        "--interval", "6", "--timeout", "300",
    ]
    if (OUTPUT_DIR / "run_config.json").is_file():
        sys.argv.append("--resume")
    engine.main()

if __name__ == "__main__":
    prepare()
    run()
