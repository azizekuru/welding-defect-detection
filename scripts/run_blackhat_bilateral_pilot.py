"""Pilot: Original, Black-hat, Bilateral Filter, and Black-hat + Bilateral."""
import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_gemini_pilot as engine

MODEL = "gemini-3.1-flash-lite"
SAMPLES = ["dev_001", "dev_004", "dev_006", "dev_008"]
VARIANTS = ["original", "blackhat_only", "bilateral_filter", "blackhat_bilateral"]
SOURCE_DIR = ROOT / "outputs/development/images"
INPUT_DIR = ROOT / "outputs/blackhat-bilateral-pilot-input"
OUTPUT_DIR = ROOT / "outputs/gemini-blackhat-bilateral-pilot-v1"

BLACKHAT_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 35
BILATERAL_SIGMA_SPACE = 35

def blackhat(img):
    return cv2.morphologyEx(
        img, cv2.MORPH_BLACKHAT, BLACKHAT_KERNEL, iterations=1
    )

def bilateral(img):
    return cv2.bilateralFilter(
        img, d=BILATERAL_D,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE
    )

def transform(img, variant):
    if variant == "original":
        return img.copy()
    if variant == "blackhat_only":
        return blackhat(img)
    if variant == "bilateral_filter":
        return bilateral(img)
    if variant == "blackhat_bilateral":
        return bilateral(blackhat(img))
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
