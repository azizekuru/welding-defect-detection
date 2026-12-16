"""Top-hat pilot on dev_002, dev_014, dev_015. Run from repo root."""
from pathlib import Path
import shutil, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ("dev_002", "dev_014", "dev_015")
SOURCE = ROOT / "outputs/development/images"
INPUT = ROOT / "outputs/tophat-pilot-input"
OUTPUT = ROOT / "outputs/gemini-tophat-pilot-v1"
VARIANTS = ("original", "tophat_only", "tophat_enhanced")
KERNEL_SIZE = 9
WEIGHT = 0.75

def prepare():
    import cv2
    import numpy as np
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL_SIZE, KERNEL_SIZE))
    for v in VARIANTS:
        (INPUT / v).mkdir(parents=True, exist_ok=True)
    for sample in SAMPLES:
        src = SOURCE / f"{sample}.png"
        if not src.is_file():
            raise FileNotFoundError(src)
        img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if img is None or img.dtype != np.uint8:
            raise RuntimeError(f"Invalid grayscale image: {src}")
        shutil.copy2(src, INPUT / "original" / src.name)
        th = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
        enhanced = cv2.addWeighted(img, 1.0, th, WEIGHT, 0)
        for v, out in (("tophat_only", th), ("tophat_enhanced", enhanced)):
            if not cv2.imwrite(str(INPUT / v / src.name), out):
                raise RuntimeError(f"Could not write {v}/{src.name}")
    print(f"Prepared {len(SAMPLES)} images x 3 variants.")
    print(f"Kernel: elliptical {KERNEL_SIZE}x{KERNEL_SIZE}; enhancement weight={WEIGHT}")
    print(f"Input: {INPUT}")

def run():
    import run_gemini_pilot as engine
    engine.VARIANTS = VARIANTS
    sys.argv = [str(Path(__file__).resolve()), "--model", "gemini-3.1-flash-lite",
                "--samples", *SAMPLES, "--variants", *VARIANTS,
                "--input", str(INPUT), "--output", str(OUTPUT),
                "--interval", "6", "--timeout", "300",
		"--resume"]
    engine.main()
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_pilot.py"),
                    "--run", str(OUTPUT)], cwd=ROOT, check=True)

if __name__ == "__main__":
    prepare()
    run()
