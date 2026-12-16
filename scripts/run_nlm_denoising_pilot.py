"""Non-Local Means denoising pilot for weld-defect image classification.

Run from repository root:
    .\.venv\Scripts\python.exe scripts\run_nlm_denoising_pilot.py
"""
from pathlib import Path
import subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ("dev_001", "dev_004", "dev_006", "dev_008")
SOURCE = ROOT / "outputs/development/images"
INPUT = ROOT / "outputs/nlm-denoising-pilot-input"
OUTPUT = ROOT / "outputs/gemini-nlm-denoising-pilot-v1"
VARIANTS = ("original", "nlm_h5")
H = 5
TEMPLATE_WINDOW = 7
SEARCH_WINDOW = 15

def prepare():
    import cv2
    for v in VARIANTS: (INPUT / v).mkdir(parents=True, exist_ok=True)
    for sample in SAMPLES:
        src = SOURCE / f"{sample}.png"
        img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if img is None: raise FileNotFoundError(src)
        filtered = cv2.fastNlMeansDenoising(img, None, H, TEMPLATE_WINDOW, SEARCH_WINDOW)
        for v, out in (("original", img), ("nlm_h5", filtered)):
            dst = INPUT / v / src.name
            if dst.exists():
                old = cv2.imread(str(dst), cv2.IMREAD_GRAYSCALE)
                if old is None or not (old == out).all(): raise RuntimeError(f"Prepared image mismatch: {dst}")
            elif not cv2.imwrite(str(dst), out): raise RuntimeError(f"Cannot write {dst}")
    print(f"Prepared {len(SAMPLES)} images x {len(VARIANTS)} variants; h={H}, template={TEMPLATE_WINDOW}, search={SEARCH_WINDOW}.")

def run():
    import run_gemini_pilot as engine
    engine.VARIANTS = VARIANTS
    sys.argv = ["run_gemini_pilot.py", "--model", "gemini-3.1-flash-lite",
        "--samples", *SAMPLES, "--variants", *VARIANTS, "--input", str(INPUT),
        "--output", str(OUTPUT), "--interval", "6", "--timeout", "300"]
    if (OUTPUT / "run_config.json").is_file(): sys.argv.append("--resume")
    engine.main()
    subprocess.run([sys.executable, str(ROOT/"scripts/evaluate_pilot.py"), "--run", str(OUTPUT)], cwd=ROOT, check=True)

if __name__ == "__main__": prepare(); run()
