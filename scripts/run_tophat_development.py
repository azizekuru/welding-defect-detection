"""30-image Top-hat development comparison; matching pilot calls are reused."""
from pathlib import Path
import json, shutil, sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/development/images"
INPUT = ROOT / "outputs/tophat-development-input"
PILOT = ROOT / "outputs/gemini-tophat-pilot-v1"
SEED = ROOT / "outputs/gemini-tophat-development-seed-v1"
OUTPUT = ROOT / "outputs/gemini-tophat-development-v1"
MODEL = "gemini-3.1-flash-lite"
VARIANTS = ("original", "tophat_only")
KERNEL_SIZE = 9

def prepare_images():
    import cv2
    import numpy as np
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL_SIZE, KERNEL_SIZE))
    for v in VARIANTS:
        (INPUT / v).mkdir(parents=True, exist_ok=True)
    for i in range(1, 31):
        name = f"dev_{i:03d}.png"
        src = SOURCE / name
        if not src.is_file():
            raise FileNotFoundError(src)
        img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if img is None or img.dtype != np.uint8:
            raise RuntimeError(f"Invalid grayscale image: {src}")
        original = INPUT / "original" / name
        if not original.exists() or original.read_bytes() != src.read_bytes():
            shutil.copy2(src, original)
        th = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
        if not cv2.imwrite(str(INPUT / "tophat_only" / name), th):
            raise RuntimeError(f"Could not write {name}")
    print("Prepared 30 images x 2 conditions = 60 tasks.")
    print(f"Input: {INPUT}")

def prepare_seed():
    cfg_path = PILOT / "run_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Run pilot first: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    wanted = {(f"dev_{i:03d}", v) for i in (2, 14, 15) for v in VARIANTS}
    selected = [x for x in cfg.get("images", [])
                if (x.get("sample_id"), x.get("variant")) in wanted]
    if {(x["sample_id"], x["variant"]) for x in selected} != wanted:
        raise ValueError("Pilot run_config does not contain all six matching tasks.")
    SEED.mkdir(parents=True, exist_ok=True)
    cfg["images"] = selected
    (SEED / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for x in selected:
        name = f'{x["sample_id"]}.{x["variant"]}.json'
        src = PILOT / name
        rec = json.loads(src.read_text(encoding="utf-8"))
        if rec.get("status") != "ok":
            raise ValueError(f"Pilot record not successful: {src}")
        shutil.copy2(src, SEED / name)
    print("Prepared filtered seed: 6 successful responses reusable.")

def run_dev(dry):
    import run_development as engine
    engine.pilot.VARIANTS = VARIANTS
    sys.argv = [str(Path(__file__).resolve()), "--model", MODEL,
                "--input", str(INPUT), "--seed-run", str(SEED),
                "--output", str(OUTPUT), "--interval", "6", "--timeout", "300"]
    if dry:
        sys.argv.append("--dry-run")
    return engine.main()

if __name__ == "__main__":
    dry = "--dry-run" in sys.argv[1:]
    prepare_images()
    prepare_seed()
    raise SystemExit(run_dev(dry))
