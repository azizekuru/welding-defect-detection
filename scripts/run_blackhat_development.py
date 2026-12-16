"""
30-image Black-hat development comparison.

Conditions:
- original
- blackhat_only

Preprocessing is performed with OpenCV. Gemini only classifies images.
The existing 3-image pilot's matching original/blackhat_only responses are
copied into a filtered seed run and reused when hashes/settings match.

Run from repository root:
    .\.venv\Scripts\python.exe scripts\run_blackhat_development.py --dry-run
    .\.venv\Scripts\python.exe scripts\run_blackhat_development.py
"""
from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "development" / "images"
INPUT_ROOT = ROOT / "outputs" / "blackhat-development-input"
PILOT_RUN = ROOT / "outputs" / "gemini-blackhat-pilot-v1"
SEED_RUN = ROOT / "outputs" / "gemini-blackhat-development-seed-v1"
OUTPUT = ROOT / "outputs" / "gemini-blackhat-development-v1"

MODEL = "gemini-3.1-flash-lite"
KERNEL_SIZE = 9
VARIANTS = ("original", "blackhat_only")


def prepare_images():
    import cv2
    import numpy as np

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (KERNEL_SIZE, KERNEL_SIZE)
    )
    for variant in VARIANTS:
        (INPUT_ROOT / variant).mkdir(parents=True, exist_ok=True)

    for i in range(1, 31):
        sample = f"dev_{i:03d}"
        source_path = SOURCE / f"{sample}.png"
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing development image: {source_path}")

        image = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.dtype != np.uint8:
            raise RuntimeError(f"Could not read an 8-bit grayscale image: {source_path}")

        original_target = INPUT_ROOT / "original" / f"{sample}.png"
        if not original_target.exists() or original_target.read_bytes() != source_path.read_bytes():
            shutil.copy2(source_path, original_target)

        blackhat = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)
        target = INPUT_ROOT / "blackhat_only" / f"{sample}.png"
        if not cv2.imwrite(str(target), blackhat):
            raise RuntimeError(f"Could not write transformed image: {target}")

    print("Prepared 30 images x 2 conditions = 60 tasks.")
    print(f"Black-hat kernel: elliptical {KERNEL_SIZE}x{KERNEL_SIZE}")
    print(f"Input folder: {INPUT_ROOT}")


def prepare_filtered_seed():
    config_path = PILOT_RUN / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Pilot run config not found: {config_path}")

    pilot_config = json.loads(config_path.read_text(encoding="utf-8"))
    wanted = {(f"dev_{i:03d}", v) for i in (2, 14, 15) for v in VARIANTS}
    selected = []
    for item in pilot_config.get("images", []):
        pair = (item.get("sample_id"), item.get("variant"))
        if pair in wanted:
            selected.append(item)

    if {(x["sample_id"], x["variant"]) for x in selected} != wanted:
        raise ValueError(
            "Pilot must contain successful original and blackhat_only records "
            "for dev_002, dev_014 and dev_015."
        )

    SEED_RUN.mkdir(parents=True, exist_ok=True)
    filtered_config = dict(pilot_config)
    filtered_config["images"] = selected
    (SEED_RUN / "run_config.json").write_text(
        json.dumps(filtered_config, indent=2), encoding="utf-8"
    )

    for item in selected:
        sample, variant = item["sample_id"], item["variant"]
        source_record = PILOT_RUN / f"{sample}.{variant}.json"
        if not source_record.is_file():
            raise FileNotFoundError(f"Pilot response missing: {source_record}")
        record = json.loads(source_record.read_text(encoding="utf-8"))
        if record.get("status") != "ok":
            raise ValueError(f"Pilot response is not successful: {source_record}")
        shutil.copy2(source_record, SEED_RUN / source_record.name)

    print("Prepared filtered seed run: 6 successful pilot responses will be reusable.")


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
    prepare_images()
    prepare_filtered_seed()
    return run_development(dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
