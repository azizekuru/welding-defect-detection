"""Thirty-image development comparison for sharpening methods."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_gemini_pilot as pilot
import run_development as engine

MODEL = "gemini-3.1-flash-lite"
SAMPLES = [f"dev_{i:03d}" for i in range(1, 31)]
PILOT_SAMPLES = ["dev_001", "dev_004", "dev_006", "dev_008"]
VARIANTS = ["original", "unsharp_mask", "high_boost", "laplacian_sharpen"]
SOURCE_DIR = ROOT / "outputs/development/images"
INPUT_DIR = ROOT / "outputs/sharpening-development-input"
PILOT_DIR = ROOT / "outputs/gemini-sharpening-pilot-v1"
SEED_DIR = ROOT / "outputs/gemini-sharpening-seed-v1"
OUTPUT_DIR = ROOT / "outputs/gemini-sharpening-development-v1"
TRUTH = ROOT / "outputs/development/private_manifest.csv"

def digest(data):
    return hashlib.sha256(data).hexdigest()

def apply_sharpening(gray, variant):
    image = gray.astype(np.float32)
    if variant == "original":
        return gray.copy()
    if variant in ("unsharp_mask", "high_boost"):
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0, sigmaY=1.0)
        amount = 0.8 if variant == "unsharp_mask" else 1.5
        return np.clip(image + amount * (image - blurred), 0, 255).astype(np.uint8)
    if variant == "laplacian_sharpen":
        lap = cv2.Laplacian(image, cv2.CV_32F, ksize=3, borderType=cv2.BORDER_REFLECT)
        return np.clip(image - 0.3 * lap, 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown variant: {variant}")

def prepare_inputs():
    identities = {}
    for variant in VARIANTS:
        folder = INPUT_DIR / variant
        folder.mkdir(parents=True, exist_ok=True)
        for sample in SAMPLES:
            source = SOURCE_DIR / f"{sample}.png"
            if not source.is_file():
                raise FileNotFoundError(source)
            gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"Cannot read {source}")
            ok, encoded = cv2.imencode(".png", apply_sharpening(gray, variant))
            if not ok:
                raise RuntimeError(f"Could not encode {sample}/{variant}")
            data = encoded.tobytes()
            destination = folder / f"{sample}.png"
            if destination.exists() and destination.read_bytes() != data:
                raise ValueError(f"Prepared image differs; refusing overwrite: {destination}")
            if not destination.exists():
                destination.write_bytes(data)
            identities[(sample, variant)] = {
                "sample_id": sample, "variant": variant, "sha256": digest(data)
            }
    return identities

def make_filtered_seed(identities):
    config_path = PILOT_DIR / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Run the sharpening pilot first: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    required = {
        "model_requested": MODEL,
        "prompt": pilot.PROMPT,
        "prompt_sha256": pilot.digest(pilot.PROMPT.encode()),
        "generation_config": pilot.GENERATION,
        "ground_truth_supplied": False,
    }
    for field, value in required.items():
        if config.get(field) != value:
            raise ValueError(f"Pilot is incompatible: {field} differs")

    config_tasks = {(x["sample_id"], x["variant"]): x for x in config.get("images", [])}
    pairs = {(s, v) for s in PILOT_SAMPLES for v in VARIANTS}
    for pair in pairs:
        if pair not in config_tasks:
            raise ValueError(f"Pilot config missing task: {pair}")
        if config_tasks[pair]["sha256"] != identities[pair]["sha256"]:
            raise ValueError(f"Pilot image hash mismatch: {pair}")

    records = {}
    for sample, variant in sorted(pairs):
        path = PILOT_DIR / f"{sample}.{variant}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        data = path.read_bytes()
        record = json.loads(data)
        pilot.validate_record(record, identities[(sample, variant)], MODEL)
        if record.get("status") != "ok":
            raise ValueError(f"Unsuccessful pilot response: {path}")
        records[(sample, variant)] = data

    identity = {
        "model_requested": MODEL,
        "purpose": "filtered_sharpening_pilot_seed",
        "prompt": pilot.PROMPT,
        "prompt_sha256": pilot.digest(pilot.PROMPT.encode()),
        "generation_config": pilot.GENERATION,
        "ground_truth_supplied": False,
        "images": [identities[(s, v)] for s in PILOT_SAMPLES for v in VARIANTS],
        "source_pilot_config_sha256": digest(config_path.read_bytes()),
    }
    seed_config = SEED_DIR / "run_config.json"
    if SEED_DIR.exists():
        if not seed_config.is_file():
            raise ValueError(f"Seed directory exists without run_config: {SEED_DIR}")
        saved = json.loads(seed_config.read_text(encoding="utf-8"))
        for key, value in identity.items():
            if saved.get(key) != value:
                raise ValueError(f"Existing seed differs ({key}); refusing overwrite")
    else:
        SEED_DIR.mkdir(parents=True)
        seed_config.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    for pair, data in records.items():
        dest = SEED_DIR / f"{pair[0]}.{pair[1]}.json"
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError(f"Conflicting seed record: {dest}")
        if not dest.exists():
            dest.write_bytes(data)
    print(f"Filtered seed ready: {len(records)} successful pilot responses.")
    return len(records)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--interval", type=float, default=6.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, choices=(0, 1, 2), default=2)
    args = parser.parse_args()
    if args.interval < 5 or args.timeout <= 0:
        raise ValueError("Interval must be >= 5 seconds and timeout positive")

    pilot.VARIANTS = VARIANTS
    identities = prepare_inputs()
    seed_count = make_filtered_seed(identities)
    engine.pilot.VARIANTS = VARIANTS
    sys.argv = [
        str(ROOT / "scripts/run_development.py"),
        "--model", MODEL, "--input", str(INPUT_DIR),
        "--seed-run", str(SEED_DIR), "--output", str(OUTPUT_DIR),
        "--truth", str(TRUTH), "--interval", str(args.interval),
        "--timeout", str(args.timeout), "--max-retries", str(args.max_retries),
    ]
    if args.dry_run:
        sys.argv.append("--dry-run")
    total = len(SAMPLES) * len(VARIANTS)
    print(f"Prepared {total} tasks. Pilot responses reusable: {seed_count}; new requests expected: {total-seed_count}.")
    return engine.main()

if __name__ == "__main__":
    raise SystemExit(main())
