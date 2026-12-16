"""Thirty-image development comparison for the thresholding experiment group."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_gemini_pilot as pilot
import run_development as engine

MODEL = "gemini-3.1-flash-lite"
SAMPLES = [f"dev_{i:03d}" for i in range(1, 31)]
PILOT_SAMPLES = ["dev_001", "dev_004", "dev_006", "dev_008"]
VARIANTS = [
    "original",
    "global_threshold_127",
    "otsu_threshold",
    "adaptive_gaussian_threshold",
]
SOURCE_DIR = ROOT / "outputs/development/images"
INPUT_DIR = ROOT / "outputs/thresholding-development-input"
PILOT_DIR = ROOT / "outputs/gemini-thresholding-pilot-v1"
SEED_DIR = ROOT / "outputs/gemini-thresholding-seed-v1"
OUTPUT_DIR = ROOT / "outputs/gemini-thresholding-development-v1"
TRUTH = ROOT / "outputs/development/private_manifest.csv"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def apply_threshold(gray, variant):
    if variant == "original":
        return gray.copy()
    if variant == "global_threshold_127":
        return cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)[1]
    if variant == "otsu_threshold":
        return cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]
    if variant == "adaptive_gaussian_threshold":
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
    raise ValueError(f"Unknown threshold variant: {variant}")


def prepare_inputs():
    identities = {}
    for variant in VARIANTS:
        folder = INPUT_DIR / variant
        folder.mkdir(parents=True, exist_ok=True)
        for sample in SAMPLES:
            source = SOURCE_DIR / f"{sample}.png"
            if not source.is_file():
                raise FileNotFoundError(f"Missing development image: {source}")
            gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"Cannot read image: {source}")
            ok, encoded = cv2.imencode(
                ".png", apply_threshold(gray, variant)
            )
            if not ok:
                raise RuntimeError(f"Could not encode {sample}/{variant}")
            data = encoded.tobytes()
            dest = folder / f"{sample}.png"
            if dest.exists() and dest.read_bytes() != data:
                raise ValueError(
                    f"Prepared image differs; refusing overwrite: {dest}"
                )
            if not dest.exists():
                dest.write_bytes(data)
            identities[(sample, variant)] = {
                "sample_id": sample,
                "variant": variant,
                "sha256": digest(data),
            }
    return identities


def make_filtered_seed(identities):
    config_path = PILOT_DIR / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Pilot config not found. Run the thresholding pilot first: {config_path}"
        )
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

    config_tasks = {
        (item["sample_id"], item["variant"]): item
        for item in config.get("images", [])
    }
    selected_pairs = {
        (sample, variant) for sample in PILOT_SAMPLES for variant in VARIANTS
    }
    for pair in selected_pairs:
        if pair not in config_tasks:
            raise ValueError(f"Pilot run_config is missing task: {pair}")
        if config_tasks[pair]["sha256"] != identities[pair]["sha256"]:
            raise ValueError(f"Pilot image hash does not match development input: {pair}")

    # The pilot must be fully successful before it can seed the development run.
    selected_records = {}
    for sample, variant in sorted(selected_pairs):
        record_path = PILOT_DIR / f"{sample}.{variant}.json"
        if not record_path.is_file():
            raise FileNotFoundError(f"Missing pilot response: {record_path}")
        data = record_path.read_bytes()
        record = json.loads(data)
        pilot.validate_record(record, identities[(sample, variant)], MODEL)
        if record.get("status") != "ok":
            raise ValueError(f"Pilot task is not successful: {sample} {variant}")
        selected_records[(sample, variant)] = data

    identity = {
        "model_requested": MODEL,
        "purpose": "filtered_thresholding_pilot_seed",
        "prompt": pilot.PROMPT,
        "prompt_sha256": pilot.digest(pilot.PROMPT.encode()),
        "generation_config": pilot.GENERATION,
        "ground_truth_supplied": False,
        "images": [
            identities[(sample, variant)]
            for sample in PILOT_SAMPLES
            for variant in VARIANTS
        ],
        "source_pilot_config_sha256": digest(config_path.read_bytes()),
    }

    seed_config = SEED_DIR / "run_config.json"
    if SEED_DIR.exists():
        if not seed_config.is_file():
            raise ValueError(
                f"Seed folder exists without run_config; inspect it: {SEED_DIR}"
            )
        saved = json.loads(seed_config.read_text(encoding="utf-8"))
        for key, value in identity.items():
            if saved.get(key) != value:
                raise ValueError(f"Existing seed differs ({key}); refusing overwrite")
    else:
        SEED_DIR.mkdir(parents=True)
        seed_config.write_text(json.dumps(identity, indent=2), encoding="utf-8")

    for pair, data in selected_records.items():
        destination = SEED_DIR / f"{pair[0]}.{pair[1]}.json"
        if destination.exists() and destination.read_bytes() != data:
            raise ValueError(f"Conflicting seed record: {destination}")
        if not destination.exists():
            destination.write_bytes(data)

    print(
        f"Filtered seed ready: {len(selected_records)} successful pilot responses.",
        flush=True,
    )
    return len(selected_records)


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
        "--model", MODEL,
        "--input", str(INPUT_DIR),
        "--seed-run", str(SEED_DIR),
        "--output", str(OUTPUT_DIR),
        "--truth", str(TRUTH),
        "--interval", str(args.interval),
        "--timeout", str(args.timeout),
        "--max-retries", str(args.max_retries),
    ]
    if args.dry_run:
        sys.argv.append("--dry-run")

    print(
        f"Prepared 30 images x {len(VARIANTS)} conditions = "
        f"{30 * len(VARIANTS)} tasks. Pilot responses reusable: {seed_count}; "
        f"new requests expected: {30 * len(VARIANTS) - seed_count}.",
        flush=True,
    )
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
