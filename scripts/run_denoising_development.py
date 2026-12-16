"""Run a matched 30-image denoising development comparison."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import cv2
import run_gemini_pilot as pilot
import run_development as engine

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gemini-3.1-flash-lite"
SAMPLES = [f"dev_{i:03d}" for i in range(1, 31)]
PILOT_SAMPLES = ["dev_001", "dev_004", "dev_006", "dev_008"]
VARIANTS = ["original", "gaussian_blur_3x3", "median_blur_3x3", "bilateral_filter", "nlm_h5"]
PILOT_DIRS = {
    "gaussian_blur_3x3": ROOT / "outputs/gemini-gaussian-blur-pilot-v1",
    "median_blur_3x3": ROOT / "outputs/gemini-median-blur-pilot-v1",
    "bilateral_filter": ROOT / "outputs/gemini-bilateral-filter-pilot-v1",
    "nlm_h5": ROOT / "outputs/gemini-nlm-denoising-pilot-v1",
}
SOURCE_DIR = ROOT / "outputs/development/images"
INPUT_DIR = ROOT / "outputs/denoising-development-input"
SEED_DIR = ROOT / "outputs/gemini-denoising-seed-v1"
OUTPUT_DIR = ROOT / "outputs/gemini-denoising-development-v1"

def digest(data):
    return hashlib.sha256(data).hexdigest()

def transform(gray, variant):
    if variant == "original":
        return gray.copy()
    if variant == "gaussian_blur_3x3":
        return cv2.GaussianBlur(gray, (3, 3), sigmaX=0.5)
    if variant == "median_blur_3x3":
        return cv2.medianBlur(gray, 3)
    if variant == "bilateral_filter":
        return cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    if variant == "nlm_h5":
        return cv2.fastNlMeansDenoising(gray, None, h=5, templateWindowSize=7, searchWindowSize=15)
    raise ValueError(f"Unknown variant: {variant}")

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
                raise ValueError(f"Could not read image: {source}")
            ok, encoded = cv2.imencode(".png", transform(gray, variant))
            if not ok:
                raise RuntimeError(f"Could not encode {sample}/{variant}")
            data = encoded.tobytes()
            dest = folder / f"{sample}.png"
            if dest.exists() and dest.read_bytes() != data:
                raise ValueError(f"Prepared image differs; refusing overwrite: {dest}")
            if not dest.exists():
                dest.write_bytes(data)
            identities[(sample, variant)] = {
                "sample_id": sample, "variant": variant, "sha256": digest(data)
            }
    return identities

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def build_seed(identities):
    selected = {}
    for variant, folder in PILOT_DIRS.items():
        cfg_path = folder / "run_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing pilot config: {cfg_path}")
        cfg = read_json(cfg_path)
        expected = {
            "model_requested": MODEL,
            "prompt": pilot.PROMPT,
            "prompt_sha256": pilot.digest(pilot.PROMPT.encode()),
            "generation_config": pilot.GENERATION,
            "ground_truth_supplied": False,
        }
        for field, value in expected.items():
            if cfg.get(field) != value:
                raise ValueError(f"{folder.name}: incompatible {field}")
        listed = {(x["sample_id"], x["variant"]): x for x in cfg.get("images", [])}
        for sample in PILOT_SAMPLES:
            for v in ("original", variant):
                pair = (sample, v)
                if pair not in listed or pair not in identities:
                    raise ValueError(f"{folder.name}: missing task {pair}")
                if listed[pair]["sha256"] != identities[pair]["sha256"]:
                    raise ValueError(f"{folder.name}: image hash mismatch for {pair}")
                # Use one shared original baseline, sourced from the Gaussian pilot.
                if v == "original" and variant != "gaussian_blur_3x3":
                    continue
                record_path = folder / f"{sample}.{v}.json"
                if not record_path.is_file():
                    raise FileNotFoundError(f"Missing response: {record_path}")
                data = record_path.read_bytes()
                record = json.loads(data)
                pilot.validate_record(record, identities[pair], MODEL)
                if record.get("status") != "ok":
                    raise ValueError(f"Unsuccessful pilot record: {record_path}")
                selected[pair] = data

    expected_pairs = {(s, v) for s in PILOT_SAMPLES for v in VARIANTS}
    if set(selected) != expected_pairs:
        raise ValueError(f"Combined seed incomplete: {sorted(expected_pairs - set(selected))}")

    identity = {
        "model_requested": MODEL,
        "purpose": "combined_successful_denoising_pilot_seed",
        "prompt": pilot.PROMPT,
        "prompt_sha256": pilot.digest(pilot.PROMPT.encode()),
        "generation_config": pilot.GENERATION,
        "ground_truth_supplied": False,
        "images": [identities[(s, v)] for s in PILOT_SAMPLES for v in VARIANTS],
        "original_baseline_source": "gemini-gaussian-blur-pilot-v1",
    }
    config_path = SEED_DIR / "run_config.json"
    if SEED_DIR.exists():
        if not config_path.is_file():
            raise ValueError(f"Seed directory exists without run_config: {SEED_DIR}")
        saved = read_json(config_path)
        for key, value in identity.items():
            if saved.get(key) != value:
                raise ValueError(f"Existing seed differs ({key}); refusing overwrite")
    else:
        SEED_DIR.mkdir(parents=True)
        config_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    for pair, data in selected.items():
        dest = SEED_DIR / f"{pair[0]}.{pair[1]}.json"
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError(f"Conflicting seed record: {dest}")
        if not dest.exists():
            dest.write_bytes(data)
    print(f"Combined seed ready: {len(selected)} successful responses.", flush=True)
    return len(selected)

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
    seed_count = build_seed(identities)
    engine.pilot.VARIANTS = VARIANTS
    sys.argv = [
        str(ROOT / "scripts/run_development.py"),
        "--model", MODEL, "--input", str(INPUT_DIR),
        "--seed-run", str(SEED_DIR), "--output", str(OUTPUT_DIR),
        "--truth", str(ROOT / "outputs/development/private_manifest.csv"),
        "--interval", str(args.interval), "--timeout", str(args.timeout),
        "--max-retries", str(args.max_retries),
    ]
    if args.dry_run:
        sys.argv.append("--dry-run")
    print(f"Prepared 30 images x 5 conditions. Reusable pilot responses: {seed_count}. "
          f"Expected new requests: {150 - seed_count}.", flush=True)
    return engine.main()

if __name__ == "__main__":
    raise SystemExit(main())
