"""30-image development: Black-hat + linear normalization."""
import argparse, hashlib, json, sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_gemini_pilot as pilot
import run_development as engine

MODEL = "gemini-3.1-flash-lite"
SAMPLES = [f"dev_{i:03d}" for i in range(1, 31)]
PILOT_SAMPLES = ["dev_001", "dev_004", "dev_006", "dev_008"]
VARIANTS = ["original", "blackhat_only", "linear_normalization", "blackhat_linear"]
SOURCE_DIR = ROOT / "outputs/development/images"
INPUT_DIR = ROOT / "outputs/blackhat-linear-development-input"
PILOT_DIR = ROOT / "outputs/gemini-blackhat-linear-pilot-v1"
SEED_DIR = ROOT / "outputs/gemini-blackhat-linear-seed-v1"
OUTPUT_DIR = ROOT / "outputs/gemini-blackhat-linear-development-v1"
TRUTH = ROOT / "outputs/development/private_manifest.csv"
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

def sha(data):
    return hashlib.sha256(data).hexdigest()

def prepare_inputs():
    identities = {}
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
            data = enc.tobytes()
            dst = folder / f"{sample}.png"
            if dst.exists() and dst.read_bytes() != data:
                raise ValueError(f"Prepared image differs; refusing overwrite: {dst}")
            if not dst.exists():
                dst.write_bytes(data)
            identities[(sample, variant)] = {"sample_id": sample, "variant": variant, "sha256": sha(data)}
    return identities

def make_seed(ids):
    cfg_path = PILOT_DIR / "run_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Pilot must finish first: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    expected = {
        "model_requested": MODEL,
        "prompt": pilot.PROMPT,
        "prompt_sha256": pilot.digest(pilot.PROMPT.encode()),
        "generation_config": pilot.GENERATION,
        "ground_truth_supplied": False,
    }
    for k, v in expected.items():
        if cfg.get(k) != v:
            raise ValueError(f"Pilot config mismatch: {k}")
    cfg_images = {(x["sample_id"], x["variant"]): x for x in cfg.get("images", [])}
    pairs = {(s, v) for s in PILOT_SAMPLES for v in VARIANTS}
    records = {}
    for pair in pairs:
        if pair not in cfg_images or cfg_images[pair]["sha256"] != ids[pair]["sha256"]:
            raise ValueError(f"Pilot image/config mismatch: {pair}")
        rec_path = PILOT_DIR / f"{pair[0]}.{pair[1]}.json"
        if not rec_path.is_file():
            raise FileNotFoundError(rec_path)
        raw = rec_path.read_bytes()
        record = json.loads(raw)
        pilot.validate_record(record, ids[pair], MODEL)
        if record.get("status") != "ok":
            raise ValueError(f"Pilot record not successful: {rec_path}")
        records[pair] = raw
    identity = {
        "model_requested": MODEL, "purpose": "filtered_blackhat_linear_pilot_seed",
        "prompt": pilot.PROMPT, "prompt_sha256": pilot.digest(pilot.PROMPT.encode()),
        "generation_config": pilot.GENERATION, "ground_truth_supplied": False,
        "images": [ids[(s, v)] for s in PILOT_SAMPLES for v in VARIANTS],
        "source_pilot_config_sha256": sha(cfg_path.read_bytes()),
    }
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    seed_cfg = SEED_DIR / "run_config.json"
    if seed_cfg.exists():
        old = json.loads(seed_cfg.read_text(encoding="utf-8"))
        for k, v in identity.items():
            if old.get(k) != v:
                raise ValueError(f"Existing seed differs: {k}")
    else:
        seed_cfg.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    for pair, raw in records.items():
        dst = SEED_DIR / f"{pair[0]}.{pair[1]}.json"
        if dst.exists() and dst.read_bytes() != raw:
            raise ValueError(f"Conflicting seed record: {dst}")
        if not dst.exists():
            dst.write_bytes(raw)
    print(f"Filtered seed ready: {len(records)} successful pilot responses.")
    return len(records)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--interval", type=float, default=6)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--max-retries", type=int, choices=(0,1,2), default=2)
    a = ap.parse_args()
    if a.interval < 5 or a.timeout <= 0:
        raise ValueError("Interval must be >= 5 and timeout positive")
    pilot.VARIANTS = VARIANTS
    ids = prepare_inputs()
    count = make_seed(ids)
    engine.pilot.VARIANTS = VARIANTS
    sys.argv = [
        str(ROOT / "scripts/run_development.py"),
        "--model", MODEL, "--input", str(INPUT_DIR), "--seed-run", str(SEED_DIR),
        "--output", str(OUTPUT_DIR), "--truth", str(TRUTH),
        "--interval", str(a.interval), "--timeout", str(a.timeout),
        "--max-retries", str(a.max_retries),
    ]
    if a.dry_run:
        sys.argv.append("--dry-run")
    print(f"Prepared {len(SAMPLES)*len(VARIANTS)} tasks; reusable pilot responses: {count}; expected new requests: {len(SAMPLES)*len(VARIANTS)-count}.")
    return engine.main()

if __name__ == "__main__":
    raise SystemExit(main())
