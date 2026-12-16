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
VARIANTS = ["original", "blackhat_only", "clahe", "blackhat_clahe"]
SOURCE_DIR = ROOT / "outputs/development/images"
INPUT_DIR = ROOT / "outputs/blackhat-clahe-development-input"
PILOT_DIR = ROOT / "outputs/gemini-blackhat-clahe-pilot-v1"
SEED_DIR = ROOT / "outputs/gemini-blackhat-clahe-seed-v1"
OUTPUT_DIR = ROOT / "outputs/gemini-blackhat-clahe-development-v1"
TRUTH = ROOT / "outputs/development/private_manifest.csv"
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

def transform(img, variant):
    if variant == "original": return img.copy()
    if variant == "blackhat_only":
        return cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, KERNEL, iterations=1)
    if variant == "clahe":
        return cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE).apply(img)
    if variant == "blackhat_clahe":
        bh = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, KERNEL, iterations=1)
        return cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE).apply(bh)
    raise ValueError(variant)

def sha(data): return hashlib.sha256(data).hexdigest()

def prepare_inputs():
    ids = {}
    for variant in VARIANTS:
        folder = INPUT_DIR / variant
        folder.mkdir(parents=True, exist_ok=True)
        for sample in SAMPLES:
            src = SOURCE_DIR / f"{sample}.png"
            if not src.is_file(): raise FileNotFoundError(src)
            img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if img is None: raise ValueError(f"Cannot read {src}")
            ok, enc = cv2.imencode(".png", transform(img, variant))
            if not ok: raise RuntimeError(f"Encoding failed: {sample}/{variant}")
            data = enc.tobytes()
            dst = folder / f"{sample}.png"
            if dst.exists() and dst.read_bytes() != data:
                raise ValueError(f"Prepared image differs; refusing overwrite: {dst}")
            if not dst.exists(): dst.write_bytes(data)
            ids[(sample, variant)] = {"sample_id": sample, "variant": variant, "sha256": sha(data)}
    return ids

def make_seed(ids):
    cp = PILOT_DIR / "run_config.json"
    if not cp.is_file(): raise FileNotFoundError(f"Pilot must finish first: {cp}")
    cfg = json.loads(cp.read_text(encoding="utf-8"))
    expected = {"model_requested": MODEL, "prompt": pilot.PROMPT,
        "prompt_sha256": pilot.digest(pilot.PROMPT.encode()),
        "generation_config": pilot.GENERATION, "ground_truth_supplied": False}
    for k, v in expected.items():
        if cfg.get(k) != v: raise ValueError(f"Pilot config mismatch: {k}")
    cfgimgs = {(x["sample_id"], x["variant"]): x for x in cfg.get("images", [])}
    pairs = {(s, v) for s in PILOT_SAMPLES for v in VARIANTS}
    records = {}
    for pair in pairs:
        if pair not in cfgimgs or cfgimgs[pair]["sha256"] != ids[pair]["sha256"]:
            raise ValueError(f"Pilot image/config mismatch: {pair}")
        rp = PILOT_DIR / f"{pair[0]}.{pair[1]}.json"
        if not rp.is_file(): raise FileNotFoundError(rp)
        raw = rp.read_bytes()
        rec = json.loads(raw)
        pilot.validate_record(rec, ids[pair], MODEL)
        if rec.get("status") != "ok": raise ValueError(f"Unsuccessful pilot record: {rp}")
        records[pair] = raw
    identity = {"model_requested": MODEL, "purpose": "filtered_blackhat_clahe_pilot_seed",
        "prompt": pilot.PROMPT, "prompt_sha256": pilot.digest(pilot.PROMPT.encode()),
        "generation_config": pilot.GENERATION, "ground_truth_supplied": False,
        "images": [ids[(s, v)] for s in PILOT_SAMPLES for v in VARIANTS],
        "source_pilot_config_sha256": sha(cp.read_bytes())}
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    sp = SEED_DIR / "run_config.json"
    if sp.exists():
        old = json.loads(sp.read_text(encoding="utf-8"))
        for k, v in identity.items():
            if old.get(k) != v: raise ValueError(f"Existing seed differs: {k}")
    else: sp.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    for pair, raw in records.items():
        dst = SEED_DIR / f"{pair[0]}.{pair[1]}.json"
        if dst.exists() and dst.read_bytes() != raw: raise ValueError(f"Conflicting seed: {dst}")
        if not dst.exists(): dst.write_bytes(raw)
    print(f"Filtered seed ready: {len(records)} successful pilot responses.")
    return len(records)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--interval", type=float, default=6)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--max-retries", type=int, choices=(0,1,2), default=2)
    a = ap.parse_args()
    if a.interval < 5 or a.timeout <= 0: raise ValueError("Invalid interval/timeout")
    pilot.VARIANTS = VARIANTS
    ids = prepare_inputs()
    count = make_seed(ids)
    engine.pilot.VARIANTS = VARIANTS
    sys.argv = [str(ROOT / "scripts/run_development.py"),
        "--model", MODEL, "--input", str(INPUT_DIR), "--seed-run", str(SEED_DIR),
        "--output", str(OUTPUT_DIR), "--truth", str(TRUTH),
        "--interval", str(a.interval), "--timeout", str(a.timeout),
        "--max-retries", str(a.max_retries)]
    if a.dry_run: sys.argv.append("--dry-run")
    print(f"Prepared 120 tasks; reusable pilot responses: {count}; expected new requests: {120-count}.")
    return engine.main()

if __name__ == "__main__":
    raise SystemExit(main())
