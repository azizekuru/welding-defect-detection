"""Paired original vs unsharp-only Gemini pilot for three development images.

Creates an isolated input tree, then reuses the existing Gemini pilot engine.
The existing run_gemini_pilot.py file is not modified.
"""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ("dev_002", "dev_014", "dev_015")
INPUT_ROOT = ROOT / "outputs" / "unsharp-pilot-input"
OUTPUT = ROOT / "outputs" / "gemini-unsharp-only-pilot-v1"

def prepare_inputs():
    sources = {
        "original": ROOT / "outputs" / "development" / "images",
        "unsharp_only": ROOT / "outputs" / "unsharp-only-v1" / "variants",
    }
    for variant, source_dir in sources.items():
        target_dir = INPUT_ROOT / variant
        target_dir.mkdir(parents=True, exist_ok=True)
        for sample in SAMPLES:
            source = source_dir / f"{sample}.png"
            target = target_dir / f"{sample}.png"
            if not source.is_file():
                raise FileNotFoundError(f"Missing input image: {source}")
            # Copy only if bytes differ; never modify source images.
            if not target.exists() or target.read_bytes() != source.read_bytes():
                shutil.copy2(source, target)

def main():
    prepare_inputs()

    # Reuse the established request, validation, key-handling and record engine.
    import run_gemini_pilot as pilot

    pilot.VARIANTS = ("original", "unsharp_only")
    dry_run = "--dry-run" in sys.argv[1:]

    sys.argv = [
        str(Path(__file__).resolve()),
        "--model", "gemini-3.1-flash-lite",
        "--samples", *SAMPLES,
        "--variants", "original", "unsharp_only",
        "--input", str(INPUT_ROOT),
        "--output", str(OUTPUT),
        "--interval", "6",
        "--timeout", "300",
    ]
    if dry_run:
        sys.argv.append("--dry-run")

    print("Experiment: original vs unsharp_only")
    print(f"Samples: {', '.join(SAMPLES)}")
    print(f"Input copies: {INPUT_ROOT}")
    print(f"Output: {OUTPUT}")
    print("Same prompt and generation configuration as the existing Gemini pilot.")
    return pilot.main()

if __name__ == "__main__":
    raise SystemExit(main())
