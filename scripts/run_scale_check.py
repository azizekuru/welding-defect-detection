"""Controlled 4x nearest-neighbour presentation check on six development images.

Only image scale changes. The model receives the original prompt and no labels.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import run_gemini_pilot as pilot

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ('dev_001', 'dev_002', 'dev_003', 'dev_006', 'dev_008', 'dev_013')
VARIANTS = ('original', 'contrast')
FACTOR = 4


def prepare(args, write=False):
    source_config_bytes = (args.baseline / 'run_config.json').read_bytes()
    config = json.loads(source_config_bytes)
    if (config['model_requested'] != 'gemini-3.5-flash-lite' or config['prompt'] != pilot.PROMPT
            or config['generation_config'] != pilot.GENERATION):
        raise ValueError('Baseline differs from the fixed model/original prompt/settings')
    tasks = {(r['sample_id'], r['variant']): r for r in config['images']}
    exports, images = [], []
    for sample in SAMPLES:
        for variant in VARIANTS:
            source = args.source_images / variant / f'{sample}.png'
            data = source.read_bytes()
            source_hash = pilot.digest(data)
            if source_hash != tasks[(sample, variant)]['sha256']:
                raise ValueError('Source image does not match baseline run')
            record = json.loads((args.baseline / f'{sample}.{variant}.json').read_bytes())
            pilot.validate_record(record, {**tasks[(sample, variant)], 'path': source}, config['model_requested'])
            if record['status'] != 'ok':
                raise ValueError('Baseline pair failed')
            native = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if native is None or native.ndim != 2 or native.dtype != np.uint8:
                raise ValueError('Expected grayscale PNG input')
            h, w = native.shape
            scaled = cv2.resize(native, (w * FACTOR, h * FACTOR), interpolation=cv2.INTER_NEAREST)
            if not np.array_equal(scaled, native.repeat(FACTOR, axis=0).repeat(FACTOR, axis=1)):
                raise ValueError('Unexpected resizing behavior')
            ok, encoded = cv2.imencode('.png', scaled)
            if not ok:
                raise OSError('PNG encoding failed')
            encoded = encoded.tobytes()
            relative = Path('variants') / variant / f'{sample}.png'
            exports.append((args.prepared / relative, encoded))
            images.append({'sample_id': sample, 'variant': variant, 'source_sha256': source_hash,
                           'scaled_sha256': pilot.digest(encoded), 'source_width': w, 'source_height': h,
                           'scaled_width': w * FACTOR, 'scaled_height': h * FACTOR,
                           'relative_path': relative.as_posix()})
    manifest = {'purpose': 'development_image_scale_diagnostic', 'scale_factor': FACTOR,
                'interpolation': 'INTER_NEAREST', 'model': config['model_requested'],
                'prompt_sha256': config['prompt_sha256'], 'generation_config': config['generation_config'],
                'source_run_config_sha256': pilot.digest(source_config_bytes),
                'opencv_version': cv2.__version__, 'images': images,
                'annotations_used': False, 'new_visual_information_created': False}
    manifest_path = args.prepared / 'scale_manifest.json'
    if args.prepared.exists():
        if not manifest_path.is_file() or json.loads(manifest_path.read_bytes()) != manifest:
            raise ValueError('Existing scale preparation differs; preserve it and use a new directory')
        for path, data in exports:
            if path.exists() and path.read_bytes() != data:
                raise ValueError('Existing scaled image differs from the declared preparation')
    if write:
        args.prepared.mkdir(parents=True, exist_ok=True)
        if not manifest_path.exists():
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        for path, data in exports:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'outputs/gemini-3.5-development-v1')
    parser.add_argument('--source-images', type=Path, default=ROOT / 'outputs/preprocessing-v1/variants')
    parser.add_argument('--prepared', type=Path, default=ROOT / 'outputs/scale4-check-inputs')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gemini-3.5-scale4-check')
    parser.add_argument('--truth', type=Path, default=ROOT / 'outputs/development/private_manifest.csv')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not all((ROOT / 'scripts' / name).is_file() for name in ('run_gemini_pilot.py', 'compare_scale_check.py')):
        raise FileNotFoundError('Scale runner dependencies are missing')
    if not args.truth.is_file():
        raise FileNotFoundError('Private manifest is missing for the offline comparison')
    if args.prepared.resolve() == args.source_images.resolve() or args.output.resolve() == args.baseline.resolve():
        raise ValueError('Keep new inputs and predictions separate from baseline files')
    manifest = prepare(args, write=not args.dry_run)
    print('Scale diagnostic: 6 images x 2 conditions; original prompt; 4x pixel replication.', flush=True)
    print('No annotations, generated details, sharpening or extra filtering are added.', flush=True)
    if args.dry_run:
        print(f'DRY RUN OK: {len(manifest["images"])} pairs validated; no files written, key read or API request.')
        return 0
    command = [sys.executable, str(ROOT / 'scripts/run_gemini_pilot.py'),
               '--model', 'gemini-3.5-flash-lite', '--samples', *SAMPLES,
               '--variants', *VARIANTS, '--input', str(args.prepared / 'variants'),
               '--output', str(args.output), '--timeout', '300']
    if args.resume:
        command.append('--resume')
    result = subprocess.run(command, check=False)
    if result.returncode:
        return result.returncode
    return subprocess.run([sys.executable, str(ROOT / 'scripts/compare_scale_check.py'),
                           '--baseline', str(args.baseline), '--revised', str(args.output),
                           '--prepared', str(args.prepared), '--source-images', str(args.source_images),
                           '--truth', str(args.truth)], check=False).returncode


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
