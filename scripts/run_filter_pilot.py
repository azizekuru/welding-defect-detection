"""Small paired classical-filter diagnostic; original prompt and model retained.

Default: six development samples x original/CLAHE/CLAHE+unsharp. The six original
responses are reused from the complete development baseline; twelve new tasks
remain. No diagnostic maps or annotated review sheets are model inputs.
The existing request engine supplies strict validation, resume, recorded limited
retries and offline evaluation. No previous runner or experiment is changed.
"""
import argparse
import json
from pathlib import Path
import sys

import prepare_classical_v2 as preparation
import run_development as development
import run_gemini_pilot as pilot

ROOT = Path(__file__).resolve().parents[1]
PILOT_SAMPLES = ('dev_001', 'dev_003', 'dev_004', 'dev_006', 'dev_008', 'dev_013')
VARIANTS = ('original', 'clahe', 'clahe_unsharp')


def build_plan(args, prepared, samples):
    config = preparation.load_config(ROOT / 'configs/classical_v2.json')
    manifest = preparation.verify(ROOT / 'outputs/development/images', prepared, config)
    if manifest['phase'] != 'development' or manifest['annotations_used'] is not False:
        raise ValueError('Use the label-blind development preparation')
    task_index = {(row['sample_id'], row['variant']): row
                  for row in manifest['images'] if row['role'] == 'variants'}
    tasks = []
    for sample in samples:
        for variant in VARIANTS:
            row = task_index[(sample, variant)]
            path = args.input / variant / f'{sample}.png'
            if pilot.digest(path.read_bytes()) != row['sha256']:
                raise ValueError('Prepared photograph changed')
            tasks.append({'sample_id': sample, 'variant': variant, 'sha256': row['sha256'], 'path': path})
    seed_bytes = (args.seed_run / 'run_config.json').read_bytes()
    seed_config = json.loads(seed_bytes)
    for field, value in {'model_requested': args.model, 'prompt': pilot.PROMPT,
                         'prompt_sha256': pilot.digest(pilot.PROMPT.encode()),
                         'generation_config': pilot.GENERATION,
                         'ground_truth_supplied': False}.items():
        if seed_config.get(field) != value:
            raise ValueError(f'Original baseline cannot be reused: different {field}')
    seed_index = {}
    for row in seed_config['images']:
        pair = row['sample_id'], row['variant']
        if pair in seed_index:
            raise ValueError('Duplicate baseline task')
        seed_index[pair] = row
    seed_tasks = [task for task in tasks if task['variant'] == 'original']
    for task in seed_tasks:
        row = seed_index.get((task['sample_id'], 'original'))
        if row is None or row['sha256'] != task['sha256']:
            raise ValueError('Original bytes differ from the saved baseline; refuse silent reuse')
    seed_records = development.load_records(args.seed_run, seed_tasks, args.model)
    if len(seed_records) != len(seed_tasks) or any(record['status'] != 'ok' for _, record in seed_records.values()):
        raise ValueError('All original baseline responses must exist and be successful')
    identity = {
        'model_requested': args.model, 'purpose': 'classical_filter_development_diagnostic',
        'phase': 'development', 'prompt': pilot.PROMPT,
        'prompt_sha256': pilot.digest(pilot.PROMPT.encode()),
        'generation_config': pilot.GENERATION, 'ground_truth_supplied': False,
        'samples': list(samples), 'variants': list(VARIANTS),
        'images': [{k: v for k, v in task.items() if k != 'path'} for task in tasks],
        'preparation_manifest_sha256': pilot.digest((prepared / 'preparation_manifest.json').read_bytes()),
        'seed_config_sha256': pilot.digest(seed_bytes),
        'private_manifest_sha256': pilot.digest(args.truth.read_bytes()),
        'seed_records': [{'sample_id': pair[0], 'variant': pair[1], 'record_sha256': pilot.digest(data)}
                         for pair, (data, _) in sorted(seed_records.items())]}
    config_path = args.output / 'run_config.json'
    if args.output.exists():
        if not config_path.is_file():
            raise ValueError('Output exists without its run configuration; use a separate output folder')
        saved = json.loads(config_path.read_bytes())
        for field, value in identity.items():
            if saved.get(field) != value:
                raise ValueError(f'Resume refused: different {field}')
    existing = development.load_records(args.output, tasks, args.model)
    for pair, (data, _) in seed_records.items():
        if pair in existing and existing[pair][0] != data:
            raise ValueError('Existing original response conflicts with the immutable baseline')
    cache = {**seed_records, **existing}
    reusable = {pair for pair, (_, record) in cache.items() if record['status'] == 'ok'}
    return tasks, identity, cache, reusable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=ROOT / 'outputs/classical-v2')
    parser.add_argument('--baseline', type=Path, default=ROOT / 'outputs/gemini-3.5-development-v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gemini-3.5-classical-v2-pilot')
    parser.add_argument('--all-development', action='store_true',
                        help='Expand to all 30 development samples with a NEW output folder: 60 new tasks')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    samples = preparation.SAMPLES if args.all_development else PILOT_SAMPLES
    if args.all_development and args.output == ROOT / 'outputs/gemini-3.5-classical-v2-pilot':
        raise ValueError('Full development comparison requires an explicit, separate --output folder')
    print('Paired filter diagnostic: original vs CLAHE vs CLAHE + unsharp; prompt and requested model unchanged.', flush=True)
    print(f'{len(samples)} development images; original responses reused; no edge/mask/review images sent.', flush=True)
    # Adapter replaces only the planning function in this process. The existing
    # engine and its on-disk source, defaults and prior experiments are unchanged.
    development.plan = lambda engine_args: build_plan(engine_args, args.prepared, samples)
    sys.argv = [sys.argv[0], '--model', 'gemini-3.5-flash-lite',
                '--input', str(args.prepared / 'variants'), '--seed-run', str(args.baseline),
                '--output', str(args.output), '--timeout', '300']
    if args.dry_run:
        sys.argv.append('--dry-run')
    return development.main()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
