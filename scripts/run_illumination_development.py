"""26-query four-condition development expansion: 90 reused, 14 new tasks.

Keeps the four reference images, prompt, model and processing fixed. Prior
outputs are preserved; reference images are never evaluated as queries.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

import run_illumination_check as pilot
import run_fewshot_development as expanded
import run_fewshot_check as few
import run_development as engine
import run_gemini_pilot as api

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = pilot.VARIANTS
ADDITIONAL = tuple(s for s in expanded.QUERIES if s not in pilot.SAMPLES)


def plan(args):
    pilot_tasks, expected, _, _, references = pilot.plan(args, check_output=False)
    pilot_bytes = (args.illumination_pilot / 'run_config.json').read_bytes()
    config = json.loads(pilot_bytes)
    for field in ('purpose', 'phase', 'model_requested', 'prompt', 'prompt_sha256',
                  'generation_config', 'reference_images', 'context_sha256',
                  'ground_truth_supplied', 'ground_truth_scope', 'query_labels_supplied',
                  'references_native_original_in_both_conditions', 'private_manifest_sha256',
                  'query_ids', 'processing_settings', 'candidate_recipe', 'conditions', 'images'):
        if config.get(field) != expected[field]:
            raise ValueError(f'Illumination pilot differs: {field}')
    pilot_records = engine.load_records(args.illumination_pilot, pilot_tasks, expected['model_requested'])
    if len(pilot_records) != 48 or any(r['status'] != 'ok' for _, r in pilot_records.values()):
        raise ValueError('The twelve-query illumination pilot must have all 48 successes')
    old_root = ROOT / 'outputs/classical-v2'
    settings = pilot.preparation.load_config(ROOT / 'configs/classical_v2.json')
    manifest = json.loads((old_root / 'preparation_manifest.json').read_bytes())
    index = {(r['sample_id'], r['variant']): r for r in manifest['images'] if r['role'] == 'variants'}
    chain_manifest = json.loads((args.prepared / 'preparation_manifest.json').read_bytes())
    chain_index = {(r['sample_id'], r['variant']): r for r in chain_manifest['images']}
    tasks = []
    for sample in expanded.QUERIES:
        original = pilot.preparation.load_image(old_root / f'variants/original/{sample}.png')
        candidates, _, _ = pilot.preparation.transform(original, settings)
        row = index[(sample, 'illumination_clahe')]
        path = old_root / row['relative_path']
        if not np.array_equal(pilot.preparation.load_image(path), candidates['illumination_clahe']):
            raise ValueError('Prepared background pixels differ from the fixed recipe')
        for variant in VARIANTS:
            if variant == 'illumination_clahe':
                selected, input_path = row, path
            else:
                selected = chain_index[(sample, variant)]
                input_path = args.prepared / selected['relative_path']
            tasks.append({'sample_id': sample, 'variant': variant, 'sha256': selected['sha256'],
                          'context_sha256': expected['context_sha256'], 'path': input_path})
    baseline_tasks = [t for t in tasks if t['variant'] != 'illumination_clahe']
    seed = engine.load_records(args.source_run, baseline_tasks, expected['model_requested'])
    if len(seed) != 78 or any(r['status'] != 'ok' for _, r in seed.values()):
        raise ValueError('All 78 original/CLAHE/bilateral baseline answers must be successful')
    for task in tasks:
        if task['variant'] == 'illumination_clahe' and task['sample_id'] in pilot.SAMPLES:
            pair = task['sample_id'], task['variant']
            data, record = pilot_records[pair]
            api.validate_record(record, task, expected['model_requested'])
            seed[pair] = data, record
    if len(seed) != 90:
        raise ValueError('Expected ninety immutable reusable responses')
    identity = {**expected, 'purpose': '26_query_fixed_reference_illumination_development',
                'query_ids': list(expanded.QUERIES), 'pilot_query_ids': list(pilot.SAMPLES),
                'additional_query_ids': list(ADDITIONAL),
                'images': [{k: v for k, v in t.items() if k != 'path'} for t in tasks],
                'source_config_hashes': {
                    'bilateral_development_26': api.digest((args.source_run / 'run_config.json').read_bytes()),
                    'illumination_pilot_12': api.digest(pilot_bytes)},
                'seed_records': [{'sample_id': k[0], 'variant': k[1], 'record_sha256': api.digest(data)}
                                 for k, (data, _) in sorted(seed.items())]}
    if args.output.exists():
        saved = json.loads((args.output / 'run_config.json').read_bytes())
        for field, value in identity.items():
            if saved.get(field) != value:
                raise ValueError(f'Resume refused: different {field}')
    existing = engine.load_records(args.output, tasks, expected['model_requested'])
    for pair, (data, _) in seed.items():
        if pair in existing and existing[pair][0] != data:
            raise ValueError('Existing answer conflicts with an immutable source')
    cache = {**seed, **existing}
    reusable = {k for k, (_, r) in cache.items() if r['status'] == 'ok'}
    return tasks, identity, cache, reusable, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--illumination-pilot', type=Path, default=ROOT / 'outputs/gemini-3.5-illumination-check-v1')
    parser.add_argument('--source-run', type=Path, default=ROOT / 'outputs/gemini-3.5-bilateral-development-v1')
    parser.add_argument('--baseline', type=Path, default=ROOT / 'outputs/gemini-3.5-fewshot-development-v1')
    parser.add_argument('--chain-pilot', type=Path, default=ROOT / 'outputs/gemini-3.5-filter-chains-v1')
    parser.add_argument('--pilot', type=Path, default=ROOT / 'outputs/gemini-3.5-fewshot-v1')
    parser.add_argument('--zero-shot', type=Path, default=ROOT / 'outputs/gemini-3.5-classical-v2-pilot')
    parser.add_argument('--prepared', type=Path, default=ROOT / 'outputs/filter-chains-v1')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gemini-3.5-illumination-development-v1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    protected = (args.illumination_pilot, args.source_run, args.baseline, args.chain_pilot,
                 args.pilot, args.zero_shot, args.prepared, ROOT / 'outputs/classical-v2')
    if args.output.resolve() in {p.resolve() for p in protected}:
        raise ValueError('Use a separate output folder')
    tasks, identity, cache, reusable, references = plan(args)
    engine.plan = lambda _: (tasks, identity, cache, reusable)
    api.build_payload = few.payload_builder(references)
    print('26 development queries x 4 matched photograph conditions.', flush=True)
    print('Ninety saved responses reused; fourteen new background+CLAHE tasks. Fixed references and settings.', flush=True)
    sys.argv = [sys.argv[0], '--model', identity['model_requested'], '--seed-run', str(args.source_run),
                '--output', str(args.output), '--timeout', '300']
    if args.dry_run:
        sys.argv.append('--dry-run')
    result = engine.main()
    if result == 0 and not args.dry_run:
        expanded.report(args.output, variants=VARIANTS,
                        subsets=[('illumination_pilot_12', pilot.SAMPLES), ('additional_14', ADDITIONAL),
                                 ('all_26', expanded.QUERIES)])
    return result


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr); sys.exit(1)
