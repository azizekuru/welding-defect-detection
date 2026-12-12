"""Twelve-query background-correction diagnostic: 36 cached + 12 new answers.

Compares original, CLAHE, bilateral+CLAHE and the existing background+CLAHE
candidate under the unchanged four-reference context. No query labels sent.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

import prepare_classical_v2 as preparation
import run_bilateral_development as bilateral
import run_fewshot_check as few
import run_development as engine
import run_gemini_pilot as api

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ('dev_001', 'dev_004', 'dev_006', 'dev_008', 'dev_009', 'dev_012',
           'dev_013', 'dev_020', 'dev_026', 'dev_027', 'dev_029', 'dev_030')
VARIANTS = ('original', 'clahe', 'bilateral_clahe', 'illumination_clahe')


def plan(args, check_output=True):
    source_tasks, expected, _, _, references = bilateral.plan(args, check_output=False)
    source_bytes = (args.source_run / 'run_config.json').read_bytes()
    source = json.loads(source_bytes)
    for field in ('purpose', 'phase', 'model_requested', 'prompt', 'prompt_sha256',
                  'generation_config', 'reference_images', 'context_sha256',
                  'ground_truth_supplied', 'ground_truth_scope', 'query_labels_supplied',
                  'references_native_original_in_both_conditions', 'private_manifest_sha256',
                  'query_ids', 'processing_settings', 'chain_manifest_sha256', 'conditions', 'images'):
        if source.get(field) != expected[field]:
            raise ValueError(f'Completed bilateral comparison differs: {field}')
    source_records = engine.load_records(args.source_run, source_tasks, expected['model_requested'])
    if len(source_records) != 78 or any(r['status'] != 'ok' for _, r in source_records.values()):
        raise ValueError('All 78 bilateral-development answers must be successful')
    config = preparation.load_config(ROOT / 'configs/classical_v2.json')
    old_root = ROOT / 'outputs/classical-v2'
    old = preparation.verify(ROOT / 'outputs/development/images', old_root, config)
    if old.get('annotations_used') is not False:
        raise ValueError('Expected annotation-blind preprocessing')
    old_index = {(r['sample_id'], r['variant']): r for r in old['images'] if r['role'] == 'variants'}
    source_index = {(t['sample_id'], t['variant']): t for t in source_tasks}
    tasks, seed = [], {}
    for sample in SAMPLES:
        original = preparation.load_image(old_root / f'variants/original/{sample}.png')
        candidates, _, _ = preparation.transform(original, config)
        row = old_index[(sample, 'illumination_clahe')]
        illumination = old_root / row['relative_path']
        if not np.array_equal(preparation.load_image(illumination), candidates['illumination_clahe']):
            raise ValueError('Background-correction pixels differ from the declared recipe')
        for variant in VARIANTS:
            if variant == 'illumination_clahe':
                task = {'sample_id': sample, 'variant': variant, 'sha256': row['sha256'],
                        'context_sha256': expected['context_sha256'], 'path': illumination}
            else:
                task = source_index[(sample, variant)].copy()
                data, record = source_records[(sample, variant)]
                api.validate_record(record, task, expected['model_requested'])
                seed[(sample, variant)] = data, record
            tasks.append(task)
    identity = {**expected, 'purpose': '12_query_fixed_reference_illumination_diagnostic',
                'query_ids': list(SAMPLES), 'conditions': list(VARIANTS),
                'images': [{k: v for k, v in t.items() if k != 'path'} for t in tasks],
                'candidate_recipe': {'illumination': config['illumination'], 'clahe': config['clahe'],
                                     'formula': 'clip_round(original - Gaussian(original) + 128), then CLAHE',
                                     'bilateral_in_new_candidate': False},
                'classical_preparation_sha256': api.digest((old_root / 'preparation_manifest.json').read_bytes()),
                'seed_config_sha256': api.digest(source_bytes),
                'seed_records': [{'sample_id': k[0], 'variant': k[1], 'record_sha256': api.digest(data)}
                                 for k, (data, _) in sorted(seed.items())]}
    if len(seed) != 36:
        raise ValueError('Expected thirty-six matching baseline answers')
    if check_output and args.output.exists():
        saved = json.loads((args.output / 'run_config.json').read_bytes())
        for field, value in identity.items():
            if saved.get(field) != value:
                raise ValueError(f'Resume refused: different {field}')
    existing = engine.load_records(args.output, tasks, expected['model_requested']) if check_output else {}
    for pair, (data, _) in seed.items():
        if pair in existing and existing[pair][0] != data:
            raise ValueError('Cached answer conflicts with the immutable source')
    cache = {**seed, **existing}
    reusable = {k for k, (_, r) in cache.items() if r['status'] == 'ok'}
    return tasks, identity, cache, reusable, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=ROOT / 'outputs/gemini-3.5-bilateral-development-v1')
    parser.add_argument('--baseline', type=Path, default=ROOT / 'outputs/gemini-3.5-fewshot-development-v1')
    parser.add_argument('--chain-pilot', type=Path, default=ROOT / 'outputs/gemini-3.5-filter-chains-v1')
    parser.add_argument('--pilot', type=Path, default=ROOT / 'outputs/gemini-3.5-fewshot-v1')
    parser.add_argument('--zero-shot', type=Path, default=ROOT / 'outputs/gemini-3.5-classical-v2-pilot')
    parser.add_argument('--prepared', type=Path, default=ROOT / 'outputs/filter-chains-v1')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gemini-3.5-illumination-check-v1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    protected = (args.source_run, args.baseline, args.chain_pilot, args.pilot, args.zero_shot,
                 args.prepared, ROOT / 'outputs/classical-v2')
    if args.output.resolve() in {p.resolve() for p in protected}:
        raise ValueError('Use a separate output folder')
    tasks, identity, cache, reusable, references = plan(args)
    engine.plan = lambda _: (tasks, identity, cache, reusable)
    api.build_payload = few.payload_builder(references)
    print('Twelve selected development queries: four matched photograph conditions.', flush=True)
    print('Same four original references. Thirty-six responses reused; twelve new background+CLAHE tasks.', flush=True)
    sys.argv = [sys.argv[0], '--model', identity['model_requested'], '--seed-run', str(args.source_run),
                '--output', str(args.output), '--timeout', '300']
    if args.dry_run:
        sys.argv.append('--dry-run')
    return engine.main()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
