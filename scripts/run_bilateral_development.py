"""26-query original/CLAHE/bilateral+CLAHE comparison, 60 cached + 18 new.

Preserves the fixed four-reference context, all previous runs and exact filter
settings. Reports the eight-query pilot, remaining eighteen and all twenty-six.
"""
import argparse
import json
from pathlib import Path
import sys

import run_filter_chains as pilot
import run_fewshot_development as expanded
import run_fewshot_check as few
import run_development as engine
import run_gemini_pilot as api

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('original', 'clahe', 'bilateral_clahe')
ADDITIONAL = tuple(s for s in expanded.QUERIES if s not in pilot.SAMPLES)


def plan(args, check_output=True):
    pilot_tasks, pilot_identity, _, _, references = pilot.plan(args, check_output=False)
    seed_bytes = (args.chain_pilot / 'run_config.json').read_bytes()
    seed_config = json.loads(seed_bytes)
    for field in ('purpose', 'phase', 'model_requested', 'prompt', 'prompt_sha256',
                  'generation_config', 'reference_images', 'context_sha256',
                  'ground_truth_supplied', 'ground_truth_scope', 'query_labels_supplied',
                  'references_native_original_in_both_conditions', 'private_manifest_sha256',
                  'query_ids', 'processing_settings', 'chain_manifest_sha256', 'images'):
        if seed_config.get(field) != pilot_identity[field]:
            raise ValueError(f'Chain pilot cannot be reused: different {field}')
    pilot_records = engine.load_records(args.chain_pilot, pilot_tasks, pilot_identity['model_requested'])
    if len(pilot_records) != 32 or any(r['status'] != 'ok' for _, r in pilot_records.values()):
        raise ValueError('The eight-query chain pilot must be complete and successful')
    manifest = json.loads((args.prepared / 'preparation_manifest.json').read_bytes())
    index = {(r['sample_id'], r['variant']): r for r in manifest['images']}
    tasks = []
    for sample in expanded.QUERIES:
        for variant in VARIANTS:
            r = index[(sample, variant)]
            tasks.append({'sample_id': sample, 'variant': variant, 'sha256': r['sha256'],
                          'context_sha256': pilot_identity['context_sha256'],
                          'path': args.prepared / r['relative_path']})
    baseline_tasks = [t for t in tasks if t['variant'] in few.VARIANTS]
    seed = engine.load_records(args.baseline, baseline_tasks, pilot_identity['model_requested'])
    if len(seed) != 52 or any(r['status'] != 'ok' for _, r in seed.values()):
        raise ValueError('The original/CLAHE baseline must have 52 successful matched responses')
    for task in tasks:
        pair = task['sample_id'], task['variant']
        if task['variant'] == 'bilateral_clahe' and task['sample_id'] in pilot.SAMPLES:
            data, record = pilot_records[pair]
            api.validate_record(record, task, pilot_identity['model_requested'])
            seed[pair] = data, record
    if len(seed) != 60:
        raise ValueError('Expected exactly sixty reusable source records')
    identity = {**pilot_identity,
                'purpose': '26_query_fixed_reference_bilateral_development_comparison',
                'images': [{k: v for k, v in t.items() if k != 'path'} for t in tasks],
                'query_ids': list(expanded.QUERIES), 'conditions': list(VARIANTS),
                'pilot_query_ids': list(pilot.SAMPLES), 'additional_query_ids': list(ADDITIONAL),
                'source_config_hashes': {
                    'original_clahe_26': api.digest((args.baseline / 'run_config.json').read_bytes()),
                    'chain_pilot_8': api.digest(seed_bytes)},
                'seed_records': [{'sample_id': k[0], 'variant': k[1], 'record_sha256': api.digest(data)}
                                 for k, (data, _) in sorted(seed.items())]}
    if check_output and args.output.exists():
        saved = json.loads((args.output / 'run_config.json').read_bytes())
        for field, value in identity.items():
            if saved.get(field) != value:
                raise ValueError(f'Resume refused: different {field}')
    existing = engine.load_records(args.output, tasks, pilot_identity['model_requested']) if check_output else {}
    for pair, (data, _) in seed.items():
        if pair in existing and existing[pair][0] != data:
            raise ValueError('Existing output conflicts with an immutable source answer')
    cache = {**seed, **existing}
    reusable = {pair for pair, (_, r) in cache.items() if r['status'] == 'ok'}
    return tasks, identity, cache, reusable, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'outputs/gemini-3.5-fewshot-development-v1')
    parser.add_argument('--chain-pilot', type=Path, default=ROOT / 'outputs/gemini-3.5-filter-chains-v1')
    parser.add_argument('--pilot', type=Path, default=ROOT / 'outputs/gemini-3.5-fewshot-v1')
    parser.add_argument('--zero-shot', type=Path, default=ROOT / 'outputs/gemini-3.5-classical-v2-pilot')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--prepared', type=Path, default=ROOT / 'outputs/filter-chains-v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gemini-3.5-bilateral-development-v1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.output.resolve() in {p.resolve() for p in (args.baseline, args.chain_pilot, args.pilot, args.zero_shot, args.prepared)}:
        raise ValueError('Use a separate output folder for the expanded comparison')
    tasks, identity, cache, reusable, references = plan(args)
    engine.plan = lambda _: (tasks, identity, cache, reusable)
    api.build_payload = few.payload_builder(references)
    print('26 development queries x 3 conditions: original, CLAHE, bilateral -> CLAHE.', flush=True)
    print('Same four references and processing. Sixty saved answers reused; eighteen new tasks.', flush=True)
    sys.argv = [sys.argv[0], '--model', identity['model_requested'], '--seed-run', str(args.baseline),
                '--output', str(args.output), '--timeout', '300']
    if args.dry_run:
        sys.argv.append('--dry-run')
    result = engine.main()
    if result == 0 and not args.dry_run:
        expanded.report(args.output, variants=VARIANTS,
                        subsets=[('chain_pilot_8', pilot.SAMPLES), ('additional_18', ADDITIONAL),
                                 ('all_26', expanded.QUERIES)])
    return result


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
