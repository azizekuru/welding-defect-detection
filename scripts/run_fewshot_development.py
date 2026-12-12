"""Expand fixed four-reference classification to 26 disjoint development queries.

Reuses twelve validated few-shot answers, requests only forty new answers.
The original six, additional twenty and combined twenty-six are reported apart.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import run_fewshot_check as few
import run_development as engine
import run_gemini_pilot as api
from evaluate_pilot import counts, metrics

ROOT = Path(__file__).resolve().parents[1]
QUERIES = tuple(s for s in few.preparation.SAMPLES if s not in few.REFERENCES)
ADDITIONAL = tuple(s for s in QUERIES if s not in few.QUERIES)


def plan(args, zero_shot, data, check_output=True):
    truth_path = ROOT / 'outputs/development/private_manifest.csv'
    prepared = ROOT / 'outputs/classical-v2'
    initial_tasks, initial_identity, references = few.validate(prepared, data, truth_path, zero_shot)
    truth = few.read_truth(truth_path)
    # All 30 development groups: references, initial queries and new queries.
    groups = [truth[s]['capture_group'] for s in (*few.REFERENCES, *QUERIES)]
    if len(groups) != 30 or len(set(groups)) != 30:
        raise ValueError('Expected thirty distinct development capture groups')
    pixel_owner = {}
    for group in groups:
        sources = list(data.glob(group + '_*.jpg'))
        if not sources:
            raise FileNotFoundError(f'Missing development source group: {group}')
        for source in sources:
            im = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise ValueError('Cannot decode development crop')
            key = api.digest(str(im.shape).encode() + im.tobytes())
            if key in pixel_owner and pixel_owner[key] != group:
                raise ValueError('Decoded duplicate across development groups')
            pixel_owner[key] = group
    manifest = json.loads((prepared / 'preparation_manifest.json').read_bytes())
    index = {(r['sample_id'], r['variant']): r for r in manifest['images'] if r['role'] == 'variants'}
    tasks = []
    for sample in QUERIES:
        row = truth[sample]
        source = data / row['source_image']
        if api.digest(source.read_bytes()) != row['source_sha256']:
            raise ValueError('Development source changed')
        original = few.preparation.load_image(prepared / 'variants/original' / f'{sample}.png')
        decoded = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if not np.array_equal(original, decoded):
            raise ValueError('Development original pixels differ from source')
        for variant in few.VARIANTS:
            r = index[(sample, variant)]
            tasks.append({'sample_id': sample, 'variant': variant, 'sha256': r['sha256'],
                          'context_sha256': initial_identity['context_sha256'],
                          'path': prepared / r['relative_path']})
    seed_bytes = (args.seed_run / 'run_config.json').read_bytes()
    seed = json.loads(seed_bytes)
    for field in ('model_requested', 'prompt', 'prompt_sha256', 'generation_config',
                  'context_sha256', 'reference_images', 'ground_truth_supplied',
                  'ground_truth_scope', 'query_labels_supplied',
                  'references_native_original_in_both_conditions', 'private_manifest_sha256'):
        if seed.get(field) != initial_identity[field]:
            raise ValueError(f'Few-shot pilot cannot be reused: different {field}')
    expected_images = [{k: v for k, v in t.items() if k != 'path'} for t in initial_tasks]
    if seed.get('images') != expected_images or seed.get('phase') != 'development':
        raise ValueError('Seed must be the unchanged six-query few-shot pilot')
    seed_records = engine.load_records(args.seed_run, initial_tasks, args.model)
    if len(seed_records) != 12 or any(r['status'] != 'ok' for _, r in seed_records.values()):
        raise ValueError('All twelve seed few-shot responses must be successful')
    identity = {**initial_identity,
                'purpose': '26_query_four_reference_development_comparison',
                'images': [{k: v for k, v in t.items() if k != 'path'} for t in tasks],
                'reference_query_group_and_paired_pixel_overlap': 0,
                'reference_ids': list(few.REFERENCES), 'initial_query_ids': list(few.QUERIES),
                'additional_query_ids': list(ADDITIONAL),
                'seed_config_sha256': api.digest(seed_bytes),
                'seed_records': [{'sample_id': k[0], 'variant': k[1], 'record_sha256': api.digest(b)}
                                 for k, (b, _) in sorted(seed_records.items())]}
    if check_output and args.output.exists():
        saved = json.loads((args.output / 'run_config.json').read_bytes())
        for field, value in identity.items():
            if saved.get(field) != value:
                raise ValueError(f'Resume refused: different {field}')
    existing = engine.load_records(args.output, tasks, args.model) if check_output else {}
    for pair, (data_bytes, _) in seed_records.items():
        if pair in existing and existing[pair][0] != data_bytes:
            raise ValueError('Existing response conflicts with the immutable few-shot seed')
    cache = {**seed_records, **existing}
    reusable = {k for k, (_, r) in cache.items() if r['status'] == 'ok'}
    return tasks, identity, cache, reusable, references


def report(output, variants=few.VARIANTS, subsets=None):
    if subsets is None:
        subsets = [('initial_6', few.QUERIES), ('additional_20', ADDITIONAL), ('all_26', QUERIES)]
    config = json.loads((output / 'run_config.json').read_bytes())
    truth_path = ROOT / 'outputs/development/private_manifest.csv'
    if api.digest(truth_path.read_bytes()) != config['private_manifest_sha256']:
        raise ValueError('Evaluation labels changed')
    truth = few.read_truth(truth_path)
    results = {}
    for task in config['images']:
        record = json.loads((output / f'{task["sample_id"]}.{task["variant"]}.json').read_bytes())
        api.validate_record(record, task, config['model_requested'])
        if record['status'] != 'ok':
            raise ValueError('Incomplete run; do not omit failures')
        results[(task['sample_id'], task['variant'])] = record['prediction']
    expected = {(s, v) for s in QUERIES for v in variants}
    if set(results) != expected:
        raise ValueError('Missing or duplicate query conditions')
    lines = ['# Expanded four-reference development comparison', '',
             'Fixed references, prompt, model and processing. Development results only.',
             'References are excluded. All subsets remain development data; this is not an independent test.', '',
             '| Subset | Condition | Images | Macro F1 | Label accuracy | Exact label sets | Binary accuracy | Balanced binary accuracy |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    summaries = {}
    for name, samples in subsets:
        if not samples or len(set(samples)) != len(samples) or not set(samples).issubset(set(QUERIES)):
            raise ValueError('Invalid evaluation subset')
        summaries[name] = {}
        for variant in variants:
            y = [{k: truth[s][k] == '1' for k in api.CLASSES} for s in samples]
            p = [results[(s, variant)] for s in samples]
            per_class = {k: metrics(counts([a[k] for a in y], [a[k] for a in p])) for k in api.CLASSES}
            for class_metrics in per_class.values():
                class_metrics['support'] = class_metrics['tp'] + class_metrics['fn']
            binary = counts([any(a.values()) for a in y], [any(a.values()) for a in p])
            pos, neg = binary['tp'] + binary['fn'], binary['tn'] + binary['fp']
            balanced = (binary['tp']/pos + binary['tn']/neg)/2 if pos and neg else None
            n = len(samples)
            result = {'images': n, 'per_class': per_class,
                      'macro_f1': sum(r['f1'] for r in per_class.values())/4,
                      'label_accuracy': sum(a[k] == b[k] for a, b in zip(y, p) for k in api.CLASSES)/(4*n),
                      'exact_matches': sum(a == b for a, b in zip(y, p)),
                      'binary': {**binary, 'accuracy': (binary['tp']+binary['tn'])/n,
                                 'balanced_accuracy': balanced, 'always_positive_accuracy': pos/n}}
            summaries[name][variant] = result
            bal = f'{balanced:.1%}' if balanced is not None else 'n/a'
            lines.append(f'| {name} | {variant} | {n} | {result["macro_f1"]:.3f} | {result["label_accuracy"]:.1%} | '
                         f'{result["exact_matches"]}/{n} | {result["binary"]["accuracy"]:.1%} | {bal} |')
    lines += ['', '## Per-class results', '', '| Subset | Condition | Class | Positive support | Precision | Recall | F1 |',
              '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for name, subset_variants in summaries.items():
        for variant, result in subset_variants.items():
            for label, r in result['per_class'].items():
                recall_text = f'{r["recall"]:.3f}' if r['support'] else 'n/a'
                lines.append(f'| {name} | {variant} | {label} | {r["support"]} | {r["precision"]:.3f} | {recall_text} | {r["f1"]:.3f} |')
    lines += ['', 'Macro F1 averages all four classes with zero-division F1 = 0. A subset with no positive examples of a class cannot measure its recall; inspect supports before comparing subsets.']
    folder = output / 'subset_evaluation'
    folder.mkdir(exist_ok=True)
    (folder / 'metrics.json').write_text(json.dumps({'final_test': False, 'subsets': summaries}, indent=2), encoding='utf-8')
    (folder / 'comparison.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines[5:7 + len(subsets) * len(variants)]), flush=True)
    print(f'Subset report: {folder.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-run', type=Path, default=ROOT / 'outputs/gemini-3.5-fewshot-v1')
    parser.add_argument('--zero-shot', type=Path, default=ROOT / 'outputs/gemini-3.5-classical-v2-pilot')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gemini-3.5-fewshot-development-v1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    engine_args = argparse.Namespace(seed_run=args.seed_run, output=args.output, model='gemini-3.5-flash-lite')
    if args.output.resolve() in (args.seed_run.resolve(), args.zero_shot.resolve()):
        raise ValueError('Keep expanded outputs separate from previous experiments')
    tasks, identity, cache, reusable, references = plan(engine_args, args.zero_shot, args.data)
    engine.plan = lambda _: (tasks, identity, cache, reusable)
    api.build_payload = few.payload_builder(references)
    print('Fixed four references; 26 queries x 2 conditions. Twelve pilot answers reused; 40 new tasks.', flush=True)
    print('Report initial 6, additional 20 and all 26 separately. Development only; no query labels sent.', flush=True)
    sys.argv = [sys.argv[0], '--model', engine_args.model, '--seed-run', str(args.seed_run),
                '--output', str(args.output), '--timeout', '300']
    if args.dry_run:
        sys.argv.append('--dry-run')
    result = engine.main()
    if result == 0 and not args.dry_run:
        report(args.output)
    return result


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
