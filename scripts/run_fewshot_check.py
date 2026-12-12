"""Four labelled development references, six separate queries, two conditions.

Only reference labels are sent. Query labels, source names and annotation boxes
are never supplied. Uses the unchanged request engine in this process, with a
new payload builder and a separate immutable run identity. No training occurs.
"""
import argparse
import base64
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import prepare_classical_v2 as preparation
import run_development as engine
import run_gemini_pilot as api
from evaluate_pilot import evaluate

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ('dev_011', 'dev_019', 'dev_022', 'dev_023')
QUERIES = ('dev_001', 'dev_003', 'dev_004', 'dev_006', 'dev_008', 'dev_013')
VARIANTS = ('original', 'clahe')
INSTRUCTION = ('Four labelled reference photographs from the development dataset follow. '
               'Use them as examples of how the four categories are applied in this dataset. '
               'Labels describe the entire reference photograph and can coexist. '
               'The all-false reference has no annotated defect among these categories. '
               'Then classify ONLY the last, unlabelled query photograph. '
               'Do not copy a reference answer automatically. Return only the four boolean fields for the query.')


def read_truth(path):
    rows = list(csv.DictReader(path.open(encoding='utf-8')))
    truth = {r['sample_id']: r for r in rows}
    if len(truth) != len(rows):
        raise ValueError('Duplicate development IDs')
    if any(r[k] not in ('0', '1') for r in rows for k in api.CLASSES):
        raise ValueError('Invalid label value')
    return truth


def validate(prepared, data_folder, truth_path, baseline):
    config = preparation.load_config(ROOT / 'configs/classical_v2.json')
    manifest = preparation.verify(ROOT / 'outputs/development/images', prepared, config)
    truth = read_truth(truth_path)
    if set(REFERENCES) & set(QUERIES):
        raise ValueError('Reference/query IDs overlap')
    groups = [truth[s]['capture_group'] for s in (*REFERENCES, *QUERIES)]
    if len(set(groups)) != len(groups):
        raise ValueError('Reference/query capture groups overlap')
    # Compare all paired crops in the selected groups, not only chosen images.
    group_pixels = {}
    for group in groups:
        paths = list(data_folder.glob(group + '_*.jpg'))
        if not paths:
            raise FileNotFoundError('Missing source capture group')
        pixels = set()
        for path in paths:
            im = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise ValueError('Cannot decode source crop')
            pixels.add(api.digest(str(im.shape).encode() + im.tobytes()))
        group_pixels[group] = pixels
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            if group_pixels[a] & group_pixels[b]:
                raise ValueError('Duplicate decoded crop across selected groups')
    references = []
    for sample in REFERENCES:
        row = truth[sample]
        source = data_folder / row['source_image']
        if api.digest(source.read_bytes()) != row['source_sha256']:
            raise ValueError('Reference source changed')
        annotation_bytes = source.with_suffix('.json').read_bytes()
        annotation = json.loads(annotation_bytes)
        labels = {s['label'] for s in annotation['shapes']}
        if not labels.issubset(set(api.CLASSES)):
            raise ValueError('Unknown reference annotation label')
        expected = {k: k in labels for k in api.CLASSES}
        if expected != {k: row[k] == '1' for k in api.CLASSES}:
            raise ValueError('Reference labels differ from source annotations')
        image_path = prepared / 'variants/original' / f'{sample}.png'
        image_bytes = image_path.read_bytes()
        decoded = preparation.load_image(image_path)
        source_pixels = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if not np.array_equal(decoded, source_pixels):
            raise ValueError('Reference pixels differ from original source')
        references.append({'sample_id': sample, 'labels': expected,
                           'sha256': api.digest(image_bytes), 'bytes': image_bytes,
                           'annotation_sha256': api.digest(annotation_bytes)})
    if not all(any(r['labels'][k] for r in references) for k in api.CLASSES):
        raise ValueError('Reference examples do not cover every class')
    if not any(not any(r['labels'].values()) for r in references):
        raise ValueError('Reference set needs an annotation-negative example')
    old_bytes = (baseline / 'run_config.json').read_bytes()
    old = json.loads(old_bytes)
    for field, value in {'model_requested': 'gemini-3.5-flash-lite', 'prompt': api.PROMPT,
                         'generation_config': api.GENERATION, 'ground_truth_supplied': False}.items():
        if old.get(field) != value:
            raise ValueError(f'Baseline mismatch: {field}')
    old_tasks = {(r['sample_id'], r['variant']): r for r in old['images']}
    new_index = {(r['sample_id'], r['variant']): r for r in manifest['images'] if r['role'] == 'variants'}
    tasks, baseline_records = [], []
    for sample in QUERIES:
        for variant in VARIANTS:
            row = new_index[(sample, variant)]
            if old_tasks[(sample, variant)]['sha256'] != row['sha256']:
                raise ValueError('Query pixels differ from zero-shot baseline')
            task = {'sample_id': sample, 'variant': variant, 'sha256': row['sha256'],
                    'path': prepared / row['relative_path']}
            record_path = baseline / f'{sample}.{variant}.json'
            record_bytes = record_path.read_bytes()
            record = json.loads(record_bytes)
            api.validate_record(record, task, 'gemini-3.5-flash-lite')
            if record['status'] != 'ok':
                raise ValueError('Baseline incomplete')
            baseline_records.append({'sample_id': sample, 'variant': variant,
                                     'record_sha256': api.digest(record_bytes)})
            tasks.append(task)
    reference_info = [{k: v for k, v in r.items() if k != 'bytes'} for r in references]
    context_hash = api.digest(json.dumps({'instruction': INSTRUCTION, 'references': reference_info}, sort_keys=True).encode())
    for task in tasks:
        task['context_sha256'] = context_hash
    identity = {'purpose': 'four_reference_development_diagnostic', 'phase': 'development',
                'model_requested': 'gemini-3.5-flash-lite', 'generation_config': api.GENERATION,
                'prompt': api.PROMPT + '\n\n' + INSTRUCTION,
                'prompt_sha256': api.digest((api.PROMPT + '\n\n' + INSTRUCTION).encode()),
                'ground_truth_supplied': True, 'ground_truth_scope': 'reference_examples_only',
                'query_labels_supplied': False, 'reference_images': reference_info,
                'references_native_original_in_both_conditions': True,
                'reference_query_group_and_paired_pixel_overlap': 0,
                'context_sha256': context_hash,
                'preparation_manifest_sha256': api.digest((prepared / 'preparation_manifest.json').read_bytes()),
                'private_manifest_sha256': api.digest(truth_path.read_bytes()),
                'baseline_config_sha256': api.digest(old_bytes), 'baseline_records': baseline_records,
                'images': [{k: v for k, v in t.items() if k != 'path'} for t in tasks]}
    return tasks, identity, references


def payload_builder(references):
    def build(data):
        if not data.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Expected PNG query')
        parts = [{'text': api.PROMPT + '\n\n' + INSTRUCTION}]
        for i, ref in enumerate(references, 1):
            if api.digest(ref['bytes']) != ref['sha256']:
                raise ValueError('Reference changed in memory')
            parts.extend([{'text': f'Reference {i}:'},
                          {'inlineData': {'mimeType': 'image/png', 'data': base64.b64encode(ref['bytes']).decode('ascii')}},
                          {'text': 'Reference labels: ' + json.dumps(ref['labels'])}])
        parts.extend([{'text': 'Unlabelled query photograph: return its JSON classification only.'},
                      {'inlineData': {'mimeType': 'image/png', 'data': base64.b64encode(data).decode('ascii')}}])
        return {'contents': [{'role': 'user', 'parts': parts}], 'generationConfig': api.GENERATION}
    return build


def compare(baseline, output, truth):
    old, _ = evaluate(baseline, truth)
    new, _ = evaluate(output, truth)
    config = json.loads((output / 'run_config.json').read_bytes())
    if api.digest((baseline / 'run_config.json').read_bytes()) != config['baseline_config_sha256']:
        raise ValueError('Baseline config changed after planning')
    for r in config['baseline_records']:
        path = baseline / f'{r["sample_id"]}.{r["variant"]}.json'
        if api.digest(path.read_bytes()) != r['record_sha256']:
            raise ValueError('Baseline response changed after planning')
    rows = ['# Matched development reference-context comparison', '',
            'Same six queries and model settings. Four labelled reference examples added.', '',
            '| Query processing | Context | Macro F1 | Exact label sets | Discontinuity found | Deposit found | Negative images correct |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for variant in VARIANTS:
        for label, result in [('zero-shot', old['variants'][variant]), ('four references', new['variants'][variant])]:
            if result['images'] != len(QUERIES):
                raise ValueError('Baseline comparison must contain the same six queries')
            d, e, b = result['per_class']['discontinuity'], result['per_class']['deposit'], result['binary']
            rows.append(f'| {variant} | {label} | {result["macro_f1"]:.3f} | {result["exact_match_count"]}/6 | '
                        f'{d["tp"]}/{d["tp"]+d["fn"]} | {e["tp"]}/{e["tp"]+e["fn"]} | {b["tn"]}/{b["tn"]+b["fp"]} |')
    rows += ['', 'Development diagnosis only. Not independent test accuracy; reference selection and query selection are not representative.']
    folder = output / 'matched_comparison'
    folder.mkdir(exist_ok=True)
    (folder / 'comparison.md').write_text('\n'.join(rows), encoding='utf-8')
    (folder / 'metrics.json').write_text(json.dumps({'zero_shot': old, 'four_references': new}, indent=2), encoding='utf-8')
    print('\n'.join(rows[4:]), flush=True)
    print(f'Matched comparison: {folder.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'outputs/gemini-3.5-classical-v2-pilot')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gemini-3.5-fewshot-v1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    truth_path = ROOT / 'outputs/development/private_manifest.csv'
    tasks, identity, references = validate(ROOT / 'outputs/classical-v2', args.data, truth_path, args.baseline)
    def plan(engine_args):
        if engine_args.output.exists():
            saved = json.loads((engine_args.output / 'run_config.json').read_bytes())
            for key, value in identity.items():
                if saved.get(key) != value:
                    raise ValueError(f'Resume refused: different {key}')
        cache = engine.load_records(engine_args.output, tasks, engine_args.model)
        reusable = {key for key, (_, record) in cache.items() if record['status'] == 'ok'}
        return tasks, identity, cache, reusable
    engine.plan = plan
    api.build_payload = payload_builder(references)
    print('Four labelled reference images per request; six separate queries x original/CLAHE = 12 new tasks.', flush=True)
    print('Reference labels supplied; QUERY LABELS NOT supplied. No annotated images sent.', flush=True)
    sys.argv = [sys.argv[0], '--model', 'gemini-3.5-flash-lite', '--seed-run', str(args.baseline),
                '--output', str(args.output), '--timeout', '300']
    if args.dry_run:
        sys.argv.append('--dry-run')
    result = engine.main()
    if result == 0 and not args.dry_run:
        compare(args.baseline, args.output, truth_path)
    return result


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
