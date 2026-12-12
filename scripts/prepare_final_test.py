"""Freeze an enriched, group-disjoint holdout and export anonymous test inputs.

No API calls. Labels remain in private_manifest.csv, outside model inputs.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random

import cv2
import numpy as np
import run_gemini_pilot as pilot
from preprocess_images import stretch

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(args, write=False):
    protocol_bytes = args.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    if (protocol['phase'] != 'test' or protocol['prompt'] != pilot.PROMPT
            or protocol['generation_config'] != pilot.GENERATION
            or protocol['conditions'] != ['original', 'contrast'] or protocol['resize_factor'] != 1):
        raise ValueError('Unexpected frozen protocol')
    reserved = list(csv.DictReader(args.reserved.open(encoding='utf-8')))
    dev_groups = {r['capture_group'] for r in reserved}
    dev_sources = {r['source_image'] for r in reserved}
    records, invalid = [], set()
    for path in sorted(args.data.glob('*.jpg')):
        raw = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'Cannot decode {path.name}')
        h, w = image.shape
        annotation_bytes = path.with_suffix('.json').read_bytes()
        annotation = json.loads(annotation_bytes)
        labels = {s['label'] for s in annotation['shapes']}
        if not labels <= set(pilot.CLASSES):
            raise ValueError('Unknown annotation classes')
        group = path.stem.rsplit('_', 1)[0]
        for shape in annotation['shapes']:
            if shape['shape_type'] != 'rectangle':
                raise ValueError('Unexpected annotation type')
            (x1, y1), (x2, y2) = shape['points']
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                invalid.add(group)
        records.append({'source': path.name, 'group': group, 'image': image, 'labels': labels,
                        'source_sha256': sha(raw), 'annotation_sha256': sha(annotation_bytes),
                        'pixel_sha256': sha(f'{w}x{h}:'.encode() + image.tobytes())})
    if len(records) != 2000 or not dev_sources <= {r['source'] for r in records}:
        raise ValueError('Expected complete 2000-image low-resolution source and reserved development captures')
    parent = {r['group']: r['group'] for r in records}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    seen_pixels = {}
    for r in records:
        if r['pixel_sha256'] in seen_pixels:
            union(r['group'], seen_pixels[r['pixel_sha256']])
        seen_pixels[r['pixel_sha256']] = r['group']
    excluded_components = {find(g) for g in dev_groups | invalid}
    components = {}
    for r in records:
        component = find(r['group'])
        r['component'] = component
        if component not in excluded_components:
            components.setdefault(component, []).append(r)
    rng = random.Random(protocol['selection_seed'])
    negative_groups = sorted(c for c, values in components.items() if any(not r['labels'] for r in values))
    rng.shuffle(negative_groups)
    negative_groups = negative_groups[:protocol['annotation_negative_images']]
    positive_groups = sorted(c for c, values in components.items()
                             if c not in negative_groups and any(r['labels'] for r in values))
    rng.shuffle(positive_groups)
    positive_groups = positive_groups[:protocol['annotation_positive_images']]
    if len(negative_groups) != protocol['annotation_negative_images'] or len(positive_groups) != protocol['annotation_positive_images']:
        raise ValueError('Not enough disjoint groups for the frozen sample sizes')
    selected = []
    for component in negative_groups:
        selected.append(rng.choice([r for r in components[component] if not r['labels']]))
    for component in positive_groups:
        selected.append(rng.choice([r for r in components[component] if r['labels']]))
    rng.shuffle(selected)
    assert len({r['component'] for r in selected}) == len(selected) == protocol['test_images']
    assert not {r['component'] for r in selected} & excluded_components
    tasks, private_rows, exports = [], [], []
    for index, r in enumerate(selected, 1):
        sample = f'test_{index:03d}'
        original = r['image']
        enhanced, _, _ = stretch(original, *protocol['contrast_percentiles'])
        for variant, image in [('original', original), ('contrast', enhanced)]:
            ok, data = cv2.imencode('.png', image)
            if not ok:
                raise OSError('PNG encoding failed')
            data = data.tobytes()
            exports.append((Path('variants') / variant / f'{sample}.png', data))
            tasks.append({'sample_id': sample, 'variant': variant, 'sha256': sha(data)})
        private_rows.append({'sample_id': sample, 'source_image': r['source'], 'capture_group': r['group'],
                             'component': r['component'], 'source_sha256': r['source_sha256'],
                             'annotation_sha256': r['annotation_sha256'], 'pixel_sha256': r['pixel_sha256'],
                             'width': original.shape[1], 'height': original.shape[0],
                             'has_annotated_defect': int(bool(r['labels'])),
                             **{k: int(k in r['labels']) for k in pilot.CLASSES}})
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(private_rows[0]));writer.writeheader();writer.writerows(private_rows)
    private_bytes = stream.getvalue().encode('utf-8')
    source_fingerprint = sha(json.dumps([(r['source'], r['source_sha256'], r['annotation_sha256']) for r in records]).encode())
    test_plan = {'phase': 'test', 'purpose': 'frozen_holdout_comparison',
                 'protocol_sha256': sha(protocol_bytes), 'dataset_fingerprint': source_fingerprint,
                 'private_manifest_sha256': sha(private_bytes), 'images': tasks,
                 'selection': protocol['selection'], 'total_samples': len(selected),
                 'positive_samples': len(positive_groups), 'negative_samples': len(negative_groups),
                 'development_overlap': 0, 'invalid_group_count': len(invalid),
                 'pixel_and_capture_components_excluded': len(excluded_components)}
    support = {k: sum(k in r['labels'] for r in selected) for k in pilot.CLASSES}
    summary = {k: v for k, v in test_plan.items() if k != 'images'}
    summary.update({'condition_count': 2, 'planned_requests': len(tasks), 'class_support': support,
                    'api_requests_made': 0, 'native_dimensions_preserved': True,
                    'warning': '30 annotation-negative and 120 positive examples: enriched holdout, not natural prevalence or industrial acceptance.'})
    extras = {'test_plan.json': (json.dumps(test_plan, indent=2) + '\n').encode(),
              'private_manifest.csv': private_bytes,
              'preparation_summary.json': (json.dumps(summary, indent=2) + '\n').encode()}
    if args.output.exists():
        for name, data in extras.items():
            path = args.output / name
            if not path.is_file() or path.read_bytes() != data:
                raise ValueError('Existing holdout differs; do not redraw or overwrite it')
        for relative, data in exports:
            path = args.output / relative
            if path.exists() and path.read_bytes() != data:
                raise ValueError('Existing test input differs')
    if write:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, data in extras.items():
            path = args.output / name
            if not path.exists():
                path.write_bytes(data)
        for relative, data in exports:
            path = args.output / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--reserved', type=Path, default=ROOT / 'outputs/development/reserved_development_images.csv')
    parser.add_argument('--protocol', type=Path, default=ROOT / 'configs/final_protocol_v1.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/final-test-v1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare(args, write=not args.dry_run), indent=2))
    print('No API calls. Holdout preparation only.')


if __name__ == '__main__':
    main()
