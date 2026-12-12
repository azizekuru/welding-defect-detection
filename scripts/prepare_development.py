"""Prepare a small, label-blind development set; this is NOT a test split.

Use private_manifest.csv for evaluation only. Give only images/ to the model.
The sampled set is deliberately enriched; it does not represent prevalence.
"""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import cv2

CLASSES = ('pore', 'deposit', 'discontinuity', 'stain')
# Examples already viewed during initial dataset exploration belong to development.
PREVIOUSLY_VIEWED = (
    '200905_161420_0000000008_CAM1_NG_0',
    '200907_064553_0000000001_CAM1_NG_0',
    '200907_074635_0000000001_CAM1_NG_1',
    '200907_192520_0000000001_CAM1_NG_1',
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/lohi-weld'))
    parser.add_argument('--output', type=Path, default=Path('outputs/development'))
    parser.add_argument('--seed', type=int, default=464)
    args = parser.parse_args()
    folder = args.data / 'low_resolution_welds'
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Output is not empty; preserve existing selections.')
    records, invalid = [], []
    for path in sorted(folder.glob('*.jpg')):
        data = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'Cannot read {path}')
        h, w = image.shape
        labels = {shape['label'] for shape in data['shapes']}
        if not labels <= set(CLASSES):
            raise ValueError(f'Unknown classes: {path}')
        valid = True
        for shape in data['shapes']:
            if shape['shape_type'] != 'rectangle':
                raise ValueError(f'Unexpected shape type: {path}')
            (x1, y1), (x2, y2) = shape['points']
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                valid = False
        group = path.stem.rsplit('_', 1)[0]
        record = {'path': path, 'group': group, 'labels': labels,
                  'sha256': sha256(path), 'width': w, 'height': h}
        records.append(record)
        if not valid:
            invalid.append({'image': path.name, 'group': group,
                            'reason': 'invalid_box_requires_review'})
    excluded = {row['group'] for row in invalid}
    candidates = [r for r in records if r['group'] not in excluded]
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    selected, groups, hashes = [], set(), set()

    def add(record):
        if record['group'] in groups or record['sha256'] in hashes:
            return False
        selected.append(record)
        groups.add(record['group'])
        hashes.add(record['sha256'])
        return True

    by_stem = {r['path'].stem: r for r in candidates}
    for stem in PREVIOUSLY_VIEWED:
        if stem not in by_stem:
            raise ValueError(f'Expected explored sample missing: {stem}')
        add(by_stem[stem])
    for label in ('no_annotated_defect', *CLASSES):
        def matches(record):
            return not record['labels'] if label == 'no_annotated_defect' else label in record['labels']
        for record in candidates:
            if sum(matches(r) for r in selected) >= 5:
                break
            if matches(record):
                add(record)
        if sum(matches(r) for r in selected) < 5:
            raise ValueError(f'Cannot cover category {label}')
    for record in candidates:
        if len(selected) >= 30:
            break
        add(record)
    if len(selected) != 30:
        raise ValueError(f'Expected 30 samples, found {len(selected)}')
    rng.shuffle(selected)
    image_folder = args.output / 'images'
    image_folder.mkdir(parents=True)
    manifest = []
    counts = Counter()
    for i, record in enumerate(selected, 1):
        sample = f'dev_{i:03d}'
        image = cv2.imread(str(record['path']), cv2.IMREAD_GRAYSCALE)
        # PNG is lossless; no annotation rectangles, labels or enhancement.
        if not cv2.imwrite(str(image_folder / f'{sample}.png'), image):
            raise OSError(f'Cannot write {sample}')
        counts.update(record['labels'] or {'no_annotated_defect'})
        manifest.append({'sample_id': sample, 'source_image': record['path'].name,
                         'capture_group': record['group'], 'source_sha256': record['sha256'],
                         'width': record['width'], 'height': record['height'],
                         'has_annotated_defect': int(bool(record['labels'])),
                         **{k: int(k in record['labels']) for k in CLASSES}})
    write_csv(args.output / 'private_manifest.csv', manifest)
    # Reserve ALL paired crops and identical JPEGs for future test exclusion.
    reserved = [r for r in records if r['group'] in groups or r['sha256'] in hashes]
    write_csv(args.output / 'reserved_development_images.csv',
              [{'source_image': r['path'].name, 'capture_group': r['group'],
                'source_sha256': r['sha256']} for r in reserved])
    (args.output / 'excluded_annotations.json').write_text(json.dumps(invalid, indent=2), encoding='utf-8')
    summary = {'purpose': 'development_only', 'subset': folder.name, 'seed': args.seed,
               'selected_images': len(selected), 'distinct_capture_groups': len(groups),
               'reserved_images': len(reserved), 'images_per_label': dict(counts),
               'selection': 'category-enriched; not representative of dataset prevalence',
               'test_set_created': False, 'model_predictions_created': False,
               'exclude_from_future_test': ['reserved development groups and source hashes',
                                            'all other previously explored or prompt-tuning images']}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Prepared: {args.output.resolve()}')


if __name__ == '__main__':
    main()
