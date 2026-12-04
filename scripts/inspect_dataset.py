"""Audit LoHi-WELD LabelMe annotations and export annotated examples.

Ground truth is used only for this inspection, never as a detector input.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

CLASSES = ('pore', 'deposit', 'discontinuity', 'stain')
SUBSETS = ('low_resolution_welds', 'high_resolution_welds')
COLORS = {'pore': (40, 70, 240), 'deposit': (40, 200, 240),
          'discontinuity': (240, 150, 40), 'stain': (180, 70, 200)}


def inspect(root, output):
    output.mkdir(parents=True, exist_ok=True)
    rows, summary, examples, errors, warnings = [], {}, {}, [], []
    for subset in SUBSETS:
        folder = root / subset
        if not folder.is_dir():
            raise FileNotFoundError(f'Missing directory: {folder}')
        images = sorted(folder.glob('*.jpg'))
        boxes, presence = Counter(), Counter()
        missing = [p.name for p in folder.glob('*.json') if not p.with_suffix('.jpg').exists()]
        errors.extend(f'{subset}: image missing for {p}' for p in missing)
        empty = 0
        for path in images:
            annotation = path.with_suffix('.json')
            if not annotation.exists():
                errors.append(f'Missing annotation: {annotation}')
                continue
            try:
                data = json.loads(annotation.read_text(encoding='utf-8'))
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError('Cannot decode image')
                h, w = image.shape
                if (w, h) != (data['imageWidth'], data['imageHeight']):
                    if (h, w) == (data['imageWidth'], data['imageHeight']):
                        warnings.append({'subset': subset, 'image': path.name,
                                         'issue': 'swapped_dimension_metadata',
                                         'actual_width': w, 'actual_height': h})
                    else:
                        raise ValueError('Annotation/image size mismatch')
                labels = []
                for shape in data['shapes']:
                    label = shape['label']
                    if label not in CLASSES or shape['shape_type'] != 'rectangle':
                        raise ValueError(f'Unexpected annotation: {label}')
                    points = np.array(shape['points'], dtype=float)
                    if points.shape != (2, 2) or not np.isfinite(points).all():
                        raise ValueError('Invalid rectangle coordinates')
                    (x1, y1), (x2, y2) = points
                    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                        warnings.append({'subset': subset, 'image': path.name,
                                         'issue': 'invalid_box_requires_review', 'label': label,
                                         'points': points.tolist()})
                    labels.append(label)
                counts = Counter(labels)
                boxes.update(counts)
                presence.update(set(labels))
                empty += not labels
                row = {'subset': subset, 'image': path.name, 'width': w, 'height': h,
                       'has_annotated_defect': int(bool(labels)),
                       **{label: counts[label] for label in CLASSES}}
                rows.append(row)
                keys = sorted(set(labels)) if labels else ['no_annotated_defect']
                for label in keys:
                    key = (subset, label)
                    if key not in examples:
                        examples[key] = (path, data)
            except (ValueError, KeyError, TypeError) as exc:
                errors.append(f'{path.name}: {exc}')
        summary[subset] = {'images': len(images), 'validated_images': sum(r['subset'] == subset for r in rows),
                           'no_annotated_defect': empty,
                           'boxes_per_class': {k: boxes[k] for k in CLASSES},
                           'images_per_class': {k: presence[k] for k in CLASSES}}
    if errors:
        (output / 'validation_errors.json').write_text(json.dumps(errors, indent=2), encoding='utf-8')
        raise ValueError(f'{len(errors)} data errors; see {output / "validation_errors.json"}')
    (output / 'annotation_warnings.json').write_text(json.dumps(warnings, indent=2), encoding='utf-8')
    (output / 'validation_errors.json').unlink(missing_ok=True)
    with (output / 'inventory.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / 'dataset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    tiles = []
    for (subset, label), (path, data) in examples.items():
        image = cv2.imread(str(path))
        scale = min(850 / image.shape[1], 210 / image.shape[0])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        for shape in data['shapes']:
            p1, p2 = np.rint(np.array(shape['points']) * scale).astype(int)
            color = COLORS[shape['label']]
            cv2.rectangle(image, tuple(p1), tuple(p2), color, 2)
            cv2.putText(image, shape['label'], tuple(p1 + [0, 12]), cv2.FONT_HERSHEY_SIMPLEX, .34, color, 1)
        tile = np.full((285, 900, 3), 245, dtype=np.uint8)
        cv2.putText(tile, f'{subset} | example containing: {label}', (15, 22), cv2.FONT_HERSHEY_SIMPLEX, .52, (25, 25, 25), 1)
        cv2.putText(tile, path.name, (15, 46), cv2.FONT_HERSHEY_SIMPLEX, .38, (25, 25, 25), 1)
        tile[60:60 + image.shape[0], 15:15 + image.shape[1]] = image
        tiles.append(tile)
    gallery = np.vstack(tiles)
    if not cv2.imwrite(str(output / 'annotated_examples.jpg'), gallery):
        raise OSError('Could not save gallery')
    print(json.dumps(summary, indent=2))
    print(f'Validated {len(rows)} images. Reports: {output.resolve()}')
    print(f'Annotation warnings: {len(warnings)}. Original files are unchanged.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/lohi-weld'))
    parser.add_argument('--output', type=Path, default=Path('reports'))
    args = parser.parse_args()
    inspect(args.data, args.output)
