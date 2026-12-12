"""Human-only analysis of saved discontinuity predictions and manual boxes.

No API calls; no model input is generated. Annotated review sheets must never
be sent to the model as evaluation input. Original dataset files are read-only.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('original', 'contrast', 'contrast_bilateral')
BOX_COLOR = (225, 100, 20)  # blue, BGR


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_examples(records):
    missed = [r for r in records if r['category'] == 'missed_in_all_variants']
    selected = []
    for narrow in (True, False):
        selected += [r for r in missed if (r['width'] < 150) == narrow][:2]
    for category, count in [('found_in_all_variants', 2), ('variant_sensitive_positive', 1),
                            ('false_positive_in_some_variant', 1)]:
        selected += [r for r in records if r['category'] == category][:count]
    seen = {r['sample_id'] for r in selected}
    for r in records:
        if len(selected) >= 8:
            break
        if r['sample_id'] not in seen:
            selected.append(r)
            seen.add(r['sample_id'])
    return selected


def render_row(record, image_root, data_root):
    image = cv2.imread(str(image_root / 'original' / f'{record["sample_id"]}.png'), 0)
    source = cv2.imread(str(data_root / record['source_image']), 0)
    if image is None or source is None or not np.array_equal(image, source):
        raise ValueError('Review original does not match dataset pixels')
    variants = [image, image,
                cv2.imread(str(image_root / 'contrast' / f'{record["sample_id"]}.png'), 0),
                cv2.imread(str(image_root / 'contrast_bilateral' / f'{record["sample_id"]}.png'), 0)]
    if any(x is None or x.shape != image.shape for x in variants):
        raise ValueError('Missing or differently sized variants')
    row = np.full((290, 1920, 3), 247, dtype=np.uint8)
    yesno = lambda value: 'YES' if value else 'NO'
    p = record['prediction']
    title = (f'{record["sample_id"]} | GT discontinuity: {yesno(record["truth"])} | '
             f'Predictions original/contrast/filter: {yesno(p[0])}/{yesno(p[1])}/{yesno(p[2])}')
    cv2.putText(row, title, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, .64, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(row, f'{record["category"]} | native {image.shape[1]}x{image.shape[0]} pixels | manual discontinuity boxes: {len(record["boxes"])}',
                (15, 49), cv2.FONT_HERSHEY_SIMPLEX, .5, (70, 70, 70), 1, cv2.LINE_AA)
    h, w = image.shape
    scale = max(1, min(450 // w, 180 // h))
    for column, (variant, heading) in enumerate(zip(variants, ('Original (no annotations)', 'Manual GT on original (BLUE)',
                                                             'Contrast (no annotations)', 'Contrast + filter (no annotations)'))):
        cv2.putText(row, heading, (column * 480 + 15, 76), cv2.FONT_HERSHEY_SIMPLEX, .52,
                    (30, 30, 30), 1, cv2.LINE_AA)
        shown = cv2.cvtColor(cv2.resize(variant, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        if column == 1:
            for box in record['boxes']:
                (x1, y1), (x2, y2) = box
                start = (max(0, round(x1 * scale)), max(0, round(y1 * scale)))
                end = (min(w * scale - 1, round(x2 * scale)), min(h * scale - 1, round(y2 * scale)))
                cv2.rectangle(shown, start, end, BOX_COLOR, 2)
        left = column * 480 + 15 + (450 - shown.shape[1]) // 2
        top = 90 + (180 - shown.shape[0]) // 2
        row[top:top + shown.shape[0], left:left + shown.shape[1]] = shown
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'outputs/gemini-3.5-development-v1')
    parser.add_argument('--truth', type=Path, default=ROOT / 'outputs/development/private_manifest.csv')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--images', type=Path, default=ROOT / 'outputs/preprocessing-v1/variants')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/discontinuity-review-v1')
    args = parser.parse_args()
    config = json.loads((args.run / 'run_config.json').read_text(encoding='utf-8'))
    tasks = {(r['sample_id'], r['variant']): r for r in config['images']}
    records = []
    box_stats = {'total_boxes': 0, 'horizontal_end_centers': 0, 'top_bottom_centers': 0}
    for truth in csv.DictReader(args.truth.open(encoding='utf-8')):
        sample = truth['sample_id']
        source = args.data / truth['source_image']
        if sha256(source) != truth['source_sha256']:
            raise ValueError('Dataset source differs from development manifest')
        image = cv2.imread(str(source), 0)
        h, w = image.shape
        annotation = json.loads(source.with_suffix('.json').read_text(encoding='utf-8'))
        boxes = [s['points'] for s in annotation['shapes'] if s['label'] == 'discontinuity']
        actual = bool(boxes)
        if actual != (truth['discontinuity'] == '1'):
            raise ValueError('Ground truth CSV and source JSON disagree')
        for (x1, y1), (x2, y2) in boxes:
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError('Invalid discontinuity annotation')
            cx, cy = (x1 + x2) / (2 * w), (y1 + y2) / (2 * h)
            box_stats['total_boxes'] += 1
            box_stats['horizontal_end_centers'] += cx <= .15 or cx >= .85
            box_stats['top_bottom_centers'] += cy <= .20 or cy >= .80
        predictions = []
        for variant in VARIANTS:
            path = args.images / variant / f'{sample}.png'
            record = json.loads((args.run / f'{sample}.{variant}.json').read_text(encoding='utf-8'))
            if record['status'] != 'ok' or record['requested_model'] != config['model_requested']:
                raise ValueError('Run incomplete or model differs')
            if sha256(path) != record['sha256'] or record['sha256'] != tasks[(sample, variant)]['sha256']:
                raise ValueError('Image identity differs from saved prediction')
            value = record['prediction']['discontinuity']
            if type(value) is not bool:
                raise ValueError('Invalid prediction value')
            predictions.append(value)
        total = sum(predictions)
        category = ('missed_in_all_variants' if actual and total == 0 else
                    'found_in_all_variants' if actual and total == 3 else
                    'variant_sensitive_positive' if actual else
                    'false_positive_in_some_variant' if total else 'negative_in_all_variants')
        records.append({'sample_id': sample, 'source_image': source.name, 'width': w, 'height': h,
                        'truth': actual, 'prediction': predictions, 'boxes': boxes, 'category': category})
    records.sort(key=lambda r: r['sample_id'])
    selected = choose_examples(records)
    args.output.mkdir(parents=True, exist_ok=True)
    pages = []
    for page_index in range(math.ceil(len(selected) / 4)):
        header = np.full((100, 1920, 3), 235, dtype=np.uint8)
        cv2.putText(header, 'DISCONTINUITY ERROR REVIEW - HUMAN ONLY', (15, 33), cv2.FONT_HERSHEY_SIMPLEX, .85, (25, 25, 25), 2, cv2.LINE_AA)
        cv2.putText(header, 'Blue boxes are MANUAL dataset labels. Gemini predicted image-level presence only. NEVER send this sheet to the model.',
                    (15, 66), cv2.FONT_HERSHEY_SIMPLEX, .60, (40, 40, 40), 1, cv2.LINE_AA)
        rows = [render_row(r, args.images, args.data) for r in selected[page_index * 4:(page_index + 1) * 4]]
        path = args.output / f'review_{page_index + 1:02d}.png'
        if not cv2.imwrite(str(path), np.vstack([header, *rows])):
            raise OSError('Could not save review sheet')
        pages.append(path.name)
    categories = {key: sum(r['category'] == key for r in records) for key in sorted({r['category'] for r in records})}
    summary = {'purpose': 'human_development_error_review_only', 'model': config['model_requested'],
               'samples_reviewed': len(records), 'positive_images': sum(r['truth'] for r in records),
               'categories': categories, 'box_location_diagnostics': box_stats,
               'location_definitions': {'horizontal_end_centers': 'center x <= 15% or >= 85% of cropped image width',
                                        'top_bottom_centers': 'center y <= 20% or >= 80% of cropped image height'},
               'selected_panel_examples': [r['sample_id'] for r in selected], 'pages': pages,
               'api_requests_made': 0, 'annotations_sent_to_model': False,
               'warning': 'Selected examples explain existing errors; they are not a new accuracy experiment.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (args.output / 'review_index.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['sample_id','category','truth','original','contrast','contrast_bilateral','width','height','box_count'])
        writer.writeheader()
        for r in records:
            writer.writerow({'sample_id': r['sample_id'], 'category': r['category'], 'truth': int(r['truth']),
                             **dict(zip(VARIANTS, map(int, r['prediction']))), 'width': r['width'],
                             'height': r['height'], 'box_count': len(r['boxes'])})
    print(json.dumps(summary, indent=2))
    print(f'Review: {args.output.resolve()}')


if __name__ == '__main__':
    main()
