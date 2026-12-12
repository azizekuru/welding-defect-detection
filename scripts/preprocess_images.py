"""Export paired classical preprocessing candidates without using ground truth.

Only variants/*/*.png are possible model inputs. Review sheets and metrics are
for human inspection; their image statistics are NOT classification accuracy.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

VARIANTS = ('original', 'contrast', 'contrast_bilateral')


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stretch(image, low_percentile, high_percentile):
    low, high = np.percentile(image, [low_percentile, high_percentile])
    if high <= low:
        return image.copy(), float(low), float(high)
    result = (image.astype(np.float32) - low) * (255.0 / (high - low))
    return np.rint(np.clip(result, 0, 255)).astype(np.uint8), float(low), float(high)


def review_row(sample_id, variants, titles):
    # Integer nearest-neighbour magnification is for visual review only.
    # Each variant receives exactly the same display scaling and padding.
    h, w = variants['original'].shape
    factor = max(1, min(360 // w, 170 // h))
    panel = np.full((230, 1200, 3), 248, dtype=np.uint8)
    for col, (key, title) in enumerate(zip(VARIANTS, titles)):
        x = 400 * col
        cv2.putText(panel, title, (x + 10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(panel, f'{sample_id} | {w}x{h} | display {factor}x',
                    (x + 10, 42), cv2.FONT_HERSHEY_SIMPLEX, .4,
                    (65, 65, 65), 1, cv2.LINE_AA)
        shown = cv2.resize(variants[key], (w * factor, h * factor),
                           interpolation=cv2.INTER_NEAREST)
        # The selected development images are small; avoid silently resizing
        # oversized future datasets in a misleading review panel.
        if shown.shape[1] > 380 or shown.shape[0] > 175:
            raise ValueError('Review sheets support images <= 380x175 pixels.')
        y = 52 + (175 - shown.shape[0]) // 2
        left = x + 10 + (380 - shown.shape[1]) // 2
        panel[y:y + shown.shape[0], left:left + shown.shape[1]] = cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)
    return panel


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Cannot save {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('outputs/development/images'))
    parser.add_argument('--output', type=Path, default=Path('outputs/preprocessing-v1'))
    parser.add_argument('--config', type=Path, default=Path('configs/preprocessing_v1.json'))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if tuple(config['variants']) != VARIANTS:
        raise ValueError('Unsupported variant configuration')
    low = config['contrast']['lower_percentile']
    high = config['contrast']['upper_percentile']
    bilateral = config['bilateral']
    if not (0 <= low < high <= 100):
        raise ValueError('Invalid contrast percentiles')
    if not (isinstance(bilateral['diameter'], int) and bilateral['diameter'] > 0
            and bilateral['diameter'] % 2 == 1 and bilateral['sigma_color'] > 0
            and bilateral['sigma_space'] > 0):
        raise ValueError('Invalid bilateral parameters')
    if args.input.resolve() == args.output.resolve() or args.input.resolve() in args.output.resolve().parents:
        raise ValueError('Input and output must be separate directories')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Output is not empty. Use a new versioned output directory.')
    files = sorted(args.input.glob('*.png'))
    if not files:
        raise FileNotFoundError(f'No PNG images in {args.input}')
    # Validate all sources before exporting anything.
    sources = []
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError(f'Expected uint8 grayscale input: {path}')
        if image.shape[1] > 380 or image.shape[0] > 175:
            raise ValueError(f'Input is too large for this development review: {path}')
        sources.append((path, image))
    for key in VARIANTS:
        (args.output / 'variants' / key).mkdir(parents=True)
    review_folder = args.output / 'review'
    review_folder.mkdir()
    records, image_stats, review_rows = [], [], []
    for path, original in sources:
        contrast, lower_value, upper_value = stretch(original, low, high)
        filtered = cv2.bilateralFilter(contrast, d=bilateral['diameter'],
                                      sigmaColor=bilateral['sigma_color'],
                                      sigmaSpace=bilateral['sigma_space'],
                                      borderType=cv2.BORDER_REFLECT_101)
        variants = {'original': original, 'contrast': contrast,
                    'contrast_bilateral': filtered}
        for key, image in variants.items():
            output = args.output / 'variants' / key / path.name
            save_image(output, image)
            records.append({'sample_id': path.stem, 'variant': key,
                            'relative_path': output.relative_to(args.output).as_posix(),
                            'input_sha256': file_hash(path), 'output_sha256': file_hash(output)})
            image_stats.append({'sample_id': path.stem, 'variant': key,
                                'width': image.shape[1], 'height': image.shape[0],
                                'mean_intensity': float(image.mean()),
                                'std_intensity': float(image.std()),
                                'zero_percent': float(100 * np.mean(image == 0)),
                                'max_percent': float(100 * np.mean(image == 255)),
                                'mean_absolute_change': float(np.abs(image.astype(float) - original).mean()),
                                'stretch_lower_value': lower_value, 'stretch_upper_value': upper_value})
        titles = ('Original', f'Contrast stretch ({low:g}-{high:g}%)', 'Contrast + bilateral filter')
        review_rows.append(review_row(path.stem, variants, titles))
    for index in range(math.ceil(len(review_rows) / 6)):
        page = np.vstack(review_rows[index * 6:(index + 1) * 6])
        save_image(review_folder / f'comparison_{index + 1:02d}.jpg', page)
    for name, rows in [('image_manifest.csv', records), ('image_statistics.csv', image_stats)]:
        with (args.output / name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    summary = {'purpose': 'development_preprocessing_only', 'input_images': len(files),
               'variants': list(VARIANTS), 'exported_images': len(records),
               'review_sheets': math.ceil(len(review_rows) / 6),
               'native_dimensions_preserved': True, 'annotations_used': False,
               'accuracy_evaluated': False,
               'opencv_version': cv2.__version__, 'numpy_version': np.__version__,
               'notes': 'Candidate parameters, not validated as optimal. Review sheets must not be sent to the model.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Prepared: {args.output.resolve()}')


if __name__ == '__main__':
    main()
