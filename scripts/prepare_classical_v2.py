"""Lecture-based classical preprocessing on the original 30 development images.

No annotation, label, API key or model is read. Photograph candidates preserve
native dimensions. Edge/threshold/morphology maps are diagnostics, not defects
or classification predictions. --verify checks an existing export without writes.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = tuple(f'dev_{i:03d}' for i in range(1, 31))
CANDIDATES = ('original', 'histogram_eq', 'clahe', 'median_clahe',
              'clahe_unsharp', 'illumination_clahe')
DIAGNOSTICS = ('sobel_magnitude', 'laplacian_magnitude', 'canny_edges',
               'otsu_dark_regions', 'otsu_inner_boundary')
TITLES = {
    'original': 'Original', 'histogram_eq': 'Global histogram equalization',
    'clahe': 'CLAHE: local contrast', 'median_clahe': 'Median 3x3 -> CLAHE',
    'clahe_unsharp': 'CLAHE -> mild unsharp masking',
    'illumination_clahe': 'Background subtraction -> CLAHE',
    'sobel_magnitude': 'Sobel gradient magnitude',
    'laplacian_magnitude': 'Absolute Laplacian response',
    'canny_edges': 'Canny edges', 'otsu_dark_regions': 'Otsu: dark regions (white)',
    'otsu_inner_boundary': 'Morphological inner boundary of Otsu mask'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_image(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f'Expected native uint8 grayscale PNG: {path}')
    return image


def encode(image, extension='.png'):
    ok, data = cv2.imencode(extension, image)
    if not ok:
        raise OSError('Image encoding failed')
    return data.tobytes()


def load_config(path):
    config = json.loads(path.read_text(encoding='utf-8'))
    if config['version'] != 'classical-v2-development':
        raise ValueError('Unsupported configuration version')
    c, m, u, b, d = (config[k] for k in ('clahe', 'median', 'unsharp', 'illumination', 'diagnostics'))
    if not (0 < c['clip_limit'] <= 10 and len(c['tile_grid']) == 2
            and all(type(v) is int and 1 <= v <= 16 for v in c['tile_grid'])):
        raise ValueError('Invalid CLAHE settings')
    if any(type(v) is not int or v < 3 or v > 7 or v % 2 != 1
           for v in (m['kernel'], u['gaussian_kernel'], d['gaussian_kernel'], d['boundary_kernel'])):
        raise ValueError('Expected small odd kernels between 3 and 7')
    if not (0 < u['sigma'] <= 3 and 0 < u['amount'] <= 2
            and 0 < b['sigma_height_fraction'] <= 1 and 0 < b['minimum_sigma'] <= 20
            and 0 <= b['offset'] <= 255 and 0 < d['gaussian_sigma'] <= 3
            and 0 <= d['canny_low'] < d['canny_high'] <= 255
            and 90 <= d['response_display_percentile'] <= 100):
        raise ValueError('Invalid filter settings')
    return config


def to_uint8(image):
    # Clip in floating point, then round. Never allow uint8 subtraction wrap.
    return np.rint(np.clip(image, 0, 255)).astype(np.uint8)


def display_response(response, percentile):
    high = float(np.percentile(response, percentile))
    if high <= 0:
        return np.zeros(response.shape, np.uint8)
    return to_uint8(response * (255.0 / high))


def transform(original, config):
    c, m, u, b, d = (config[k] for k in ('clahe', 'median', 'unsharp', 'illumination', 'diagnostics'))
    clahe = cv2.createCLAHE(clipLimit=c['clip_limit'], tileGridSize=tuple(c['tile_grid']))
    enhanced = clahe.apply(original)
    median = cv2.medianBlur(original, m['kernel'])
    blurred = cv2.GaussianBlur(enhanced.astype(np.float32),
                               (u['gaussian_kernel'],) * 2, u['sigma'],
                               borderType=cv2.BORDER_REFLECT_101)
    sharp_float = enhanced.astype(np.float32) + u['amount'] * (enhanced - blurred)
    sigma = max(b['minimum_sigma'], original.shape[0] * b['sigma_height_fraction'])
    background = cv2.GaussianBlur(original.astype(np.float32), (0, 0), sigma,
                                 borderType=cv2.BORDER_REFLECT_101)
    corrected_float = original.astype(np.float32) - background + b['offset']
    corrected = to_uint8(corrected_float)
    candidates = {
        'original': original.copy(), 'histogram_eq': cv2.equalizeHist(original),
        'clahe': enhanced, 'median_clahe': clahe.apply(median),
        'clahe_unsharp': to_uint8(sharp_float),
        'illumination_clahe': clahe.apply(corrected)}
    smooth = cv2.GaussianBlur(enhanced, (d['gaussian_kernel'],) * 2,
                              d['gaussian_sigma'], borderType=cv2.BORDER_REFLECT_101)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    magnitude = np.sqrt(gx * gx + gy * gy)
    # ksize=1 uses the four-neighbour Laplacian shown in lecture page 15.
    laplacian = np.abs(cv2.Laplacian(smooth, cv2.CV_32F, ksize=1,
                                    borderType=cv2.BORDER_REFLECT_101))
    threshold, mask = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (d['boundary_kernel'],) * 2)
    eroded = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    diagnostics = {
        'sobel_magnitude': display_response(magnitude, d['response_display_percentile']),
        'laplacian_magnitude': display_response(laplacian, d['response_display_percentile']),
        'canny_edges': cv2.Canny(smooth, d['canny_low'], d['canny_high'],
                                apertureSize=3, L2gradient=True),
        'otsu_dark_regions': mask,
        'otsu_inner_boundary': cv2.subtract(mask, eroded)}
    details = {'illumination_sigma': sigma, 'otsu_threshold_on_clahe': float(threshold),
               'unsharp_preclip_percent': float(100 * np.mean((sharp_float < 0) | (sharp_float > 255))),
               'background_correction_preclip_percent': float(100 * np.mean((corrected_float < 0) | (corrected_float > 255)))}
    return candidates, diagnostics, details


def review_sheet(sample, original, images, keys, title, footer):
    # Same integer display magnification for every panel. Only the sheet is enlarged.
    width, height = 1280, 830
    sheet = np.full((height, width, 3), 247, np.uint8)
    cv2.putText(sheet, f'{sample} | {title}', (22, 30), cv2.FONT_HERSHEY_SIMPLEX,
                .72, (25, 25, 25), 1, cv2.LINE_AA)
    h, w = original.shape
    factor = max(1, min(590 // w, 185 // h))
    for i, key in enumerate(keys):
        x, y = (i % 2) * 640 + 20, (i // 2) * 245 + 53
        cv2.putText(sheet, TITLES[key], (x, y + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    .51, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(sheet, f'{w}x{h} native | review display {factor}x', (x, y + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, (80, 80, 80), 1, cv2.LINE_AA)
        shown = cv2.resize(images[key], (w * factor, h * factor), interpolation=cv2.INTER_NEAREST)
        left, top = x + (600 - shown.shape[1]) // 2, y + 48 + (185 - shown.shape[0]) // 2
        sheet[top:top + shown.shape[0], left:left + shown.shape[1]] = cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)
    cv2.putText(sheet, footer, (22, 815), cv2.FONT_HERSHEY_SIMPLEX, .43,
                (50, 50, 150), 1, cv2.LINE_AA)
    return sheet


def make_index():
    rows = []
    for sample in SAMPLES:
        rows.append(f'<section id="{sample}"><h2>{sample}</h2>'
                    f'<img src="{sample}_candidates.jpg" alt="Six preprocessing candidates for {sample}">'
                    f'<details><summary>Show edge, threshold and morphology diagnostics</summary>'
                    f'<img src="{sample}_diagnostics.jpg" alt="Diagnostic maps for {sample}"></details></section>')
    links = ' '.join(f'<a href="#{s}">{s}</a>' for s in SAMPLES)
    return ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Classical processing development review</title><style>'
            'body{font:16px system-ui;margin:24px auto;max-width:1300px;padding:0 16px;color:#20252d;background:#f1f3f6}'
            'nav{display:flex;gap:8px;flex-wrap:wrap}a{color:#174db6}section{background:white;padding:12px;margin:24px 0;border-radius:8px}'
            'img{width:100%;height:auto}summary{cursor:pointer;padding:12px;font-weight:600}'
            '.notice{padding:16px;background:#fff0ce;border-left:4px solid #ae6900}</style>'
            '<h1>Classical processing: development review</h1>'
            '<p class="notice">Human review only. Native model-input PNG files are stored separately. '
            'No API requests have been made. Brighter images, sharper edges and binary masks are not proof '
            'of higher classification accuracy. White mask pixels are not ground-truth defects.</p>'
            '<p>All 30 original development samples; no new test images or annotations were used. '
            'The same nearest-neighbour magnification is used in every panel of a sample.</p>'
            f'<nav>{links}</nav>{"".join(rows)}</html>')


def verify(input_folder, output, config):
    manifest = json.loads((output / 'preparation_manifest.json').read_bytes())
    if manifest['config'] != config or manifest['samples'] != list(SAMPLES):
        raise ValueError('Existing preparation has different settings or samples')
    if manifest['candidates'] != list(CANDIDATES) or manifest['diagnostics'] != list(DIAGNOSTICS):
        raise ValueError('Unexpected preparation methods')
    for source in manifest['sources']:
        path = input_folder / f'{source["sample_id"]}.png'
        if digest(path.read_bytes()) != source['sha256']:
            raise ValueError('A source development image changed')
    expected = {(s, 'variants', k) for s in SAMPLES for k in CANDIDATES}
    expected |= {(s, 'diagnostics', k) for s in SAMPLES for k in DIAGNOSTICS}
    actual = set()
    for record in manifest['images']:
        pair = record['sample_id'], record['role'], record['variant']
        if pair not in expected or pair in actual:
            raise ValueError('Unexpected or duplicated image in preparation')
        actual.add(pair)
        relative = Path(record['role']) / record['variant'] / f'{record["sample_id"]}.png'
        if record['relative_path'] != relative.as_posix():
            raise ValueError('Unexpected prepared image path')
        path = output / relative
        image = load_image(path)
        if digest(path.read_bytes()) != record['sha256'] or image.shape != (record['height'], record['width']):
            raise ValueError(f'Prepared image changed: {path}')
    if actual != expected:
        raise ValueError('Incomplete preparation')
    print(f'VERIFIED: {len(SAMPLES)} development sources and {len(expected)} native PNG exports. No API calls.')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'outputs/development/images')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/classical-v2')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/classical_v2.json')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    if {p.stem for p in args.input.glob('*.png')} != set(SAMPLES):
        raise ValueError('Use exactly the original 30 development images, dev_001 through dev_030')
    if args.verify:
        verify(args.input, args.output, config)
        return 0
    # Never replace old experiments or put new artifacts within source images.
    source_path, output_path = args.input.resolve(), args.output.resolve()
    if source_path == output_path or source_path in output_path.parents or output_path in source_path.parents:
        raise ValueError('Use separate source and output directories')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Output is not empty. Use --verify or a new versioned output directory.')
    sources = [(args.input / f'{sample}.png', load_image(args.input / f'{sample}.png')) for sample in SAMPLES]
    if any(image.shape[1] > 590 or image.shape[0] > 185 or min(image.shape) < 8 for _, image in sources):
        raise ValueError('This review supports the original small development crops only')
    args.output.mkdir(parents=True, exist_ok=True)
    review = args.output / 'review'
    review.mkdir()
    records, statistics, source_records = [], [], []
    for path, original in sources:
        candidates, diagnostics, details = transform(original, config)
        source_records.append({'sample_id': path.stem, 'sha256': digest(path.read_bytes())})
        for role, images in (('variants', candidates), ('diagnostics', diagnostics)):
            for variant, image in images.items():
                if image.shape != original.shape or image.dtype != np.uint8:
                    raise ValueError('Processing changed native dimensions or type')
                relative = Path(role) / variant / path.name
                target = args.output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                data = encode(image)
                target.write_bytes(data)
                records.append({'sample_id': path.stem, 'role': role, 'variant': variant,
                                'relative_path': relative.as_posix(), 'sha256': digest(data),
                                'width': image.shape[1], 'height': image.shape[0]})
                if role == 'variants':
                    statistics.append({'sample_id': path.stem, 'variant': variant,
                                       'intensity_std': float(image.std()),
                                       'mean_absolute_change': float(np.abs(image.astype(float) - original).mean()),
                                       'endpoint_percent': float(100 * np.mean((image == 0) | (image == 255))),
                                       **details})
        photograph_sheet = review_sheet(path.stem, original, candidates, CANDIDATES,
                                         'Six classical preprocessing candidates',
                                         'Human review only. Native-size exports are separate. No accuracy claim.')
        diagnostic_images = {'original': original, **diagnostics}
        diagnostic_sheet = review_sheet(path.stem, original, diagnostic_images, ('original', *DIAGNOSTICS),
                                        'Diagnostic maps; NOT defect predictions',
                                        'White mask pixels/edges are not defect labels. Do not send this sheet to the model.')
        (review / f'{path.stem}_candidates.jpg').write_bytes(encode(photograph_sheet, '.jpg'))
        (review / f'{path.stem}_diagnostics.jpg').write_bytes(encode(diagnostic_sheet, '.jpg'))
    (review / 'index.html').write_text(make_index(), encoding='utf-8')
    with (args.output / 'image_statistics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(statistics[0]))
        writer.writeheader()
        writer.writerows(statistics)
    manifest = {'purpose': 'lecture_based_classical_development', 'phase': 'development',
                'config': config, 'samples': list(SAMPLES), 'sources': source_records,
                'candidates': list(CANDIDATES), 'diagnostics': list(DIAGNOSTICS), 'images': records,
                'annotations_used': False, 'native_dimensions_preserved': True,
                'opencv_version': cv2.__version__, 'numpy_version': np.__version__,
                'script_sha256': digest(Path(__file__).read_bytes()),
                'accuracy_evaluated': False, 'api_requests': 0}
    (args.output / 'preparation_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    summary = {'development_images': len(SAMPLES), 'photograph_variants': len(CANDIDATES),
               'photograph_exports': len(SAMPLES) * len(CANDIDATES),
               'diagnostic_maps': len(SAMPLES) * len(DIAGNOSTICS),
               'annotations_used': False, 'api_requests': 0, 'accuracy_evaluated': False}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    verify(args.input, args.output, config)
    print(json.dumps(summary, indent=2))
    print(f'Review: {(review / "index.html").resolve()}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
