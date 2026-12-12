"""Prepare two mild filter chains on 26 existing development queries, no API.

Reference images are excluded. Native model inputs and human review sheets are
separate. Existing exports are verified, never silently replaced.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import prepare_classical_v2 as p
from run_fewshot_check import REFERENCES

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = tuple(s for s in p.SAMPLES if s not in REFERENCES)
VARIANTS = ('original', 'clahe', 'bilateral_clahe', 'bilateral_clahe_unsharp')
TITLES = ('Original', 'CLAHE', 'Bilateral -> CLAHE', 'Bilateral -> CLAHE -> unsharp')


def settings():
    c = json.loads((ROOT / 'configs/filter_chains_v1.json').read_bytes())
    if c != {'version': 'bilateral-clahe-chains-v1',
             'bilateral': {'diameter': 3, 'sigma_color': 10.0, 'sigma_space': 1.0},
             'clahe': {'clip_limit': 2.0, 'tile_grid': [4, 2]},
             'unsharp': {'gaussian_kernel': 3, 'sigma': 0.8, 'amount': 0.5}}:
        raise ValueError('Settings changed: create an explicitly versioned experiment')
    return c


def transform(original, c):
    b, a, u = c['bilateral'], c['clahe'], c['unsharp']
    clean = cv2.bilateralFilter(original, b['diameter'], b['sigma_color'], b['sigma_space'],
                                borderType=cv2.BORDER_REFLECT_101)
    clahe = cv2.createCLAHE(a['clip_limit'], tuple(a['tile_grid']))
    enhanced = clahe.apply(clean)
    smooth = cv2.GaussianBlur(enhanced.astype(np.float32), (u['gaussian_kernel'],)*2,
                              u['sigma'], borderType=cv2.BORDER_REFLECT_101)
    sharp = enhanced.astype(np.float32) + u['amount'] * (enhanced.astype(np.float32)-smooth)
    return {'original': original.copy(), 'clahe': clahe.apply(original),
            'bilateral_clahe': enhanced, 'bilateral_clahe_unsharp': p.to_uint8(sharp)}


def sheet(sample, images):
    canvas = np.full((560, 1280, 3), 247, np.uint8)
    cv2.putText(canvas, sample+' | Native-size filter-chain candidates', (20, 28), 0, .65, (30,30,30), 1, cv2.LINE_AA)
    h,w = images['original'].shape
    scale = max(1, min(590//w, 175//h))
    for i,(variant,title) in enumerate(zip(VARIANTS,TITLES)):
        x,y = (i%2)*640+20,(i//2)*245+55
        cv2.putText(canvas,title,(x,y),0,.52,(30,30,30),1,cv2.LINE_AA)
        cv2.putText(canvas,f'{w}x{h} native | review {scale}x',(x,y+23),0,.4,(75,75,75),1,cv2.LINE_AA)
        shown=cv2.resize(images[variant],(w*scale,h*scale),interpolation=cv2.INTER_NEAREST)
        canvas[y+35:y+35+shown.shape[0],x:x+shown.shape[1]]=cv2.cvtColor(shown,cv2.COLOR_GRAY2BGR)
    cv2.putText(canvas,'Human review only. No accuracy claim. No new visual detail is generated.',(20,548),0,.45,(40,40,140),1,cv2.LINE_AA)
    return canvas


def prepare(output, write=False):
    c = settings()
    old_root = ROOT / 'outputs/classical-v2'
    old = json.loads((old_root / 'preparation_manifest.json').read_bytes())
    old_index = {(r['sample_id'], r['variant']): r for r in old['images'] if r['role']=='variants'}
    exports, rows, reviews = [], [], []
    for sample in SAMPLES:
        source = old_root / f'variants/original/{sample}.png'
        raw = source.read_bytes()
        if p.digest(raw) != old_index[(sample,'original')]['sha256']:
            raise ValueError('Development source differs from original preparation')
        original = p.load_image(source)
        images = transform(original,c)
        for variant,image in images.items():
            if image.shape != original.shape or image.dtype != np.uint8:
                raise ValueError('Dimensions or type changed')
            if variant in ('original','clahe'):
                old_path = old_root / old_index[(sample,variant)]['relative_path']
                data = old_path.read_bytes()
                if p.digest(data) != old_index[(sample,variant)]['sha256'] or not np.array_equal(p.load_image(old_path),image):
                    raise ValueError('Baseline processing differs')
            else:
                data = p.encode(image)
            relative = Path('variants') / variant / f'{sample}.png'
            exports.append((relative,data))
            rows.append({'sample_id':sample,'variant':variant,'sha256':p.digest(data),
                         'relative_path':relative.as_posix(),'width':image.shape[1],'height':image.shape[0]})
        if write:
            reviews.append((sample,p.encode(sheet(sample,images),'.jpg')))
    manifest = {'purpose':'development_filter_chain_preparation','phase':'development',
                'settings':c,'samples':list(SAMPLES),'references_excluded':list(REFERENCES),
                'images':rows,'annotations_used':False,'native_dimensions_preserved':True,
                'opencv_version':cv2.__version__,'numpy_version':np.__version__}
    path = output / 'preparation_manifest.json'
    if output.exists():
        if not path.is_file() or json.loads(path.read_bytes()) != manifest:
            raise ValueError('Existing chain preparation differs; choose a new versioned output')
        for relative,data in exports:
            if (output/relative).read_bytes() != data:
                raise ValueError('Prepared chain image changed')
        print('VERIFIED: 26 queries x 4 conditions; references excluded; no API calls.')
        return manifest
    if not write:
        raise FileNotFoundError('Run prepare_filter_chains.py first')
    output.mkdir(parents=True)
    for relative,data in exports:
        target=output/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    review=output/'review';review.mkdir()
    for sample,data in reviews:
        (review/f'{sample}.jpg').write_bytes(data)
    body=''.join(f'<h2>{s}</h2><img src="{s}.jpg" alt="Filter-chain comparison {s}">' for s in SAMPLES)
    (review/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Filter-chain review</title>'
        '<style>body{font:16px system-ui;max-width:1280px;margin:24px auto;padding:16px}img{max-width:100%}</style>'
        '<h1>Development filter-chain review</h1><p>Human review only; no model results yet. Native inputs are separate.</p>'+body+'</html>',encoding='utf-8')
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('PREPARED: 104 native PNGs and 26 review sheets. No API calls.')
    print(f'Review: {(review/"index.html").resolve()}')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/filter-chains-v1')
    args=parser.parse_args()
    prepare(args.output,write=True)


if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
