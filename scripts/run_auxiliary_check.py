"""Paired photo versus auxiliary-view diagnostic, all 36 answers newly requested.

--prepare-only builds native maps, human reviews and sealed API request JSON.
--dry-run verifies preparation and resume without a key or network requests.
The common multi-view instruction is identical in all three conditions.
"""
import argparse
import base64
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import prepare_classical_v2 as prep
import prepare_filter_chains as chains
import run_fewshot_check as few
import run_fewshot_development as expanded
import run_development as engine
import run_gemini_pilot as api

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ('dev_001', 'dev_004', 'dev_006', 'dev_008', 'dev_009', 'dev_012',
           'dev_013', 'dev_020', 'dev_026', 'dev_027', 'dev_029', 'dev_030')
VARIANTS = ('photo_only', 'photo_canny', 'photo_regions')
GUIDANCE = ('Four labelled development reference photographs follow. Their labels describe each entire reference photograph. '
            'Then one QUERY PHOTOGRAPH and optionally auxiliary views of that SAME query are provided. '
            'Classify only that one query weld. References are separate specimens; auxiliary views are not additional specimens. '
            'The query photograph is the primary evidence for tone and texture. '
            'A Canny map shows intensity boundaries. An inverse Otsu mask shows relatively dark regions in white; '
            'its morphological inner-boundary map shows their outlines. '
            'These maps are automatically computed, NOT ground-truth defects or class labels. '
            'Normal weld outlines, regular ripples, shadows and reflections also appear in them. '
            'Do not infer a defect merely because an edge or white region exists. '
            'If maps are present, use them only as supplementary shape information alongside the photograph. '
            'Apply the same four class definitions in every condition. '
            'Return ONLY the four boolean JSON fields for the query weld, with no explanation.')


def settings():
    c = json.loads((ROOT / 'configs/auxiliary_views_v1.json').read_bytes())
    if c != {'version': 'auxiliary-views-v1', 'photo_condition': 'illumination_clahe',
             'gaussian_kernel': 3, 'gaussian_sigma': 0.6, 'canny_low': 40, 'canny_high': 100,
             'canny_l2': True, 'boundary_kernel': 3,
             'otsu': 'inverse threshold on the processed photograph',
             'boundary': 'mask minus erosion, 3x3 cross, zero border'}:
        raise ValueError('Settings changed: create a new versioned experiment')
    return c


def maps(photo, c):
    smooth = cv2.GaussianBlur(photo, (c['gaussian_kernel'],)*2, c['gaussian_sigma'],
                              borderType=cv2.BORDER_REFLECT_101)
    edge = cv2.Canny(smooth, c['canny_low'], c['canny_high'], apertureSize=3, L2gradient=c['canny_l2'])
    threshold, mask = cv2.threshold(photo, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (c['boundary_kernel'],)*2)
    boundary = cv2.subtract(mask, cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0))
    return {'canny': edge, 'otsu': mask, 'boundary': boundary}, float(threshold)


def source_context(args):
    validation_args = argparse.Namespace(seed_run=args.pilot, output=args.output, model='gemini-3.5-flash-lite')
    _, context, _, _, references = expanded.plan(validation_args, args.zero_shot, args.data, check_output=False)
    classical = ROOT / 'outputs/classical-v2'
    old = prep.verify(ROOT / 'outputs/development/images', classical,
                      prep.load_config(ROOT / 'configs/classical_v2.json'))
    chain_manifest = chains.prepare(ROOT / 'outputs/filter-chains-v1', write=False)
    old_index = {(r['sample_id'], r['variant']): r for r in old['images'] if r['role'] == 'variants'}
    chain_index = {(r['sample_id'], r['variant']): r for r in chain_manifest['images']}
    source_bytes = (args.baseline / 'run_config.json').read_bytes()
    saved = json.loads(source_bytes)
    if saved.get('purpose') != '26_query_fixed_reference_illumination_development' or saved.get('phase') != 'development':
        raise ValueError('Use the completed four-condition 26-query development run')
    for field in ('model_requested', 'prompt', 'prompt_sha256', 'generation_config', 'reference_images',
                  'context_sha256', 'ground_truth_supplied', 'ground_truth_scope',
                  'query_labels_supplied', 'private_manifest_sha256'):
        if saved.get(field) != context[field]:
            raise ValueError(f'Baseline reference protocol differs: {field}')
    expected = []
    for sample in expanded.QUERIES:
        for variant in ('original', 'clahe', 'bilateral_clahe', 'illumination_clahe'):
            row = chain_index[(sample, variant)] if variant == 'bilateral_clahe' else old_index[(sample, variant)]
            expected.append({'sample_id': sample, 'variant': variant, 'sha256': row['sha256'],
                             'context_sha256': context['context_sha256']})
    if saved.get('images') != expected:
        raise ValueError('Completed baseline query identities differ')
    records = engine.load_records(args.baseline, expected, context['model_requested'])
    if len(records) != 104 or any(r['status'] != 'ok' for _, r in records.values()):
        raise ValueError('The four-condition baseline must have 104 successful answers')
    photos = {s: (classical / old_index[(s, 'illumination_clahe')]['relative_path']).read_bytes() for s in SAMPLES}
    metadata = {'source_config_sha256': api.digest(source_bytes),
                'private_manifest_sha256': context['private_manifest_sha256'],
                'reference_images': [{k: v for k, v in r.items() if k != 'bytes'} for r in references],
                'source_photo_records': [{'sample_id': s, 'record_sha256': api.digest(records[(s, 'illumination_clahe')][0])}
                                         for s in SAMPLES]}
    return photos, references, metadata


def image_part(data):
    return {'inlineData': {'mimeType': 'image/png', 'data': base64.b64encode(data).decode('ascii')}}


def payload(references, photo, auxiliary, variant):
    parts = [{'text': api.PROMPT + '\n\n' + GUIDANCE}]
    for i, ref in enumerate(references, 1):
        if api.digest(ref['bytes']) != ref['sha256']:
            raise ValueError('Reference changed')
        parts.extend([{'text': f'Reference {i}:'}, image_part(ref['bytes']),
                      {'text': 'Reference labels: ' + json.dumps(ref['labels'])}])
    parts.extend([{'text': 'QUERY PHOTOGRAPH:'}, image_part(photo)])
    if variant == 'photo_canny':
        parts.extend([{'text': 'AUXILIARY CANNY MAP of the same query:'}, image_part(auxiliary['canny'])])
    elif variant == 'photo_regions':
        parts.extend([{'text': 'AUXILIARY INVERSE OTSU MASK of the same query:'}, image_part(auxiliary['otsu']),
                      {'text': 'AUXILIARY MORPHOLOGICAL INNER BOUNDARY of that mask:'}, image_part(auxiliary['boundary'])])
    elif variant != 'photo_only':
        raise ValueError('Unknown condition')
    parts.append({'text': 'Return the four boolean fields for the single query weld only.'})
    return {'contents': [{'role': 'user', 'parts': parts}], 'generationConfig': api.GENERATION}


def review_sheet(sample, photo, auxiliary):
    canvas = np.full((570, 1280, 3), 247, np.uint8)
    cv2.putText(canvas, sample+' | One photograph and its automatic auxiliary maps', (20, 30), 0, .65, (30,30,30), 1, cv2.LINE_AA)
    h,w = photo.shape
    scale = max(1, min(590//w, 180//h))
    for i,(title,im) in enumerate([('Background + CLAHE photograph',photo), ('Canny boundaries',auxiliary['canny']),
                                   ('Inverse Otsu: dark regions in white',auxiliary['otsu']), ('Morphological inner boundary',auxiliary['boundary'])]):
        x,y = (i%2)*640+20, (i//2)*245+60
        cv2.putText(canvas,title,(x,y),0,.5,(30,30,30),1,cv2.LINE_AA)
        shown = cv2.resize(im,(w*scale,h*scale),interpolation=cv2.INTER_NEAREST)
        canvas[y+25:y+25+shown.shape[0],x:x+shown.shape[1]]=cv2.cvtColor(shown,cv2.COLOR_GRAY2BGR)
    cv2.putText(canvas,'Human review only. White pixels and edges are NOT defect labels. API images have no titles or overlays.',
                (20,555),0,.43,(40,40,140),1,cv2.LINE_AA)
    return canvas


def prepare(args, write=False):
    c = settings()
    photos, references, metadata = source_context(args)
    common_prompt = api.PROMPT + '\n\n' + GUIDANCE
    context_hash = api.digest(json.dumps({'prompt': common_prompt, 'generation_config': api.GENERATION,
                                         'references': metadata['reference_images']}, sort_keys=True).encode())
    exports, tasks, statistics = [], [], []
    for sample in SAMPLES:
        data = photos[sample]
        photo = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)
        if photo is None or photo.ndim != 2 or photo.dtype != np.uint8:
            raise ValueError('Expected native grayscale photograph')
        derived, threshold = maps(photo,c)
        auxiliary = {k: prep.encode(v) for k,v in derived.items()}
        for name, encoded in [('photo',data), *auxiliary.items()]:
            exports.append((Path('images')/name/f'{sample}.png',encoded))
        statistics.append({'sample_id':sample,'otsu_threshold':threshold,'width':photo.shape[1],'height':photo.shape[0]})
        for variant in VARIANTS:
            body = payload(references,data,auxiliary,variant)
            encoded = json.dumps(body).encode()
            # The engine parses and serializes this object in the same order.
            if json.dumps(json.loads(encoded)).encode() != encoded:
                raise ValueError('Noncanonical request serialization')
            relative = Path('requests')/f'{sample}.{variant}.json'
            exports.append((relative,encoded))
            used = [] if variant=='photo_only' else ['canny'] if variant=='photo_canny' else ['otsu','boundary']
            tasks.append({'sample_id':sample,'variant':variant,'sha256':api.digest(encoded),
                          'context_sha256':context_hash,'primary_photo_sha256':api.digest(data),
                          'auxiliary_sha256':{k:api.digest(auxiliary[k]) for k in used},
                          'relative_path':relative.as_posix()})
        exports.append((Path('review')/f'{sample}.jpg',prep.encode(review_sheet(sample,photo,derived),'.jpg')))
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Auxiliary view review</title>'
            '<style>body{font:16px system-ui;max-width:1280px;margin:24px auto;padding:16px}img{max-width:100%}</style>'
            '<h1>Photographs and automatic auxiliary views</h1><p>These maps are not ground-truth defects. No query annotations were used.</p>'
            + ''.join(f'<h2>{s}</h2><img src="{s}.jpg" alt="Auxiliary views {s}">' for s in SAMPLES)+'</html>')
    exports.append((Path('review/index.html'),html.encode()))
    manifest = {'purpose':'paired_auxiliary_view_development_inputs','phase':'development',
                'settings':c,'samples':list(SAMPLES),'variants':list(VARIANTS),
                'model_requested':'gemini-3.5-flash-lite','prompt':common_prompt,
                'generation_config':api.GENERATION,'context_sha256':context_hash,
                'query_annotations_used_for_maps':False,'query_labels_supplied':False,
                'reference_labels_supplied':True,'primary_photo_condition':'illumination_clahe',
                'input_hash_scope':'serialized_api_request_json','new_control_required':True,
                'statistics':statistics,'images':tasks,**metadata,
                'opencv_version':cv2.__version__,'numpy_version':np.__version__,
                'files':[{'relative_path':p.as_posix(),'sha256':api.digest(data)} for p,data in exports]}
    path = args.inputs/'preparation_manifest.json'
    if args.inputs.exists():
        if not path.is_file() or json.loads(path.read_bytes()) != manifest:
            raise ValueError('Auxiliary inputs differ: preserve them and use a new versioned folder')
        for relative,data in exports:
            if (args.inputs/relative).read_bytes() != data:
                raise ValueError(f'Prepared auxiliary input changed: {relative}')
        print('VERIFIED: 12 photographs, 36 native maps and 36 sealed request payloads. No API calls.',flush=True)
    elif write:
        args.inputs.mkdir(parents=True)
        for relative,data in exports:
            target=args.inputs/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print('PREPARED: 12 photographs, 36 native maps, 36 requests and human review sheets. No API calls.',flush=True)
    else:
        raise FileNotFoundError('Run this script with --prepare-only first')
    return manifest


def plan(args, manifest):
    tasks = [{**{k:v for k,v in r.items() if k!='relative_path'},'path':args.inputs/r['relative_path']} for r in manifest['images']]
    identity = {'purpose':'paired_photo_auxiliary_development_diagnostic','phase':'development',
                'model_requested':manifest['model_requested'],'prompt':manifest['prompt'],
                'prompt_sha256':api.digest(manifest['prompt'].encode()),'generation_config':api.GENERATION,
                'context_sha256':manifest['context_sha256'],'ground_truth_supplied':True,
                'ground_truth_scope':'reference_examples_only','query_labels_supplied':False,
                'input_hash_scope':'serialized_api_request_json','primary_photo_condition':'illumination_clahe',
                'reference_images':manifest['reference_images'],'new_control_required':True,
                'private_manifest_sha256':manifest['private_manifest_sha256'],
                'preparation_manifest_sha256':api.digest((args.inputs/'preparation_manifest.json').read_bytes()),
                'images':[{k:v for k,v in t.items() if k!='path'} for t in tasks]}
    if args.output.exists():
        saved=json.loads((args.output/'run_config.json').read_bytes())
        for k,v in identity.items():
            if saved.get(k)!=v:raise ValueError(f'Resume refused: different {k}')
    cache=engine.load_records(args.output,tasks,identity['model_requested'])
    reusable={k for k,(_,r) in cache.items() if r['status']=='ok'}
    return tasks,identity,cache,reusable


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=ROOT/'outputs/gemini-3.5-illumination-development-v1')
    parser.add_argument('--pilot',type=Path,default=ROOT/'outputs/gemini-3.5-fewshot-v1')
    parser.add_argument('--zero-shot',type=Path,default=ROOT/'outputs/gemini-3.5-classical-v2-pilot')
    parser.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--inputs',type=Path,default=ROOT/'outputs/auxiliary-inputs-v1')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/gemini-3.5-auxiliary-check-v1')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    protected=(args.baseline,args.pilot,args.zero_shot,args.inputs,ROOT/'outputs/classical-v2',ROOT/'outputs/filter-chains-v1')
    if args.output.resolve() in {p.resolve() for p in protected}:
        raise ValueError('Keep predictions separate from inputs and previous experiments')
    if args.inputs.resolve() in {p.resolve() for p in (args.baseline,args.pilot,args.zero_shot,args.output)}:
        raise ValueError('Use a separate versioned input folder')
    if args.prepare_only and args.dry_run:
        raise ValueError('Choose --prepare-only or --dry-run')
    manifest=prepare(args,write=args.prepare_only)
    if args.prepare_only:
        print(f'Review: {(args.inputs/"review/index.html").resolve()}');return 0
    tasks,identity,cache,reusable=plan(args,manifest)
    engine.plan=lambda _:(tasks,identity,cache,reusable)
    allowed={t['sha256'] for t in tasks}
    def load_payload(data):
        if api.digest(data) not in allowed:raise ValueError('Unknown request payload')
        return json.loads(data)
    api.build_payload=load_payload
    print('12 queries x photo only / photo+Canny / photo+Otsu+boundary = 36 NEW tasks.',flush=True)
    print('Identical common multi-view instruction; new photo-only control. Previous-protocol answers are not reused.',flush=True)
    sys.argv=[sys.argv[0],'--model',identity['model_requested'],'--seed-run',str(args.baseline),
              '--output',str(args.output),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    return engine.main()


if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,OSError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
