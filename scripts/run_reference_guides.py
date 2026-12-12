"""Matched unmarked/boxed reference experiment; query images never annotated.

Both conditions use equal-size, identically enlarged reference canvases and the
same prompt, legends, whole-image labels and query photograph. Only reference
rectangle pixels differ. All 24 answers are newly requested.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import run_auxiliary_check as auxiliary
import run_fewshot_check as few
import run_development as engine
import run_gemini_pilot as api

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=auxiliary.SAMPLES
VARIANTS=('unmarked_references','boxed_references')
COLORS={'pore':(30,70,220),'deposit':(0,170,190),
        'discontinuity':(210,130,0),'stain':(180,50,170)}
GUIDANCE=('Four labelled development reference photographs follow, then a single QUERY PHOTOGRAPH. '
          'References use identical presentation canvases with a color legend. '
          'The legend is ONLY a color key, not a list of defects present. '
          'Whole-reference boolean labels specify which classes are annotated in each reference. '
          'When colored rectangles are present, they locate dataset-labelled regions of that reference only. '
          'Their colors match the legend. Rectangles are approximate regions, may overlap and may include surrounding normal material. '
          'Learn the underlying surface appearance from inside those reference regions, not the artificial border colors. '
          'An unmarked reference can still contain the classes stated in its boolean labels. '
          'The QUERY PHOTOGRAPH has no annotation rectangles or legend and may contain any combination of the four classes. '
          'Classify ONLY that query using its natural surface appearance. '
          'Do not expect colored rectangles in the query and do not copy a reference answer automatically. '
          'Return ONLY the four boolean JSON fields for the query, with no explanations.')


def settings():
    c=json.loads((ROOT/'configs/reference_guides_v1.json').read_bytes())
    if c!={'version':'reference-guides-v1','reference_scale':4,'canvas_width':960,
           'canvas_height':380,'photo_top':64,'box_thickness':2,'legend_top':285,
           'query_condition':'illumination_clahe'}:
        raise ValueError('Settings changed: create a new versioned experiment')
    return c


def frame(reference, annotation, c):
    image=cv2.imdecode(np.frombuffer(reference['bytes'],np.uint8),cv2.IMREAD_GRAYSCALE)
    if image is None:raise ValueError('Cannot decode reference photograph')
    h,w=image.shape;factor=c['reference_scale']
    shown=cv2.cvtColor(cv2.resize(image,(w*factor,h*factor),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
    x=(c['canvas_width']-shown.shape[1])//2;y=c['photo_top']
    if x<10 or y+shown.shape[0]>=c['legend_top']-15:raise ValueError('Reference does not fit the fixed canvas')
    canvas=np.full((c['canvas_height'],c['canvas_width'],3),247,np.uint8)
    cv2.putText(canvas,'Reference photograph',(22,30),0,.7,(30,30,30),1,cv2.LINE_AA)
    canvas[y:y+shown.shape[0],x:x+shown.shape[1]]=shown
    for i,(label,color) in enumerate(COLORS.items()):
        left=22+i*232;top=c['legend_top']
        cv2.rectangle(canvas,(left,top),(left+22,top+16),color,-1)
        cv2.putText(canvas,label,(left+30,top+15),0,.55,(30,30,30),1,cv2.LINE_AA)
    cv2.putText(canvas,'Color key only. If present, rectangles label regions of THIS REFERENCE.',(22,335),0,.5,(40,40,40),1,cv2.LINE_AA)
    cv2.putText(canvas,'Whole-reference boolean labels describe class presence. Regions are approximate.',(22,360),0,.48,(40,40,40),1,cv2.LINE_AA)
    marked=canvas.copy();roi=marked[y:y+shown.shape[0],x:x+shown.shape[1]]
    shapes=annotation['shapes']
    if {r['label'] for r in shapes}!={k for k,v in reference['labels'].items() if v}:
        raise ValueError('Region classes disagree with whole-reference labels')
    for shape in shapes:
        points=np.asarray(shape['points'],dtype=float)
        if shape.get('shape_type')!='rectangle' or shape['label'] not in COLORS or points.shape!=(2,2) or not np.isfinite(points).all():
            raise ValueError('Unsupported reference rectangle')
        if (points[:,0]<0).any() or (points[:,0]>=w).any() or (points[:,1]<0).any() or (points[:,1]>=h).any():
            raise ValueError('Reference box outside decoded image; no automatic correction')
        lower=np.minimum(points[0],points[1]);upper=np.maximum(points[0],points[1])
        if (upper<=lower).any():raise ValueError('Empty reference rectangle')
        cv2.rectangle(roi,tuple(np.rint(lower*factor).astype(int)),tuple(np.rint(upper*factor).astype(int)),
                      COLORS[shape['label']],c['box_thickness'],cv2.LINE_8)
    return {'unmarked_references':canvas,'boxed_references':marked}, {'x':x,'y':y,'width':shown.shape[1],'height':shown.shape[0]}


def make_payload(refs, query, variant, encoded):
    parts=[{'text':api.PROMPT+'\n\n'+GUIDANCE}]
    for i,ref in enumerate(refs,1):
        parts.extend([{'text':f'Reference {i}:'},auxiliary.image_part(encoded[(ref['sample_id'],variant)]),
                      {'text':'Reference labels: '+json.dumps(ref['labels'])}])
    parts.extend([{'text':'QUERY PHOTOGRAPH:'},auxiliary.image_part(query),
                  {'text':'Return the four boolean fields for the single query weld only.'}])
    return {'contents':[{'role':'user','parts':parts}],'generationConfig':api.GENERATION}


def prepare(args,write=False):
    c=settings()
    photos,refs,metadata=auxiliary.source_context(args)
    truth=few.read_truth(ROOT/'outputs/development/private_manifest.csv')
    exports=[];encoded={};ref_metadata=[];review_rows=[]
    for ref in refs:
        path=args.data/Path(truth[ref['sample_id']]['source_image']).with_suffix('.json')
        annotation_bytes=path.read_bytes()
        if api.digest(annotation_bytes)!=ref['annotation_sha256']:raise ValueError('Reference annotations changed')
        annotation=json.loads(annotation_bytes)
        canvases,photo_bounds=frame(ref,annotation,c)
        guide_hashes={}
        for variant,image in canvases.items():
            data=auxiliary.prep.encode(image);encoded[(ref['sample_id'],variant)]=data;guide_hashes[variant]=api.digest(data)
            exports.append((Path('references')/variant/f'{ref["sample_id"]}.png',data))
        ref_metadata.append({**{k:v for k,v in ref.items() if k!='bytes'},'guide_sha256':guide_hashes,
                             'annotation_count':len(annotation['shapes']),'photo_bounds':photo_bounds})
        row=np.hstack([canvases[v] for v in VARIANTS]);review_rows.append(row)
    review=np.vstack(review_rows)
    exports.append((Path('review/references.jpg'),auxiliary.prep.encode(review,'.jpg')))
    html=('<!doctype html><html lang="en"><meta charset="utf-8"><title>Reference guide review</title>'
          '<style>body{font:16px system-ui;max-width:1920px;margin:24px auto;padding:16px}img{max-width:100%}</style>'
          '<h1>Matched reference canvases</h1><p>Left: unmarked. Right: reference regions marked. '
          'Both use the same enlargement, canvas, legend and whole-image labels. Queries are never annotated.</p>'
          '<img src="references.jpg" alt="Four matched reference examples"><h2>Unlabelled query photographs</h2>'
          +''.join(f'<p>{s}</p><img src="../queries/{s}.png" alt="Unlabelled query {s}">' for s in SAMPLES)+'</html>')
    exports.append((Path('review/index.html'),html.encode()))
    common_prompt=api.PROMPT+'\n\n'+GUIDANCE
    condition_contexts={v:api.digest(json.dumps({'prompt':common_prompt,'generation_config':api.GENERATION,
        'references':[{'labels':r['labels'],'sha256':r['guide_sha256'][v]} for r in ref_metadata]},sort_keys=True).encode()) for v in VARIANTS}
    tasks=[]
    for sample in SAMPLES:
        photo=photos[sample];exports.append((Path('queries')/f'{sample}.png',photo))
        for variant in VARIANTS:
            data=json.dumps(make_payload(refs,photo,variant,encoded)).encode()
            if json.dumps(json.loads(data)).encode()!=data:raise ValueError('Request serialization differs')
            relative=Path('requests')/f'{sample}.{variant}.json';exports.append((relative,data))
            tasks.append({'sample_id':sample,'variant':variant,'sha256':api.digest(data),
                          'context_sha256':condition_contexts[variant],'primary_photo_sha256':api.digest(photo),
                          'reference_image_sha256':[r['guide_sha256'][variant] for r in ref_metadata],
                          'relative_path':relative.as_posix()})
    manifest={'purpose':'reference_region_guide_development_inputs','phase':'development','settings':c,
              'samples':list(SAMPLES),'variants':list(VARIANTS),'model_requested':'gemini-3.5-flash-lite',
              'prompt':common_prompt,'generation_config':api.GENERATION,'reference_guides':ref_metadata,
              'condition_context_sha256':condition_contexts,'query_labels_supplied':False,
              'query_region_annotations_supplied':False,'reference_region_annotations_supplied_in':'boxed_references',
              'input_hash_scope':'serialized_api_request_json','new_matched_control_required':True,
              'images':tasks,'source_metadata':metadata,'opencv_version':cv2.__version__,'numpy_version':np.__version__,
              'files':[{'relative_path':p.as_posix(),'sha256':api.digest(data)} for p,data in exports]}
    path=args.inputs/'preparation_manifest.json'
    if args.inputs.exists():
        if not path.is_file() or json.loads(path.read_bytes())!=manifest:raise ValueError('Existing inputs differ; use a new versioned folder')
        for relative,data in exports:
            if (args.inputs/relative).read_bytes()!=data:raise ValueError(f'Prepared file changed: {relative}')
        print('VERIFIED: eight matched reference canvases, twelve unchanged queries, 24 sealed requests. No API calls.',flush=True)
    elif write:
        args.inputs.mkdir(parents=True)
        for relative,data in exports:
            target=args.inputs/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print('PREPARED: matched reference canvases, unlabelled queries and 24 sealed requests. No API calls.',flush=True)
    else:raise FileNotFoundError('Run with --prepare-only first')
    return manifest


def plan(args,manifest):
    tasks=[{**{k:v for k,v in r.items() if k!='relative_path'},'path':args.inputs/r['relative_path']} for r in manifest['images']]
    identity={'purpose':'paired_reference_region_guide_development','phase':'development',
              'model_requested':manifest['model_requested'],'prompt':manifest['prompt'],
              'prompt_sha256':api.digest(manifest['prompt'].encode()),'generation_config':api.GENERATION,
              'ground_truth_supplied':True,'ground_truth_scope':'reference_whole_labels_and_optional_reference_rectangles',
              'query_labels_supplied':False,'query_region_annotations_supplied':False,
              'condition_context_sha256':manifest['condition_context_sha256'],'reference_guides':manifest['reference_guides'],
              'input_hash_scope':'serialized_api_request_json','primary_photo_condition':'illumination_clahe',
              'new_matched_control_required':True,
              'private_manifest_sha256':manifest['source_metadata']['private_manifest_sha256'],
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
    parser.add_argument('--inputs',type=Path,default=ROOT/'outputs/reference-guide-inputs-v1')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/gemini-3.5-reference-guides-v1')
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.prepare_only and args.dry_run:raise ValueError('Choose preparation or dry run')
    if args.output.resolve() in {p.resolve() for p in (args.inputs,args.baseline,args.pilot,args.zero_shot)}:
        raise ValueError('Keep prediction outputs separate from previous runs and inputs')
    if args.inputs.resolve() in {p.resolve() for p in (args.output,args.baseline,args.pilot,args.zero_shot)}:
        raise ValueError('Use a separate input folder')
    manifest=prepare(args,write=args.prepare_only)
    if args.prepare_only:
        print(f'Review: {(args.inputs/"review/index.html").resolve()}');return 0
    tasks,identity,cache,reusable=plan(args,manifest)
    engine.plan=lambda _:(tasks,identity,cache,reusable)
    allowed={t['sha256'] for t in tasks}
    def load_payload(data):
        if api.digest(data) not in allowed:raise ValueError('Unknown sealed request')
        return json.loads(data)
    api.build_payload=load_payload
    print('Twelve development queries x unmarked/boxed references = 24 NEW tasks.',flush=True)
    print('Identical prompt, reference scale/canvases/legends, whole-image labels and unlabelled query pixels.',flush=True)
    sys.argv=[sys.argv[0],'--model',identity['model_requested'],'--seed-run',str(args.baseline),
              '--output',str(args.output),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    return engine.main()


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
