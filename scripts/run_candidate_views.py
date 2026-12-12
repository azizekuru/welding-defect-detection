"""Matched full photograph versus photograph plus automatic crop gallery.

Development only. --prepare-only and --dry-run never request a key or call APIs.
Candidate locations are recomputed without annotations before gallery creation.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import propose_regions as regions
import run_auxiliary_check as auxiliary
import run_development as engine
import run_gemini_pilot as api

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=auxiliary.SAMPLES
VARIANTS=('photo_only','photo_candidates')
GUIDANCE=('Four labelled reference photographs follow, then one QUERY PHOTOGRAPH. '
          'Reference boolean labels describe the entire reference, not the query. '
          'Optionally an AUTOMATIC CROP GALLERY of the SAME query follows. '
          'Its overview rectangles and numbered close-ups are selected automatically by image processing, '
          'NOT by human defect annotation. Numbers only link locations and close-ups; they are not class labels. '
          'Normal texture, weld ends, shadows and reflections may also be selected. '
          'A selected region does not prove a defect, and defects may exist outside the selected regions. '
          'Close-ups repeat existing pixels with nearest-neighbor enlargement; they add no new detail. '
          'Use the complete query photograph as primary evidence and any close-ups as supplementary views. '
          'Classify the whole query weld using the same four class definitions, including regions outside the crops. '
          'Return ONLY the four boolean JSON fields for that query, with no explanation.')
SETTINGS={'version':'candidate-views-v1','proposal_version':'region-proposals-v1',
          'photo_condition':'illumination_clahe','canvas_width':1200,'canvas_height':760,
          'overview_scale':4,'maximum_crop_scale':8,'interpolation':'nearest_neighbor',
          'maximum_candidates':6}


def gallery(photo, proposals):
    """Only photograph pixels and algorithmic crop coordinates enter this function."""
    h,w=photo.shape
    canvas=np.full((760,1200,3),247,np.uint8)
    color=(0,145,205)
    cv2.putText(canvas,'Automatic locations and close-ups (not defect labels)',(20,28),0,.7,(30,30,30),1,cv2.LINE_AA)
    scale=4
    if w*scale>1160 or h*scale>215:raise ValueError('Photograph exceeds fixed overview bounds')
    overview=cv2.cvtColor(cv2.resize(photo,(w*scale,h*scale),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
    for i,p in enumerate(proposals,1):
        x1,y1,x2,y2=p['crop_box']
        if not (0<=x1<x2<=w and 0<=y1<y2<=h):raise ValueError('Crop outside photograph')
        cv2.rectangle(overview,(x1*scale,y1*scale),(x2*scale-1,y2*scale-1),color,1)
        cv2.putText(overview,str(i),(x1*scale,min(y1*scale+14,h*scale-2)),0,.45,color,1,cv2.LINE_8)
        crop=photo[y1:y2,x1:x2]
        factor=min(8,360//crop.shape[1],175//crop.shape[0])
        if factor<1:raise ValueError('Crop exceeds fixed gallery cell')
        shown=cv2.cvtColor(cv2.resize(crop,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
        left=20+(i-1)%3*395;top=300+(i-1)//3*225
        cv2.putText(canvas,f'{i}: {factor}x repeated pixels',(left,top),0,.55,(30,30,30),1,cv2.LINE_AA)
        canvas[top+15:top+15+shown.shape[0],left:left+shown.shape[1]]=shown
    canvas[55:55+overview.shape[0],20:20+overview.shape[1]]=overview
    cv2.putText(canvas,'Full photograph remains available separately. Unselected areas can contain defects.',(20,745),0,.55,(30,30,30),1,cv2.LINE_AA)
    return canvas


def payload(refs,photo,view,variant):
    parts=[{'text':api.PROMPT+'\n\n'+GUIDANCE}]
    for i,ref in enumerate(refs,1):
        parts.extend([{'text':f'Reference {i}:'},auxiliary.image_part(ref['bytes']),
                      {'text':'Reference labels: '+json.dumps(ref['labels'])}])
    parts.extend([{'text':'QUERY PHOTOGRAPH:'},auxiliary.image_part(photo)])
    if variant=='photo_candidates':
        parts.extend([{'text':'AUTOMATIC CROP GALLERY of the same query:'},auxiliary.image_part(view)])
    parts.append({'text':'Return the four boolean fields for the complete query weld only.'})
    return {'contents':[{'role':'user','parts':parts}],'generationConfig':api.GENERATION}


def prepare(args,write=False):
    # Generation verification does not read CSV, annotation JSON or model responses.
    sealed=regions.generate(argparse.Namespace(input=ROOT/'outputs/development/images',
        processed=ROOT/'outputs/classical-v2/variants/illumination_clahe',
        config=ROOT/'configs/region_proposals_v1.json',output=args.proposals),write=False)
    if sealed['settings']['version']!='region-proposals-v1' or sealed['annotations_used'] or sealed['model_predictions_used']:
        raise ValueError('Use the annotation-blind V1 proposals')
    proposal_sha=api.digest((args.proposals/'proposal_manifest.json').read_bytes())
    photos,refs,metadata=auxiliary.source_context(args)
    index={r['sample_id']:r for r in sealed['images']}
    exports=[];tasks=[];crop_sources=[]
    context=api.digest(json.dumps({'prompt':api.PROMPT+'\n\n'+GUIDANCE,
        'generation_config':api.GENERATION,'references':metadata['reference_images'],
        'settings':SETTINGS,'proposal_manifest_sha256':proposal_sha},sort_keys=True).encode())
    for sample in SAMPLES:
        photo=photos[sample];row=index[sample]
        if api.digest(photo)!=row['processed_sha256']:raise ValueError('Query/proposal source mismatch')
        decoded=cv2.imdecode(np.frombuffer(photo,np.uint8),cv2.IMREAD_GRAYSCALE)
        if len(row['proposals'])>6:raise ValueError('Candidate count exceeds fixed budget')
        for p in row['proposals']:
            x1,y1,x2,y2=p['crop_box']
            stored=auxiliary.prep.load_image(args.proposals/p['processed_crop']['relative_path'])
            if not np.array_equal(stored,decoded[y1:y2,x1:x2]):raise ValueError('Stored crop pixels differ')
        view=auxiliary.prep.encode(gallery(decoded,row['proposals']))
        exports.extend([(Path('photos')/f'{sample}.png',photo),(Path('galleries')/f'{sample}.png',view)])
        crop_sources.append({'sample_id':sample,'processed_sha256':row['processed_sha256'],
                             'proposals':row['proposals'],'gallery_sha256':api.digest(view)})
        for variant in VARIANTS:
            data=json.dumps(payload(refs,photo,view,variant)).encode()
            relative=Path('requests')/f'{sample}.{variant}.json';exports.append((relative,data))
            tasks.append({'sample_id':sample,'variant':variant,'sha256':api.digest(data),
                          'context_sha256':context,'primary_photo_sha256':api.digest(photo),
                          'gallery_sha256':api.digest(view) if variant=='photo_candidates' else None,
                          'relative_path':relative.as_posix()})
    html=('<!doctype html><html lang="en"><meta charset="utf-8"><title>Automatic candidate views</title>'
          '<style>body{font:16px system-ui;max-width:1200px;margin:24px auto}img{max-width:100%}</style>'
          '<h1>Automatic query crops</h1><p>No human query annotations. Orange boxes are automatic proposals, '
          'including possible normal texture. The full processed photograph is sent in both conditions.</p>'
          +''.join(f'<h2>{s}</h2><img src="../photos/{s}.png"><br><img src="../galleries/{s}.png">' for s in SAMPLES)+'</html>')
    exports.append((Path('review/index.html'),html.encode()))
    manifest={'purpose':'automatic_candidate_view_development_inputs','phase':'development','settings':SETTINGS,
              'samples':list(SAMPLES),'variants':list(VARIANTS),'model_requested':'gemini-3.5-flash-lite',
              'prompt':api.PROMPT+'\n\n'+GUIDANCE,'generation_config':api.GENERATION,'context_sha256':context,
              'query_labels_supplied':False,'query_region_annotations_supplied':False,
              'proposal_manifest_sha256':proposal_sha,'crop_sources':crop_sources,'source_metadata':metadata,
              'input_hash_scope':'serialized_api_request_json','new_matched_control_required':True,
              'images':tasks,'opencv_version':cv2.__version__,'numpy_version':np.__version__,
              'files':[{'relative_path':p.as_posix(),'sha256':api.digest(data)} for p,data in exports]}
    path=args.inputs/'preparation_manifest.json'
    if args.inputs.exists():
        if not path.is_file() or json.loads(path.read_bytes())!=manifest:raise ValueError('Existing inputs differ; use a new versioned folder')
        for relative,data in exports:
            if (args.inputs/relative).read_bytes()!=data:raise ValueError(f'Prepared file changed: {relative}')
        print('VERIFIED: 12 unchanged photographs, automatic V1 galleries and 24 sealed requests. No API calls.',flush=True)
    elif write:
        args.inputs.mkdir(parents=True)
        for relative,data in exports:
            target=args.inputs/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print('PREPARED: 12 photographs, automatic V1 galleries and 24 sealed requests. No API calls.',flush=True)
    else:raise FileNotFoundError('Run with --prepare-only first')
    return manifest


def plan(args,manifest):
    tasks=[{**{k:v for k,v in r.items() if k!='relative_path'},'path':args.inputs/r['relative_path']} for r in manifest['images']]
    identity={'purpose':'paired_automatic_candidate_view_development','phase':'development',
              'model_requested':manifest['model_requested'],'prompt':manifest['prompt'],
              'prompt_sha256':api.digest(manifest['prompt'].encode()),'generation_config':api.GENERATION,
              'ground_truth_supplied':True,'ground_truth_scope':'reference_whole_image_labels_only',
              'query_labels_supplied':False,'query_region_annotations_supplied':False,
              'context_sha256':manifest['context_sha256'],'reference_images':manifest['source_metadata']['reference_images'],
              'proposal_manifest_sha256':manifest['proposal_manifest_sha256'],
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
    parser.add_argument('--proposals',type=Path,default=ROOT/'outputs/region-proposals-v1')
    parser.add_argument('--inputs',type=Path,default=ROOT/'outputs/candidate-view-inputs-v1')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/gemini-3.5-candidate-views-v1')
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.prepare_only and args.dry_run:raise ValueError('Choose preparation or dry run')
    paths=[args.inputs,args.output,args.baseline,args.pilot,args.zero_shot,args.proposals]
    if len({p.resolve() for p in paths})!=len(paths):raise ValueError('Use separate input, output and source folders')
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
    print('Twelve development queries x photo only / photo + automatic crops = 24 tasks.',flush=True)
    print('Fresh matched controls; same four references and full query photo. No query labels or human boxes.',flush=True)
    sys.argv=[sys.argv[0],'--model',identity['model_requested'],'--seed-run',str(args.baseline),
              '--output',str(args.output),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    return engine.main()


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
