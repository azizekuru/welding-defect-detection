"""Fixed-reference patch atlas versus matched whole-reference control.

Only annotations of the four fixed references generate the atlas. Query images
remain unmarked. All 24 development answers are fresh; preparation is offline.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

import run_auxiliary_check as auxiliary
import run_development as engine
import run_gemini_pilot as api

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=auxiliary.SAMPLES
VARIANTS=('whole_references','patch_atlas')
SETTINGS={'version':'reference-atlas-v1','query_condition':'illumination_clahe',
          'columns':4,'rows':4,'cell_width':400,'cell_height':240,
          'canvas_width':1600,'canvas_height':1080,'context_padding':2,
          'maximum_scale':8,'interpolation':'nearest_neighbor',
          'selection':'all reference rectangles; class order, reference order, annotation order; negative whole reference last',
          'patch_processing':'original native grayscale pixels only'}
GUIDANCE=('Four labelled whole-reference photographs follow. Their boolean labels describe the entire reference photograph. '
          'Optionally a REFERENCE PATCH ATLAS follows, made only from these same reference photographs. '
          'Each labelled atlas patch shows a dataset-annotated region of its stated target class with a small context margin. '
          'A target label does not assert that all surrounding pixels are defective or that other classes are absent. '
          'Patches labelled stain, discontinuity or deposit are not certified normal regions or universal negative examples of pore. '
          'The no-annotation whole-reference tile means no dataset annotation among the four classes, not certified weld quality. '
          'The atlas uses repeated native pixels; it adds no new detail and no additional reference specimens. '
          'Learn the surface appearances, not the artificial tile layout or labels, and do not copy any reference answer automatically. '
          'The last QUERY PHOTOGRAPH is a different specimen, has no annotations and may contain any combination of the classes. '
          'Classify ONLY that whole query photograph using the same four definitions. '
          'Return ONLY the four boolean JSON fields for the query, without explanation.')


def atlas(references,annotations):
    """Pure reference-only renderer: no query, query label or prediction argument."""
    canvas=np.full((1080,1600,3),247,np.uint8)
    cv2.putText(canvas,'REFERENCE PATCH ATLAS - dataset target labels, not query answers',(20,30),0,.75,(25,25,25),1,cv2.LINE_AA)
    cv2.putText(canvas,'Same four reference specimens. Context can include other material. Repeated pixels add no detail.',(20,57),0,.58,(45,45,45),1,cv2.LINE_AA)
    decoded={};regions=[];negatives=[]
    for i,ref in enumerate(references,1):
        if api.digest(ref['bytes'])!=ref['sha256']:raise ValueError('Reference image hash mismatch')
        image=cv2.imdecode(np.frombuffer(ref['bytes'],np.uint8),cv2.IMREAD_GRAYSCALE)
        if image is None:raise ValueError('Cannot decode reference')
        decoded[ref['sample_id']]=image;h,w=image.shape
        shapes=annotations[ref['sample_id']]['shapes']
        if {sh['label'] for sh in shapes}!={k for k,v in ref['labels'].items() if v}:raise ValueError('Reference annotation labels mismatch')
        for j,sh in enumerate(shapes):
            pts=np.asarray(sh['points'],float)
            if sh.get('shape_type')!='rectangle' or sh['label'] not in api.CLASSES or pts.shape!=(2,2) or not np.isfinite(pts).all():
                raise ValueError('Unsupported reference rectangle')
            lo=pts.min(axis=0);hi=pts.max(axis=0)
            if (lo<0).any() or hi[0]>w or hi[1]>h or (hi<=lo).any():raise ValueError('Reference box outside decoded pixels')
            box=[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])]
            crop=[max(0,math.floor(lo[0])-2),max(0,math.floor(lo[1])-2),min(w,math.ceil(hi[0])+2),min(h,math.ceil(hi[1])+2)]
            regions.append({'reference_id':ref['sample_id'],'reference_number':i,'annotation_index':j,
                            'target':sh['label'],'annotation_box':box,'crop_box':crop})
        if not shapes:
            negatives.append({'reference_id':ref['sample_id'],'reference_number':i,'annotation_index':None,
                              'target':'no annotations','annotation_box':None,'crop_box':[0,0,w,h]})
    order={k:i for i,k in enumerate(api.CLASSES)}
    regions.sort(key=lambda r:(order[r['target']],r['reference_number'],r['annotation_index']))
    tiles=regions+negatives
    if len(tiles)!=16:raise ValueError('Expected all 15 fixed-reference rectangles and one annotation-negative whole reference')
    for i,t in enumerate(tiles):
        image=decoded[t['reference_id']];x1,y1,x2,y2=t['crop_box'];patch=image[y1:y2,x1:x2]
        factor=min(8,360//patch.shape[1],145//patch.shape[0])
        if factor<1:raise ValueError('Patch cannot fit fixed atlas tile')
        shown=cv2.resize(patch,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST)
        left=20+i%4*400;top=100+i//4*240
        cv2.putText(canvas,f'Ref {t["reference_number"]}: {t["target"]}',(left,top),0,.63,(20,20,20),1,cv2.LINE_AA)
        if t['annotation_box']:
            bx1,by1,bx2,by2=t['annotation_box']
            caption=f'Target {bx2-bx1:g}x{by2-by1:g} native px; context +2 px'
        else:caption='Whole reference; absence of dataset annotations'
        cv2.putText(canvas,caption,(left,top+24),0,.43,(45,45,45),1,cv2.LINE_AA)
        cv2.putText(canvas,f'Display {factor}x nearest-neighbor',(left,top+46),0,.43,(45,45,45),1,cv2.LINE_AA)
        canvas[top+60:top+60+shown.shape[0],left:left+shown.shape[1]]=cv2.cvtColor(shown,cv2.COLOR_GRAY2BGR)
        t.update({'display_scale':factor,'native_crop_sha256':api.digest(auxiliary.prep.encode(patch))})
    return auxiliary.prep.encode(canvas),tiles


def payload(references,photo,atlas_bytes,variant):
    parts=[{'text':api.PROMPT+'\n\n'+GUIDANCE}]
    for i,ref in enumerate(references,1):
        parts.extend([{'text':f'Reference {i}:'},auxiliary.image_part(ref['bytes']),
                      {'text':'Reference labels: '+json.dumps(ref['labels'])}])
    if variant=='patch_atlas':parts.extend([{'text':'REFERENCE PATCH ATLAS from the SAME four references:'},auxiliary.image_part(atlas_bytes)])
    parts.extend([{'text':'QUERY PHOTOGRAPH:'},auxiliary.image_part(photo),
                  {'text':'Return the four boolean fields for the single query weld only.'}])
    return {'contents':[{'role':'user','parts':parts}],'generationConfig':api.GENERATION}


def prepare(args,write=False):
    photos,refs,source_metadata=auxiliary.source_context(args)
    reference_truth=auxiliary.few.read_truth(ROOT/'outputs/development/private_manifest.csv')
    annotations={};annotation_hashes={}
    # Only the four validated fixed reference IDs determine which JSONs are opened here.
    for ref in refs:
        source=args.data/Path(reference_truth[ref['sample_id']]['source_image']).with_suffix('.json')
        raw=source.read_bytes()
        if api.digest(raw)!=ref['annotation_sha256']:raise ValueError('Reference annotations changed')
        annotations[ref['sample_id']]=json.loads(raw);annotation_hashes[ref['sample_id']]=api.digest(raw)
    atlas_bytes,tiles=atlas(refs,annotations)
    context=api.digest(json.dumps({'prompt':api.PROMPT+'\n\n'+GUIDANCE,'generation_config':api.GENERATION,
        'reference_images':source_metadata['reference_images'],'atlas_sha256':api.digest(atlas_bytes),
        'settings':SETTINGS},sort_keys=True).encode())
    exports=[(Path('references/atlas.png'),atlas_bytes)];tasks=[]
    for ref in refs:exports.append((Path('references')/f'{ref["sample_id"]}.png',ref['bytes']))
    for sample in SAMPLES:
        photo=photos[sample];exports.append((Path('queries')/f'{sample}.png',photo))
        for variant in VARIANTS:
            data=json.dumps(payload(refs,photo,atlas_bytes,variant)).encode()
            if json.dumps(json.loads(data)).encode()!=data:raise ValueError('Serialization differs from wire request')
            relative=Path('requests')/f'{sample}.{variant}.json';exports.append((relative,data))
            tasks.append({'sample_id':sample,'variant':variant,'sha256':api.digest(data),'context_sha256':context,
                          'primary_photo_sha256':api.digest(photo),
                          'atlas_sha256':api.digest(atlas_bytes) if variant=='patch_atlas' else None,
                          'relative_path':relative.as_posix()})
    html=('<!doctype html><html lang="en"><meta charset="utf-8"><title>Fixed-reference atlas review</title>'
          '<style>body{font:16px system-ui;max-width:1600px;margin:24px auto;padding:16px}img{max-width:100%}</style>'
          '<h1>Fixed-reference patch atlas</h1><p>All 15 annotation rectangles from the same four references, plus the '
          'whole annotation-negative reference. Only reference labels appear here. Query photographs below remain unmarked.</p>'
          '<p>Target labels describe dataset regions, not every context pixel. No-annotation does not mean industrial acceptance.</p>'
          '<img src="../references/atlas.png" alt="Labelled reference patches">'
          '<h2>Original whole-reference photographs</h2>'
          +''.join(f'<p>Reference {i}</p><img src="../references/{r["sample_id"]}.png">' for i,r in enumerate(refs,1))
          +'<h2>Unlabelled query photographs (identical in both conditions)</h2>'
          +''.join(f'<p>{s}</p><img src="../queries/{s}.png">' for s in SAMPLES)+'</html>')
    exports.append((Path('review/index.html'),html.encode()))
    manifest={'purpose':'fixed_reference_patch_atlas_development_inputs','phase':'development','settings':SETTINGS,
              'samples':list(SAMPLES),'variants':list(VARIANTS),'model_requested':'gemini-3.5-flash-lite',
              'prompt':api.PROMPT+'\n\n'+GUIDANCE,'generation_config':api.GENERATION,'context_sha256':context,
              'query_labels_supplied':False,'query_region_annotations_supplied':False,
              'atlas_sha256':api.digest(atlas_bytes),'tiles':tiles,'reference_annotation_sha256':annotation_hashes,
              'source_metadata':source_metadata,'input_hash_scope':'serialized_api_request_json',
              'new_matched_control_required':True,'images':tasks,'opencv_version':cv2.__version__,'numpy_version':np.__version__,
              'files':[{'relative_path':p.as_posix(),'sha256':api.digest(data)} for p,data in exports]}
    path=args.inputs/'preparation_manifest.json'
    if args.inputs.exists():
        if not path.is_file() or json.loads(path.read_bytes())!=manifest:raise ValueError('Existing inputs differ; create a new versioned folder')
        for relative,data in exports:
            if (args.inputs/relative).read_bytes()!=data:raise ValueError(f'Prepared file changed: {relative}')
        print('VERIFIED: reference-only 16-tile atlas, 12 unmarked queries and 24 sealed requests. No API calls.',flush=True)
    elif write:
        args.inputs.mkdir(parents=True)
        for relative,data in exports:
            target=args.inputs/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print('PREPARED: reference-only 16-tile atlas, 12 unmarked queries and 24 sealed requests. No API calls.',flush=True)
    else:raise FileNotFoundError('Run --prepare-only first')
    return manifest


def plan(args,manifest):
    tasks=[{**{k:v for k,v in r.items() if k!='relative_path'},'path':args.inputs/r['relative_path']} for r in manifest['images']]
    identity={'purpose':'paired_fixed_reference_patch_atlas_development','phase':'development',
              'model_requested':manifest['model_requested'],'prompt':manifest['prompt'],
              'prompt_sha256':api.digest(manifest['prompt'].encode()),'generation_config':api.GENERATION,
              'ground_truth_supplied':True,'ground_truth_scope':'reference_whole_labels_and_optional_reference_patch_targets',
              'query_labels_supplied':False,'query_region_annotations_supplied':False,
              'context_sha256':manifest['context_sha256'],'reference_images':manifest['source_metadata']['reference_images'],
              'atlas_sha256':manifest['atlas_sha256'],'reference_annotation_sha256':manifest['reference_annotation_sha256'],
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
    parser.add_argument('--inputs',type=Path,default=ROOT/'outputs/reference-atlas-inputs-v1')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/gemini-3.5-reference-atlas-v1')
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.prepare_only and args.dry_run:raise ValueError('Choose preparation or dry run')
    paths=[args.inputs,args.output,args.baseline,args.pilot,args.zero_shot]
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
    print('Twelve development queries x whole references / same references + patch atlas = 24 tasks.',flush=True)
    print('Fresh matched controls. Same full query photographs, four reference specimens and common instructions.',flush=True)
    print('Atlas uses reference annotations only. No query labels, query boxes, maps or automatic query crops supplied.',flush=True)
    sys.argv=[sys.argv[0],'--model',identity['model_requested'],'--seed-run',str(args.baseline),
              '--output',str(args.output),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    return engine.main()


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
