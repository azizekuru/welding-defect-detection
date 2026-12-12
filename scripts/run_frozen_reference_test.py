"""Freeze, prepare and run a fresh grouped reference-based holdout.

--freeze-only writes protocol before holdout selection; --prepare-only exports
sealed inputs and private labels; --dry-run validates without key/API access.
Default execution uses the frozen protocol, with no development-response reuse.
"""
import argparse
import copy
import csv
import io
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np

import prepare_classical_v2 as prep
import run_whole_reference_development as development
import run_development as engine
import run_gemini_pilot as api
from report_frozen_reference_test import report

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=('original','illumination_clahe')
SELECTION={'seed':20261212,'annotation_positive':80,'annotation_negative':20,
           'minimum_positive_support_per_class':15,
           'method':'one image per capture/decoded-duplicate component; negatives first; class minima in fixed class order; fill positives; shuffle'}


def processed(image,c):
    b=c['illumination'];a=c['clahe']
    sigma=max(b['minimum_sigma'],image.shape[0]*b['sigma_height_fraction'])
    background=cv2.GaussianBlur(image.astype(np.float32),(0,0),sigma,borderType=cv2.BORDER_REFLECT_101)
    corrected=prep.to_uint8(image.astype(np.float32)-background+b['offset'])
    return cv2.createCLAHE(clipLimit=a['clip_limit'],tileGridSize=tuple(a['tile_grid'])).apply(corrected)


def exclusions(args):
    return {'reserved_development':ROOT/'outputs/development/reserved_development_images.csv',
            'development':ROOT/'outputs/development/private_manifest.csv',
            'previous_holdout':args.previous_holdout/'private_manifest.csv'}


def freeze(args,write=False):
    a=argparse.Namespace(baseline=args.baseline,pilot=args.pilot,zero_shot=args.zero_shot,data=args.data,
        seed_run=args.atlas_run,atlas_inputs=ROOT/'outputs/reference-atlas-inputs-v1',
        inputs=ROOT/'outputs/whole-reference-development-inputs-v1',output=args.development_run)
    manifest,seed=development.prepare(a,write=False)
    tasks,identity,_,successful=development.plan(a,manifest,seed)
    if len(successful)!=26:raise ValueError('Complete all 26 whole-reference development queries first')
    template=json.loads(tasks[0]['path'].read_bytes())
    template['contents'][0]['parts'][-2]=development.atlas.auxiliary.image_part(b'')
    template_bytes=json.dumps(template).encode()
    config=prep.load_config(ROOT/'configs/classical_v2.json')
    processing={k:config[k] for k in ('illumination','clahe')}
    # Verify frozen processing code against every already prepared development export.
    for i in range(1,31):
        s=f'dev_{i:03d}';original=prep.load_image(ROOT/'outputs/development/images'/f'{s}.png')
        expected=(ROOT/'outputs/classical-v2/variants/illumination_clahe'/f'{s}.png').read_bytes()
        if prep.encode(processed(original,processing))!=expected:raise ValueError('Frozen processing differs from development')
    protocol={'version':'final-reference-protocol-v2','phase':'test','purpose':'frozen_reference_holdout_comparison',
        'model_requested':identity['model_requested'],'prompt':identity['prompt'],'prompt_sha256':identity['prompt_sha256'],
        'generation_config':identity['generation_config'],'reference_images':identity['reference_images'],
        'request_template_sha256':api.digest(template_bytes),'preprocessing':processing,
        'conditions':list(CONDITIONS),'primary_condition':'illumination_clahe','primary_metric':'macro_f1',
        'selection':SELECTION,'total_images':100,'planned_tasks':200,
        'source_development_config_sha256':api.digest((args.development_run/'run_config.json').read_bytes()),
        'exclusion_manifest_sha256':{k:api.digest(p.read_bytes()) for k,p in exclusions(args).items()},
        'implementation_sha256':{p.name:api.digest(p.read_bytes()) for p in
            (Path(__file__),ROOT/'scripts/report_frozen_reference_test.py',ROOT/'scripts/run_gemini_pilot.py',
             ROOT/'scripts/run_development.py',ROOT/'scripts/evaluate_pilot.py')},
        'opencv_version':cv2.__version__,'numpy_version':np.__version__,
        'query_labels_supplied':False,'query_region_annotations_supplied':False,'atlas_supplied':False,
        'binary_label':'any annotated pore/deposit/discontinuity/stain; not industrial acceptance',
        'sampling_limitation':'class-enriched grouped sample, not natural prevalence; exact duplicates excluded, visual near-duplicates not exhaustively identified',
        'stopping_rule':'keep all successful responses; resume failures only; no retuning, redraw or choosing the better test condition as a new final method'}
    exports={args.protocol:(json.dumps(protocol,indent=2)+'\n').encode(),args.template:template_bytes}
    for path,data in exports.items():
        if path.exists():
            if path.read_bytes()!=data:raise ValueError('Frozen protocol/template differs; do not overwrite or retune')
        elif write:
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        else:raise FileNotFoundError('Run --freeze-only before preparing or running the test')
    print('FROZEN/VERIFIED: unchanged development protocol and processing; selection fixed before new holdout labels are read.',flush=True)
    return protocol,template


def prepare(args,protocol,template,write=False):
    sources=[];invalid=set()
    for path in sorted(args.data.glob('*.jpg')):
        raw=path.read_bytes();image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
        if image is None:raise ValueError(f'Cannot decode {path.name}')
        h,w=image.shape;annotation_raw=path.with_suffix('.json').read_bytes();annotation=json.loads(annotation_raw)
        labels=set();group=path.stem.rsplit('_',1)[0]
        for sh in annotation['shapes']:
            if sh.get('shape_type')!='rectangle' or sh['label'] not in api.CLASSES:raise ValueError('Unknown source annotation')
            pts=np.asarray(sh['points'],float)
            if pts.shape!=(2,2) or not np.isfinite(pts).all():raise ValueError('Malformed source rectangle')
            if not (0<=pts[0,0]<pts[1,0]<=w and 0<=pts[0,1]<pts[1,1]<=h):invalid.add(group)
            labels.add(sh['label'])
        sources.append({'source_image':path.name,'capture_group':group,'image':image,'labels':labels,
            'source_sha256':api.digest(raw),'annotation_sha256':api.digest(annotation_raw),
            'pixel_sha256':api.digest(f'{w}x{h}:'.encode()+image.tobytes())})
    if len(sources)!=2000:raise ValueError('Expected the complete 2000-image low-resolution dataset')
    by_name={r['source_image']:r for r in sources}
    parent={r['capture_group']:r['capture_group'] for r in sources}
    def find(g):
        while parent[g]!=g:
            parent[g]=parent[parent[g]];g=parent[g]
        return g
    def union(a,b):
        a,b=find(a),find(b);parent[max(a,b)]=min(a,b)
    pixels={}
    for r in sources:
        if r['pixel_sha256'] in pixels:union(r['capture_group'],pixels[r['pixel_sha256']])
        pixels[r['pixel_sha256']]=r['capture_group']
    reserved_groups=set();excluded_sources=set()
    for name,path in exclusions(args).items():
        if api.digest(path.read_bytes())!=protocol['exclusion_manifest_sha256'][name]:raise ValueError('Exposure manifest changed')
        with path.open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
        if not rows:raise ValueError('Empty exposure manifest')
        for row in rows:
            r=by_name[row['source_image']]
            if row['source_sha256']!=r['source_sha256'] or row['capture_group']!=r['capture_group']:raise ValueError('Exposed source identity mismatch')
            reserved_groups.add(r['capture_group']);excluded_sources.add(r['source_image'])
    excluded_components={find(g) for g in reserved_groups|invalid}
    components={}
    for r in sources:
        r['component']=find(r['capture_group'])
        if r['component'] not in excluded_components:components.setdefault(r['component'],[]).append(r)
    rng=random.Random(protocol['selection']['seed']);selected=[];used=set()
    def take(predicate,count,stratum):
        pool=sorted(g for g,rows in components.items() if g not in used and any(predicate(r) for r in rows))
        rng.shuffle(pool)
        if len(pool)<count:raise ValueError('Insufficient fresh components for frozen class/sample quotas; do not redraw')
        for g in pool[:count]:
            r=rng.choice([r for r in components[g] if predicate(r)])
            selected.append({**r,'sampling_stratum':stratum});used.add(g)
    take(lambda r:not r['labels'],20,'annotation_negative')
    for label in api.CLASSES:
        count=sum(label in r['labels'] for r in selected)
        take(lambda r:label in r['labels'],max(0,15-count),'minimum_'+label)
    take(lambda r:bool(r['labels']),80-sum(bool(r['labels']) for r in selected),'remaining_positive')
    rng.shuffle(selected)
    if len(selected)!=100 or len(used)!=100 or used&excluded_components:raise ValueError('Holdout disjointness invariant failed')
    exposed_pixels={r['pixel_sha256'] for r in sources if r['component'] in excluded_components}
    if {r['pixel_sha256'] for r in selected}&exposed_pixels:raise ValueError('Decoded duplicate leakage')
    tasks=[];private=[];exports=[]
    protocol_sha=api.digest(args.protocol.read_bytes())
    for i,r in enumerate(selected,1):
        sample=f'holdout2_{i:03d}';image=r['image'];h,w=image.shape
        variants={'original':image,'illumination_clahe':processed(image,protocol['preprocessing'])}
        for variant,im in variants.items():
            png=prep.encode(im);image_relative=Path('variants')/variant/f'{sample}.png'
            body=copy.deepcopy(template);body['contents'][0]['parts'][-2]=development.atlas.auxiliary.image_part(png)
            data=json.dumps(body).encode();relative=Path('requests')/f'{sample}.{variant}.json'
            exports.extend([(image_relative,png),(relative,data)])
            tasks.append({'sample_id':sample,'variant':variant,'sha256':api.digest(data),'context_sha256':protocol_sha,
                'primary_photo_sha256':api.digest(png),'relative_path':relative.as_posix()})
        private.append({'sample_id':sample,'source_image':r['source_image'],'capture_group':r['capture_group'],
            'component':r['component'],'source_sha256':r['source_sha256'],'annotation_sha256':r['annotation_sha256'],
            'pixel_sha256':r['pixel_sha256'],'width':w,'height':h,'sampling_stratum':r['sampling_stratum'],
            'has_annotated_defect':int(bool(r['labels'])),**{k:int(k in r['labels']) for k in api.CLASSES}})
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(private[0]));writer.writeheader();writer.writerows(private)
    private_bytes=stream.getvalue().encode()
    summary={'total_images':100,'annotation_positive':80,'annotation_negative':20,'planned_tasks':200,
        'class_support':{k:sum(k in r['labels'] for r in selected) for k in api.CLASSES},
        'known_exposed_sources':len(excluded_sources),'excluded_capture_duplicate_components':len(excluded_components),
        'invalid_capture_groups':len(invalid),'fresh_eligible_components':len(components),
        'capture_component_overlap':0,'decoded_duplicate_overlap':0,'api_requests_made':0,
        'sampling_limitation':protocol['sampling_limitation']}
    plan={'phase':'test','purpose':protocol['purpose'],'protocol_sha256':protocol_sha,
        'request_template_sha256':api.digest(args.template.read_bytes()),
        'dataset_fingerprint':api.digest(json.dumps([(r['source_image'],r['source_sha256'],r['annotation_sha256']) for r in sources]).encode()),
        'private_manifest_sha256':api.digest(private_bytes),'selection_summary':summary,'images':tasks,
        'files':[{'relative_path':p.as_posix(),'sha256':api.digest(b)} for p,b in exports]}
    exports.extend([(Path('private_manifest.csv'),private_bytes),
        (Path('test_plan.json'),(json.dumps(plan,indent=2)+'\n').encode()),
        (Path('preparation_summary.json'),(json.dumps(summary,indent=2)+'\n').encode())])
    if args.prepared.exists():
        for relative,data in exports:
            path=args.prepared/relative
            if not path.is_file() or path.read_bytes()!=data:raise ValueError('Existing holdout differs; no overwriting, redrawing or silent repair')
    elif write:
        args.prepared.mkdir(parents=True)
        for relative,data in exports:
            path=args.prepared/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    else:raise FileNotFoundError('Run --prepare-only first')
    print('PREPARED/VERIFIED: 100 fresh grouped images, 200 sealed requests; zero known exposure/decoded-duplicate overlaps.',flush=True)
    return plan


def run_plan(args,protocol,prepared):
    tasks=[{**{k:v for k,v in t.items() if k!='relative_path'},'path':args.prepared/t['relative_path']} for t in prepared['images']]
    identity={'phase':'test','purpose':protocol['purpose'],'model_requested':protocol['model_requested'],
        'prompt':protocol['prompt'],'prompt_sha256':protocol['prompt_sha256'],'generation_config':protocol['generation_config'],
        'reference_images':protocol['reference_images'],'ground_truth_supplied':True,
        'ground_truth_scope':'four fixed reference whole-image labels only','query_labels_supplied':False,
        'query_region_annotations_supplied':False,'atlas_supplied':False,
        'protocol_sha256':prepared['protocol_sha256'],'private_manifest_sha256':prepared['private_manifest_sha256'],
        'test_sampling_summary':prepared['selection_summary'],'primary_condition':protocol['primary_condition'],
        'preparation_manifest_sha256':api.digest((args.prepared/'test_plan.json').read_bytes()),
        'input_hash_scope':'serialized_api_request_json','images':[{k:v for k,v in t.items() if k!='path'} for t in tasks]}
    if args.output.exists():
        saved=json.loads((args.output/'run_config.json').read_bytes())
        for k,v in identity.items():
            if saved.get(k)!=v:raise ValueError(f'Resume refused: different {k}')
    cache=engine.load_records(args.output,tasks,protocol['model_requested'])
    return tasks,identity,cache,{k for k,(_,r) in cache.items() if r['status']=='ok'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs/gemini-3.5-illumination-development-v1')
    p.add_argument('--pilot',type=Path,default=ROOT/'outputs/gemini-3.5-fewshot-v1')
    p.add_argument('--zero-shot',type=Path,default=ROOT/'outputs/gemini-3.5-classical-v2-pilot')
    p.add_argument('--atlas-run',type=Path,default=ROOT/'outputs/gemini-3.5-reference-atlas-v1')
    p.add_argument('--development-run',type=Path,default=ROOT/'outputs/gemini-3.5-whole-reference-development-v1')
    p.add_argument('--previous-holdout',type=Path,default=ROOT/'outputs/final-test-v1')
    p.add_argument('--protocol',type=Path,default=ROOT/'configs/final_reference_protocol_v2.json')
    p.add_argument('--template',type=Path,default=ROOT/'configs/final_reference_request_template_v2.json')
    p.add_argument('--prepared',type=Path,default=ROOT/'outputs/final-reference-test-v2')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/gemini-3.5-final-reference-test-v2')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--freeze-only',action='store_true');mode.add_argument('--prepare-only',action='store_true');mode.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    protected=[args.data,args.baseline,args.pilot,args.zero_shot,args.atlas_run,args.development_run,args.previous_holdout]
    if args.prepared.resolve()==args.output.resolve() or any(x.resolve() in {args.prepared.resolve(),args.output.resolve()} for x in protected):raise ValueError('Use separate holdout input/output folders')
    protocol,template=freeze(args,write=args.freeze_only)
    if args.freeze_only:return 0
    prepared=prepare(args,protocol,template,write=args.prepare_only)
    if args.prepare_only:
        print(json.dumps(prepared['selection_summary'],indent=2));return 0
    tasks,identity,cache,reusable=run_plan(args,protocol,prepared)
    engine.plan=lambda _:(tasks,identity,cache,reusable)
    allowed={t['sha256'] for t in tasks}
    def load_payload(data):
        if api.digest(data) not in allowed:raise ValueError('Unknown sealed test request')
        return json.loads(data)
    api.build_payload=load_payload
    sys.argv=[sys.argv[0],'--model',protocol['model_requested'],'--seed-run',str(args.development_run),
        '--output',str(args.output),'--truth',str(args.prepared/'private_manifest.csv'),
        '--test-plan',str(args.prepared/'test_plan.json'),'--protocol',str(args.protocol),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    result=engine.main()
    if result==0 and not args.dry_run:report(args.output,args.prepared/'private_manifest.csv')
    return result


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
