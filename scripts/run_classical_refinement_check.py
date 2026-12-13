"""Compare existing full correction/CLAHE against half correction/soft CLAHE.

Fixed model, prompt, four references, generation settings and twelve dev queries.
Only query pixels change. Twelve immutable controls reused; twelve new requests.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import prepare_classical_refinement as refinement
import run_whole_reference_development as whole
import run_auxiliary_check as auxiliary
import run_development as engine
import run_gemini_pilot as api
import evaluate_pilot as evaluator

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=auxiliary.SAMPLES
CONTROL='whole_references'
CANDIDATE='half_soft_clahe'


def prepare(args,write=False):
    refinement_args=argparse.Namespace(input=ROOT/'outputs/development/images',
        baseline=ROOT/'outputs/classical-v2/variants/illumination_clahe',
        config=ROOT/'configs/classical_refinement_v3.json',output=args.prepared)
    processing,_=refinement.generate(refinement_args,write=False)
    source_args=argparse.Namespace(baseline=args.baseline,pilot=args.pilot,zero_shot=args.zero_shot,data=args.data,
        seed_run=args.atlas_run,atlas_inputs=ROOT/'outputs/reference-atlas-inputs-v1',
        inputs=ROOT/'outputs/whole-reference-development-inputs-v1',output=args.source_run)
    old_manifest,source_seed=whole.prepare(source_args,write=False)
    old_tasks,old_identity,records,success=whole.plan(source_args,old_manifest,source_seed)
    if len(success)!=26:raise ValueError('Complete all 26 source development queries first')
    if old_identity['model_requested']!='gemini-3.5-flash-lite':raise ValueError('Keep the selected model fixed')
    recipe=next(v for v in processing['settings']['variants'] if v['name']==CANDIDATE)
    if recipe!={'name':CANDIDATE,'gain':0.5,'clip_limit':1.0,'bilateral':False}:raise ValueError('Candidate recipe differs from the reviewed condition')
    indexed={(r['sample_id'],r['variant']):r for r in processing['images']}
    exports=[];tasks=[];controls={}
    processing_sha=api.digest((args.prepared/'preparation_manifest.json').read_bytes())
    for sample in SAMPLES:
        old=next(t for t in old_tasks if t['sample_id']==sample)
        old_data=old['path'].read_bytes();old_body=json.loads(old_data)
        if api.digest(old_data)!=old['sha256']:raise ValueError('Source request changed')
        if old_body['contents'][0]['parts'][-3]!={'text':'QUERY PHOTOGRAPH:'}:raise ValueError('Wrong query slot')
        if old_body['generationConfig']!=old_identity['generation_config']:raise ValueError('Generation settings changed')
        if sum('inlineData' in p for p in old_body['contents'][0]['parts'])!=5:raise ValueError('Expected four references and one query only')
        for variant,source_variant in ((CONTROL,'current'),(CANDIDATE,CANDIDATE)):
            row=indexed[(sample,source_variant)];photo=(args.prepared/row['relative_path']).read_bytes()
            if api.digest(photo)!=row['sha256']:raise ValueError('Prepared photograph changed')
            body=copy.deepcopy(old_body)
            body['contents'][0]['parts'][-2]=auxiliary.image_part(photo)
            data=json.dumps(body).encode()
            if variant==CONTROL:
                if data!=old_data or api.digest(photo)!=old['primary_photo_sha256']:raise ValueError('Control no longer matches its saved answer')
                task={k:v for k,v in old.items() if k!='path'}
                controls[(sample,CONTROL)]=records[(sample,CONTROL)]
            else:
                task={**{k:v for k,v in old.items() if k!='path'},'variant':CANDIDATE,
                    'sha256':api.digest(data),'primary_photo_sha256':api.digest(photo),
                    'processing_manifest_sha256':processing_sha}
            relative=Path('requests')/f'{sample}.{variant}.json';exports.append((relative,data))
            tasks.append({**task,'relative_path':relative.as_posix()})
    manifest={'purpose':'paired_classical_refinement_v3_inputs','phase':'development',
        'model_requested':old_identity['model_requested'],'prompt':old_identity['prompt'],
        'prompt_sha256':old_identity['prompt_sha256'],'generation_config':old_identity['generation_config'],
        'context_sha256':old_identity['context_sha256'],'reference_images':old_identity['reference_images'],
        'private_manifest_sha256':old_identity['private_manifest_sha256'],'samples':list(SAMPLES),
        'conditions':{CONTROL:'background correction gain 1.0 + CLAHE clip 2.0',CANDIDATE:'background correction gain 0.5 + CLAHE clip 1.0'},
        'source_config_sha256':api.digest((args.source_run/'run_config.json').read_bytes()),
        'processing_manifest_sha256':processing_sha,
        'seed_records':[{'sample_id':s,'variant':CONTROL,'sha256':api.digest(controls[(s,CONTROL)][0])} for s in SAMPLES],
        'query_labels_supplied':False,'query_boxes_supplied':False,'images':tasks,
        'files':[{'relative_path':p.as_posix(),'sha256':api.digest(data)} for p,data in exports]}
    path=args.inputs/'preparation_manifest.json'
    if args.inputs.exists():
        if not path.is_file() or json.loads(path.read_bytes())!=manifest:raise ValueError('Existing input protocol differs; create a new versioned folder')
        for relative,data in exports:
            if (args.inputs/relative).read_bytes()!=data:raise ValueError('Prepared request changed')
    elif write:
        args.inputs.mkdir(parents=True)
        for relative,data in exports:
            target=args.inputs/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    else:raise FileNotFoundError('Run --prepare-only first')
    print('VERIFIED/PREPARED: 12 matched development queries, 12 unchanged cached controls and 12 new soft-processing tasks. No API calls.',flush=True)
    return manifest,controls


def plan(args,manifest,seed):
    tasks=[{**{k:v for k,v in r.items() if k!='relative_path'},'path':args.inputs/r['relative_path']} for r in manifest['images']]
    identity={k:v for k,v in manifest.items() if k not in ('files','images')}
    identity['purpose']='paired_classical_refinement_development_v3'
    identity['ground_truth_supplied']=True
    identity['ground_truth_scope']='four fixed reference whole-image labels only'
    identity['input_hash_scope']='serialized_api_request_json'
    identity['preparation_manifest_sha256']=api.digest((args.inputs/'preparation_manifest.json').read_bytes())
    identity['images']=[{k:v for k,v in t.items() if k!='path'} for t in tasks]
    if args.output.exists():
        saved=json.loads((args.output/'run_config.json').read_bytes())
        for k,v in identity.items():
            if saved.get(k)!=v:raise ValueError(f'Resume refused: different {k}')
    existing=engine.load_records(args.output,tasks,identity['model_requested'])
    for pair,(data,_) in seed.items():
        if pair in existing and existing[pair][0]!=data:raise ValueError('Cached control conflicts with immutable source answer')
    cache={**seed,**existing}
    return tasks,identity,cache,{k for k,(_,r) in cache.items() if r['status']=='ok'}


def paired_report(args,manifest):
    truth_path=ROOT/'outputs/development/private_manifest.csv'
    if api.digest(truth_path.read_bytes())!=manifest['private_manifest_sha256']:raise ValueError('Development labels changed')
    truth=auxiliary.few.read_truth(truth_path)
    summary,_=evaluator.evaluate(args.output,truth_path)
    if summary['samples_per_variant']!=12 or set(summary['variants'])!={CONTROL,CANDIDATE}:raise ValueError('Wrong matched comparison')
    results={}
    for task in manifest['images']:
        record=json.loads((args.output/f'{task["sample_id"]}.{task["variant"]}.json').read_bytes())
        api.validate_record(record,{k:v for k,v in task.items() if k!='relative_path'},manifest['model_requested'])
        if record['status']!='ok':raise ValueError('Do not omit incomplete tasks')
        results[(task['sample_id'],task['variant'])]=record
    changes={k:{'fixed_by_soft':[],'broken_by_soft':[],'both_correct':0,'both_wrong':0} for k in api.CLASSES}
    for sample in SAMPLES:
        y={k:truth[sample][k]=='1' for k in api.CLASSES}
        a=results[(sample,CONTROL)]['prediction'];b=results[(sample,CANDIDATE)]['prediction']
        for k in api.CLASSES:
            old=a[k]==y[k];new=b[k]==y[k]
            if old and new:changes[k]['both_correct']+=1
            elif not old and not new:changes[k]['both_wrong']+=1
            elif new:changes[k]['fixed_by_soft'].append(sample)
            else:changes[k]['broken_by_soft'].append(sample)
    versions={v:sorted({str(results[(s,v)].get('returned_model_version')) for s in SAMPLES}) for v in (CONTROL,CANDIDATE)}
    lines=['# Controlled classical refinement: development comparison','',
        'Same twelve development queries, four reference images, prompt, requested model and generation settings. '
        'Only query processing changes. Full-strength control answers are reused from earlier dates; model service variability is not measured. '
        'This is a previously examined error-focused development sample, not an independent test.','',
        '| Condition | Pore F1 | Deposit F1 | Discontinuity F1 | Stain F1 | Macro-F1 | Exact sets | Binary accuracy | Balanced binary accuracy |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for v,r in summary['variants'].items():
        label='Full correction + CLAHE 2.0 (cached)' if v==CONTROL else 'Half correction + CLAHE 1.0'
        lines.append('| '+' | '.join([label,*[f'{r["per_class"][k]["f1"]:.3f}' for k in api.CLASSES],
            f'{r["macro_f1"]:.3f}',f'{r["exact_match_count"]}/12',f'{r["binary"]["accuracy"]:.1%}',f'{r["binary"]["balanced_accuracy"]:.1%}'])+' |')
    lines+=['','## Class decisions','','| Condition | Class | Support | TP | FP | FN | Precision | Recall |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for v,r in summary['variants'].items():
        for k,c in r['per_class'].items():lines.append(f'| {v} | {k} | {c["support"]} | {c["tp"]} | {c["fp"]} | {c["fn"]} | {c["precision"]:.3f} | {c["recall"]:.3f} |')
    lines+=['','## Paired class changes','','| Class | Fixed by softer processing | Broken by softer processing | Both correct | Both wrong |',
        '| --- | --- | --- | ---: | ---: |']
    for k,r in changes.items():lines.append(f'| {k} | {", ".join(r["fixed_by_soft"]) or "none"} | {", ".join(r["broken_by_soft"]) or "none"} | {r["both_correct"]} | {r["both_wrong"]} |')
    lines+=['','Technical record names: whole_references = existing full correction, half_soft_clahe = new softer processing. '
        'The control here is already processed, not the original photograph. Both correction gain and CLAHE limit change in this package; '
        'this pilot cannot isolate their separate contributions. Lower pixel change or fewer false positives alone does not establish improvement.',
        '', 'Returned model versions: '+json.dumps(versions)]
    folder=args.output/'paired_comparison';folder.mkdir(exist_ok=True)
    (folder/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (folder/'metrics.json').write_text(json.dumps({'final_test':False,'summary':summary,'paired_changes':changes,'returned_model_versions':versions},indent=2),encoding='utf-8')
    print('\n'.join(lines[4:10]));print(f'Paired class/processing report: {folder.resolve()}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,default=ROOT/'outputs/gemini-3.5-whole-reference-development-v1')
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs/gemini-3.5-illumination-development-v1')
    p.add_argument('--pilot',type=Path,default=ROOT/'outputs/gemini-3.5-fewshot-v1')
    p.add_argument('--zero-shot',type=Path,default=ROOT/'outputs/gemini-3.5-classical-v2-pilot')
    p.add_argument('--atlas-run',type=Path,default=ROOT/'outputs/gemini-3.5-reference-atlas-v1')
    p.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    p.add_argument('--prepared',type=Path,default=ROOT/'outputs/classical-refinement-v3')
    p.add_argument('--inputs',type=Path,default=ROOT/'outputs/classical-refinement-check-inputs-v1')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/gemini-3.5-classical-refinement-check-v1')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--prepare-only',action='store_true');mode.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    protected=[args.source_run,args.baseline,args.pilot,args.zero_shot,args.atlas_run,args.data,args.prepared]
    if args.output.resolve()==args.inputs.resolve() or any(v.resolve() in {args.inputs.resolve(),args.output.resolve()} for v in protected):raise ValueError('Use separate inputs/output folders')
    manifest,seed=prepare(args,write=args.prepare_only)
    if args.prepare_only:return 0
    tasks,identity,cache,reusable=plan(args,manifest,seed)
    engine.plan=lambda _:(tasks,identity,cache,reusable)
    allowed={t['sha256'] for t in tasks}
    def payload(data):
        if api.digest(data) not in allowed:raise ValueError('Unknown sealed input')
        return json.loads(data)
    api.build_payload=payload
    print('Fixed Gemini 3.5 Flash-Lite, four references and instructions. Only query processing changes.',flush=True)
    print('Control = full correction + CLAHE 2.0; candidate = half correction + CLAHE 1.0. No bilateral, masks or annotations sent.',flush=True)
    sys.argv=[sys.argv[0],'--model',identity['model_requested'],'--seed-run',str(args.source_run),'--output',str(args.output),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    result=engine.main()
    if result==0 and not args.dry_run:paired_report(args,manifest)
    return result


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
