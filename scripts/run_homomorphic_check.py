"""Fresh paired current/homomorphic_clahe comparison: 12 development images, 2 repeats.

No historical answer reuse; no diagnostic maps, annotations or query labels sent.
"""
import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import random
import sys

import prepare_homomorphic as homomorphic
import run_classical_refinement_check as previous
import run_development as engine
import run_gemini_pilot as api
import evaluate_pilot as evaluator

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=previous.SAMPLES
CONDITIONS=('current','homomorphic_clahe')
REPEATS=(1,2)
ORDER_SEED=4641315


def prepare(args,write=False):
    old=argparse.Namespace(source_run=args.source_run,baseline=args.baseline,pilot=args.pilot,
        zero_shot=args.zero_shot,atlas_run=args.atlas_run,data=args.data,
        prepared=ROOT/'outputs/classical-refinement-v3',inputs=ROOT/'outputs/classical-refinement-check-inputs-v1',
        output=args.historical_run)
    processing=argparse.Namespace(input=ROOT/'outputs/development/images',baseline=ROOT/'outputs/classical-v2/variants/illumination_clahe',
        baseline_config=ROOT/'configs/classical_refinement_v3.json',config=ROOT/'configs/homomorphic_v1.json',output=args.prepared)
    with contextlib.redirect_stdout(io.StringIO()):
        morph,_=homomorphic.generate(processing,False)
        old_manifest,seed=previous.prepare(old,False)
        old_tasks,old_identity,cache,complete=previous.plan(old,old_manifest,seed)
    if len(complete)!=24:raise ValueError('Complete the earlier refinement check first')
    baseline_settings=morph['baseline_settings']
    baseline_current=next(v for v in baseline_settings['variants'] if v['name']=='current')
    if morph['settings']['clahe_clip']!=baseline_current['clip_limit'] or morph['settings']['clahe_grid']!=baseline_settings['tile_grid']:raise ValueError('Matched CLAHE settings differ')
    context=api.digest(json.dumps({'source_context':old_identity['context_sha256'],'conditions':CONDITIONS,
        'samples':SAMPLES,'repeats':REPEATS,'order_seed':ORDER_SEED,
        'homomorphic_manifest_sha256':api.digest((args.prepared/'preparation_manifest.json').read_bytes())},sort_keys=True).encode())
    lookup={};exports=[]
    for sample in SAMPLES:
        control=next(t for t in old_tasks if t['sample_id']==sample and t['variant']==previous.CONTROL)
        template=json.loads(control['path'].read_bytes())
        for condition in CONDITIONS:
            photo=(args.prepared/'variants'/condition/f'{sample}.png').read_bytes()
            body=copy.deepcopy(template);body['contents'][0]['parts'][-2]=previous.auxiliary.image_part(photo)
            data=json.dumps(body).encode()
            if condition=='current' and data!=control['path'].read_bytes():raise ValueError('Control wire payload changed')
            for repeat in REPEATS:
                variant=f'{condition}_r{repeat}';relative=Path('requests')/f'{sample}.{variant}.json'
                exports.append((relative,data))
                lookup[sample,condition,repeat]={'sample_id':sample,'variant':variant,'condition':condition,
                    'repeat':repeat,'sha256':api.digest(data),'primary_photo_sha256':api.digest(photo),
                    'context_sha256':context,'relative_path':relative.as_posix()}
    tasks=[];rng=random.Random(ORDER_SEED)
    for repeat in REPEATS:
        samples=list(SAMPLES);rng.shuffle(samples)
        for sample in samples:
            conditions=list(CONDITIONS);rng.shuffle(conditions)
            tasks.extend(lookup[sample,c,repeat] for c in conditions)
    manifest={'purpose':'homomorphic_paired_repeat_inputs_v1','phase':'development','context_sha256':context,
        'model_requested':old_identity['model_requested'],'prompt':old_identity['prompt'],
        'generation_config':old_identity['generation_config'],'reference_images':old_identity['reference_images'],
        'private_manifest_sha256':old_identity['private_manifest_sha256'],'samples':list(SAMPLES),
        'conditions':list(CONDITIONS),'repeats':list(REPEATS),'order_seed':ORDER_SEED,
        'historical_answers_reused':False,'query_labels_supplied':False,'query_annotations_supplied':False,
        'maps_supplied':False,'native_dimensions_preserved':True,
        'processing_manifest_sha256':api.digest((args.prepared/'preparation_manifest.json').read_bytes()),
        'processing_settings':morph['settings'],'baseline_settings':morph['baseline_settings'],
        'images':tasks,'files':[{'relative_path':p.as_posix(),'sha256':api.digest(b)} for p,b in exports]}
    path=args.inputs/'preparation_manifest.json'
    if args.inputs.exists():
        if not path.is_file() or json.loads(path.read_bytes())!=manifest:raise ValueError('Prepared protocol differs')
        for relative,data in exports:
            if (args.inputs/relative).read_bytes()!=data:raise ValueError('Sealed input changed')
    elif write:
        args.inputs.mkdir(parents=True)
        for relative,data in exports:
            target=args.inputs/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    else:raise FileNotFoundError('Run --prepare-only first')
    print('VERIFIED/PREPARED: 12 development queries x current/homomorphic_clahe x 2 repeats = 48 fresh tasks. No API calls.',flush=True)
    return manifest


def plan(args,manifest):
    tasks=[{**{k:v for k,v in r.items() if k!='relative_path'},'path':args.inputs/r['relative_path']} for r in manifest['images']]
    identity={k:v for k,v in manifest.items() if k not in ('files','images')}
    identity.update(purpose='homomorphic_paired_repeat_development_v1',ground_truth_supplied=True,
        ground_truth_scope='four fixed reference whole-image labels only',input_hash_scope='serialized_api_request_json',
        preparation_manifest_sha256=api.digest((args.inputs/'preparation_manifest.json').read_bytes()),
        images=[{k:v for k,v in t.items() if k!='path'} for t in tasks])
    if args.output.exists():
        saved=json.loads((args.output/'run_config.json').read_bytes())
        for k,v in identity.items():
            if saved.get(k)!=v:raise ValueError(f'Resume refused: different {k}')
    cache=engine.load_records(args.output,tasks,identity['model_requested'])
    return tasks,identity,cache,{k for k,(_,r) in cache.items() if r['status']=='ok'}


def report(args,manifest):
    truth_path=ROOT/'outputs/development/private_manifest.csv'
    if api.digest(truth_path.read_bytes())!=manifest['private_manifest_sha256']:raise ValueError('Truth changed')
    truth=previous.auxiliary.few.read_truth(truth_path);summary,_=evaluator.evaluate(args.output,truth_path)
    records={}
    for task in manifest['images']:
        record=json.loads((args.output/f'{task["sample_id"]}.{task["variant"]}.json').read_bytes())
        api.validate_record(record,{k:v for k,v in task.items() if k!='relative_path'},manifest['model_requested'])
        if record['status']!='ok':raise ValueError('Complete all 48 tasks before reporting')
        records[task['sample_id'],task['condition'],task['repeat']]=record
    if len(records)!=48:raise ValueError('Incomplete matrix')
    repeatability={};averages={};paired={}
    for condition in CONDITIONS:
        changed={k:[s for s in SAMPLES if records[s,condition,1]['prediction'][k]!=records[s,condition,2]['prediction'][k]] for k in api.CLASSES}
        repeatability[condition]={'changed_images':[s for s in SAMPLES if records[s,condition,1]['prediction']!=records[s,condition,2]['prediction']],
            'changed_class_decisions':sum(len(v) for v in changed.values()),'class_decision_pairs':48,
            'per_class_changed_images':changed,'identical_wire_payloads_verified':all(records[s,condition,1]['sha256']==records[s,condition,2]['sha256'] for s in SAMPLES)}
        averages[condition]={'macro_f1_each_repeat':[summary['variants'][f'{condition}_r{r}']['macro_f1'] for r in REPEATS],
            'macro_f1_mean':sum(summary['variants'][f'{condition}_r{r}']['macro_f1'] for r in REPEATS)/2}
    for repeat in REPEATS:
        paired[str(repeat)]={}
        for k in api.CLASSES:
            fixed=[];broken=[]
            for s in SAMPLES:
                actual=truth[s][k]=='1';a=records[s,'current',repeat]['prediction'][k];b=records[s,'homomorphic_clahe',repeat]['prediction'][k]
                if a!=actual and b==actual:fixed.append(s)
                if a==actual and b!=actual:broken.append(s)
            paired[str(repeat)][k]={'fixed_images':fixed,'broken_images':broken,
                'f1_delta':summary['variants'][f'homomorphic_clahe_r{repeat}']['per_class'][k]['f1']-summary['variants'][f'current_r{repeat}']['per_class'][k]['f1']}
    supports={k:sum(truth[s][k]=='1' for s in SAMPLES) for k in api.CLASSES}
    lines=['# Homomorphic paired development comparison','',
        'Twelve repeatedly examined development images; two independent requests per condition/image. '
        'No historical answers reused, query labels supplied or test accuracy claimed. '
        'Two repeats reveal disagreement here; they do not estimate population variance or create 24 independent images.','',
        '| Condition | Macro-F1 r1 | Macro-F1 r2 | Mean Macro-F1 | Changed images | Changed class decisions |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for c in CONDITIONS:
        a=averages[c];v=repeatability[c]
        lines.append(f'| {c} | {a["macro_f1_each_repeat"][0]:.3f} | {a["macro_f1_each_repeat"][1]:.3f} | {a["macro_f1_mean"]:.3f} | {len(v["changed_images"])}/12 | {v["changed_class_decisions"]}/48 |')
    lines+=['','## Per-class errors and paired changes','',
        '| Repeat | Class | Current TP / FP / FN | Homomorphic TP / FP / FN | Current F1 | Homomorphic F1 | Fixed | Broken |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |']
    for r in REPEATS:
        for k in api.CLASSES:
            a=summary['variants'][f'current_r{r}']['per_class'][k];b=summary['variants'][f'homomorphic_clahe_r{r}']['per_class'][k];pair=paired[str(r)][k]
            lines.append(f'| {r} | {k} | {a["tp"]} / {a["fp"]} / {a["fn"]} | {b["tp"]} / {b["fp"]} / {b["fn"]} | {a["f1"]:.3f} | {b["f1"]:.3f} | {len(pair["fixed_images"])} | {len(pair["broken_images"])} |')
    lines+=['','Class support: '+json.dumps(supports),
        '', 'Interpret pore/deposit false positives and missed defects alongside F1 in BOTH repeats. '
        'Do not choose the best repeat or merge class predictions from different settings after seeing labels. '
        'Generic evaluation includes exact sets, label decisions and binary metrics; the two annotation-negative images make binary estimates unstable.',
        '', 'Returned model versions: '+json.dumps(sorted({str(r.get('returned_model_version')) for r in records.values()}))]
    folder=args.output/'paired_report';folder.mkdir(exist_ok=True)
    (folder/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (folder/'metrics.json').write_text(json.dumps({'final_test':False,'summary':summary,'supports':supports,
        'repeatability':repeatability,'condition_averages':averages,'paired_changes':paired},indent=2),encoding='utf-8')
    print('\n'.join(lines[4:8]));print('\n'.join(lines[11:21]));print(f'Paired processing report: {folder.resolve()}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag,default in [('source-run','gemini-3.5-whole-reference-development-v1'),('baseline','gemini-3.5-illumination-development-v1'),
        ('pilot','gemini-3.5-fewshot-v1'),('zero-shot','gemini-3.5-classical-v2-pilot'),('atlas-run','gemini-3.5-reference-atlas-v1'),
        ('historical-run','gemini-3.5-classical-refinement-check-v1'),('prepared','homomorphic-v1'),
        ('inputs','homomorphic-check-inputs-v1'),('output','gemini-3.5-homomorphic-check-v1')]:
        p.add_argument('--'+flag,type=Path,default=ROOT/'outputs'/default)
    p.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--prepare-only',action='store_true');mode.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    protected=[args.source_run,args.baseline,args.pilot,args.zero_shot,args.atlas_run,args.historical_run,args.data,args.prepared]
    if args.inputs.resolve()==args.output.resolve() or any(x.resolve() in {args.inputs.resolve(),args.output.resolve()} for x in protected):raise ValueError('Use separate input/output folders')
    manifest=prepare(args,args.prepare_only)
    if args.prepare_only:return 0
    tasks,identity,cache,reusable=plan(args,manifest);engine.plan=lambda _:(tasks,identity,cache,reusable)
    allowed={t['sha256'] for t in tasks}
    def payload(data):
        if api.digest(data) not in allowed:raise ValueError('Unknown sealed request')
        return json.loads(data)
    api.build_payload=payload
    print('Current versus homomorphic_clahe; 12 development images, 2 repeats = 48 fresh tasks. No historical answer reuse.',flush=True)
    print('Same four references, prompt, model and generation settings; only native query photograph pixels change. No maps or boxes sent.',flush=True)
    sys.argv=[sys.argv[0],'--model',manifest['model_requested'],'--seed-run',str(args.historical_run),'--output',str(args.output),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    result=engine.main()
    if result==0 and not args.dry_run:report(args,manifest)
    return result


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
