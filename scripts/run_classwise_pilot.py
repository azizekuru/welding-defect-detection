"""One-versus-rest classification with diverse class-specific references.

Eight development queries x four binary questions = 32 requests. No test queries.
"""
import argparse
import json
from pathlib import Path
import sys

import prepare_class_references as bank
import prepare_classical_v2 as prep
import run_auxiliary_check as auxiliary
import run_development as engine
import run_gemini_pilot as api
import evaluate_pilot as evaluator

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=('dev_001','dev_004','dev_006','dev_008','dev_012','dev_013','dev_026','dev_029')
PARSE_MULTILABEL=api.parse_prediction
GENERATION={'temperature':0,'maxOutputTokens':512,'responseMimeType':'application/json',
    'responseJsonSchema':{'type':'object','properties':{'present':{'type':'boolean'}},'required':['present'],'additionalProperties':False}}
DEFINITIONS={k:next(line.split(': ',1)[1].rstrip(';') for line in api.PROMPT.splitlines() if line.startswith('- '+k+':')) for k in api.CLASSES}


def parse_binary(response):
    candidates=response.get('candidates',[])
    if len(candidates)!=1 or candidates[0].get('finishReason')!='STOP':raise ValueError('Incomplete binary response')
    text=''.join(p.get('text','') for p in candidates[0].get('content',{}).get('parts',[]) if not p.get('thought',False))
    value=json.loads(text)
    if not isinstance(value,dict) or set(value)!={'present'} or type(value['present']) is not bool:raise ValueError('Expected exactly one boolean present field')
    return value


def payload(target,references,original,processed):
    instruction=(f'Decide ONLY whether the target class {target} is present in the final QUERY weld. '
        f'Target definition: {DEFINITIONS[target]}. '
        'Other defect classes may coexist, but they are not the target of this request. '
        'Six labelled REFERENCE specimens follow: three target-positive and three target-negative. '
        'Positive references show dataset target rectangles and up to three local patches. '
        'Negative references have no annotation of this target; they may contain other defects. '
        'Reference labels are examples of this dataset, not answers for the query. '
        'Then TWO unmarked views of the SAME QUERY specimen follow: original and background-corrected + CLAHE. '
        'They are complementary views, not two specimens. Inspect the whole query; do not infer a target '
        'from brightness, contrast, reflections, a regular weld ripple or another defect alone. '
        'The query has no annotation rectangles; absence of artificial boxes is not evidence of absence. '
        'Return ONLY {"present": true} or {"present": false} for this target in that one query weld. '
        'A false answer concerns this target only, not overall weld quality.')
    parts=[{'text':instruction}]
    for i,(r,data) in enumerate(references,1):
        parts.extend([{'text':f'Reference {i}: target {target} '+('PRESENT' if r['present'] else 'ABSENT')+' in dataset annotations.'},auxiliary.image_part(data)])
    parts.extend([{'text':'QUERY, original view:'},auxiliary.image_part(original),
                  {'text':'SAME QUERY, background correction + CLAHE view:'},auxiliary.image_part(processed),
                  {'text':f'Return present for {target} in the query only.'}])
    return {'contents':[{'role':'user','parts':parts}],'generationConfig':GENERATION}


def prepare(args,write=False):
    references=bank.prepare(args,write=write)
    classical=prep.verify(ROOT/'outputs/development/images',ROOT/'outputs/classical-v2',prep.load_config(ROOT/'configs/classical_v2.json'))
    index={(r['sample_id'],r['variant']):r for r in classical['images'] if r['role']=='variants'}
    config=json.loads((args.baseline/'run_config.json').read_bytes())
    if config.get('purpose')!='26_query_fixed_whole_reference_development' or config.get('phase')!='development':raise ValueError('Use completed whole-reference 26-query baseline')
    if config['private_manifest_sha256']!=api.digest((ROOT/'outputs/development/private_manifest.csv').read_bytes()):raise ValueError('Development truth changed')
    baseline=engine.load_records(args.baseline,config['images'],config['model_requested'])
    if len(baseline)!=26 or any(r['status']!='ok' for _,r in baseline.values()):raise ValueError('Incomplete baseline')
    exports=[];tasks=[]
    for sample in SAMPLES:
        original=(ROOT/'outputs/classical-v2'/index[(sample,'original')]['relative_path']).read_bytes()
        processed=(ROOT/'outputs/classical-v2'/index[(sample,'illumination_clahe')]['relative_path']).read_bytes()
        for target in api.CLASSES:
            refs=[(r,(args.reference_inputs/r['relative_path']).read_bytes()) for r in references['references'] if r['target']==target]
            if len(refs)!=6 or sum(r['present'] for r,_ in refs)!=3:raise ValueError('Expected balanced class references')
            body=payload(target,refs,original,processed);data=json.dumps(body).encode()
            context=api.digest(json.dumps({'instruction':body['contents'][0]['parts'][0],
                'references':[(r['sha256'],r['present']) for r,_ in refs],'generation_config':GENERATION},sort_keys=True).encode())
            relative=Path('requests')/f'{sample}.{target}.json';exports.append((relative,data))
            tasks.append({'sample_id':sample,'variant':target,'sha256':api.digest(data),'context_sha256':context,
                'original_sha256':api.digest(original),'processed_sha256':api.digest(processed),'relative_path':relative.as_posix()})
    manifest={'purpose':'classwise_reference_development_v1','phase':'development','samples':list(SAMPLES),
        'model_requested':config['model_requested'],'generation_config':GENERATION,'images':tasks,
        'reference_manifest_sha256':api.digest((args.reference_inputs/'preparation_manifest.json').read_bytes()),
        'baseline_config_sha256':api.digest((args.baseline/'run_config.json').read_bytes()),
        'baseline_records':[{'sample_id':s,'sha256':api.digest(baseline[(s,'whole_references')][0])} for s in SAMPLES],
        'private_manifest_sha256':config['private_manifest_sha256'],'query_labels_supplied':False,'query_boxes_supplied':False,
        'files':[{'relative_path':p.as_posix(),'sha256':api.digest(data)} for p,data in exports]}
    path=args.inputs/'preparation_manifest.json'
    if args.inputs.exists():
        if not path.is_file() or json.loads(path.read_bytes())!=manifest:raise ValueError('Prepared pilot differs; do not mix protocols')
        for relative,data in exports:
            if (args.inputs/relative).read_bytes()!=data:raise ValueError('Sealed payload changed')
    elif write:
        args.inputs.mkdir(parents=True)
        for relative,data in exports:
            target=args.inputs/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    else:raise FileNotFoundError('Run --prepare-only first')
    print('VERIFIED/PREPARED: 8 development queries x 4 target-specific binary decisions = 32 new tasks. No test queries or API calls.',flush=True)
    return manifest


def plan(args,manifest):
    tasks=[{**{k:v for k,v in r.items() if k!='relative_path'},'path':args.inputs/r['relative_path']} for r in manifest['images']]
    identity={k:v for k,v in manifest.items() if k not in ('files','images')}
    identity['preparation_manifest_sha256']=api.digest((args.inputs/'preparation_manifest.json').read_bytes())
    identity['images']=[{k:v for k,v in t.items() if k!='path'} for t in tasks]
    if args.output.exists():
        saved=json.loads((args.output/'run_config.json').read_bytes())
        for k,v in identity.items():
            if saved.get(k)!=v:raise ValueError(f'Resume refused: different {k}')
    cache=engine.load_records(args.output,tasks,identity['model_requested'])
    return tasks,identity,cache,{k for k,(_,r) in cache.items() if r['status']=='ok'}


def metrics(truth,predictions):
    per_class={k:evaluator.metrics(evaluator.counts([y[k] for y in truth],[p[k] for p in predictions])) for k in api.CLASSES}
    for c in per_class.values():c['support']=c['tp']+c['fn']
    binary=evaluator.counts([any(y.values()) for y in truth],[any(p.values()) for p in predictions])
    pos=binary['tp']+binary['fn'];neg=binary['tn']+binary['fp'];n=len(truth)
    return {'images':n,'per_class':per_class,'macro_f1':sum(c['f1'] for c in per_class.values())/4,
        'correct_class_decisions':sum(y[k]==p[k] for y,p in zip(truth,predictions) for k in api.CLASSES),
        'exact_sets':sum(y==p for y,p in zip(truth,predictions)),
        'binary':{**binary,'accuracy':(binary['tp']+binary['tn'])/n,
                  'balanced_accuracy':(binary['tp']/pos+binary['tn']/neg)/2 if pos and neg else None}}


def evaluate(args,manifest):
    truth=auxiliary.few.read_truth(ROOT/'outputs/development/private_manifest.csv')
    combined=[];baseline=[];provenance=[]
    for sample in SAMPLES:
        answers={};sources=[]
        for target in api.CLASSES:
            task=next(t for t in manifest['images'] if t['sample_id']==sample and t['variant']==target)
            raw=(args.output/f'{sample}.{target}.json').read_bytes();record=json.loads(raw)
            api.validate_record(record,{k:v for k,v in task.items() if k!='relative_path'},manifest['model_requested'])
            if record['status']!='ok':raise ValueError('Complete all four target answers for every query')
            answers[target]=record['prediction']['present'];sources.append({'target':target,'record_sha256':api.digest(raw)})
        combined.append(answers);provenance.append({'sample_id':sample,'prediction':answers,'derived_from_binary_records':sources})
        raw=(args.baseline/f'{sample}.whole_references.json').read_bytes()
        if api.digest(raw)!=next(r['sha256'] for r in manifest['baseline_records'] if r['sample_id']==sample):raise ValueError('Baseline answer changed')
        old=json.loads(raw)
        if PARSE_MULTILABEL(old['raw_response'])!=old['prediction']:raise ValueError('Invalid baseline response')
        baseline.append(old['prediction'])
    y=[{k:truth[s][k]=='1' for k in api.CLASSES} for s in SAMPLES]
    results={'previous_multilabel':metrics(y,baseline),'classwise_references':metrics(y,combined)}
    folder=args.output/'evaluation';folder.mkdir(exist_ok=True)
    (folder/'combined_predictions.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    (folder/'metrics.json').write_text(json.dumps({'final_test':False,'samples':list(SAMPLES),'results':results},indent=2),encoding='utf-8')
    lines=['# Class-specific development pilot','','Eight previously examined queries only. This is not test accuracy. '
        'The package changes references, binary decision structure and two-view input; no gain can be attributed to one change alone.','',
        '| Method | Pore F1 | Deposit F1 | Discontinuity F1 | Stain F1 | Macro-F1 | Exact sets | Binary accuracy |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,r in results.items():lines.append('| '+' | '.join([name,*[f'{r["per_class"][k]["f1"]:.3f}' for k in api.CLASSES],f'{r["macro_f1"]:.3f}',f'{r["exact_sets"]}/8',f'{r["binary"]["accuracy"]:.1%}'])+' |')
    lines+=['','| Method | Class | Support | TP | FP | FN | Precision | Recall |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,r in results.items():
        for target,c in r['per_class'].items():
            lines.append(f'| {name} | {target} | {c["support"]} | {c["tp"]} | {c["fp"]} | {c["fn"]} | {c["precision"]:.3f} | {c["recall"]:.3f} |')
    (folder/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    summary=json.loads((args.output/'summary.json').read_bytes());summary['accuracy_evaluated']=True;summary['evaluation_directory']='evaluation'
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\n'.join(lines[4:]));print(f'Development report: {folder.resolve()}');return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    p.add_argument('--previous-holdout',type=Path,default=ROOT/'outputs/final-test-v1')
    p.add_argument('--completed-test',type=Path,default=ROOT/'outputs/final-reference-test-v2')
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs/gemini-3.5-whole-reference-development-v1')
    p.add_argument('--reference-inputs',type=Path,default=ROOT/'outputs/class-specific-references-v1')
    p.add_argument('--inputs',type=Path,default=ROOT/'outputs/classwise-pilot-inputs-v1')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/gemini-3.5-classwise-pilot-v1')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--prepare-only',action='store_true');mode.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    paths=[args.data,args.previous_holdout,args.completed_test,args.baseline,args.reference_inputs,args.inputs,args.output]
    if len({x.resolve() for x in paths})!=len(paths):raise ValueError('Use separate data/input/output folders')
    manifest=prepare(args,write=args.prepare_only)
    if args.prepare_only:
        print(f'Reference review: {(args.reference_inputs/"review/index.html").resolve()}');return 0
    api.parse_prediction=parse_binary
    tasks,identity,cache,reusable=plan(args,manifest)
    engine.plan=lambda _:(tasks,identity,cache,reusable)
    allowed={t['sha256'] for t in tasks}
    def load_payload(data):
        if api.digest(data) not in allowed:raise ValueError('Unknown request')
        return json.loads(data)
    api.build_payload=load_payload;engine.evaluate_locally=lambda _:evaluate(args,manifest)
    sys.argv=[sys.argv[0],'--model',manifest['model_requested'],'--seed-run',str(args.baseline),'--output',str(args.output),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    return engine.main()


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
