"""Fresh 2x2 processing diagnostic with two exact-request repeats per cell.

Six previously examined development queries, 4 conditions, 2 repeats = 48 tasks.
No historical response reuse. Request order is fixed and interleaved.
"""
import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import random
import sys

import prepare_classical_refinement as refinement
import run_classical_refinement_check as previous
import run_development as engine
import run_gemini_pilot as api
import evaluate_pilot as evaluator

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=('dev_008','dev_009','dev_012','dev_013','dev_029','dev_030')
CELLS=(('current',1.0,2.0),('half_correction',0.5,2.0),('full_soft_clahe',1.0,1.0),('half_soft_clahe',0.5,1.0))
REPEATS=(1,2)
ORDER_SEED=4641312


def prepare(args,write=False):
    old_args=argparse.Namespace(source_run=args.source_run,baseline=args.baseline,pilot=args.pilot,
        zero_shot=args.zero_shot,atlas_run=args.atlas_run,data=args.data,
        prepared=ROOT/'outputs/classical-refinement-v3',inputs=ROOT/'outputs/classical-refinement-check-inputs-v1',
        output=args.historical_run)
    with contextlib.redirect_stdout(io.StringIO()):
        old_manifest,old_seed=previous.prepare(old_args,write=False)
        old_tasks,old_identity,historical,ok=previous.plan(old_args,old_manifest,old_seed)
    if len(ok)!=24:raise ValueError('Complete the previous twelve-query refinement check first')
    original_config=json.loads((ROOT/'configs/classical_refinement_v3.json').read_bytes())
    config=copy.deepcopy(original_config)
    config['variants'].append({'name':'full_soft_clahe','gain':1.0,'clip_limit':1.0,'bilateral':False})
    exports=[];task_lookup={};historical_hashes=[]
    context=api.digest(json.dumps({'source_context':old_identity['context_sha256'],
        'cells':CELLS,'repeats':REPEATS,'samples':SAMPLES,'order_seed':ORDER_SEED},sort_keys=True).encode())
    for sample in SAMPLES:
        source=next(t for t in old_tasks if t['sample_id']==sample and t['variant']==previous.CONTROL)
        body=json.loads(source['path'].read_bytes())
        original=refinement.prep.load_image(ROOT/'outputs/development/images'/f'{sample}.png')
        variants,_,_=refinement.transform(original,config)
        for cell,gain,clip in CELLS:
            png=refinement.prep.encode(variants[cell]);exports.append((Path('variants')/cell/f'{sample}.png',png))
            if cell!='full_soft_clahe':
                if png!=(old_args.prepared/'variants'/cell/f'{sample}.png').read_bytes():raise ValueError('Existing processing cell changed')
            request=copy.deepcopy(body);request['contents'][0]['parts'][-2]=previous.auxiliary.image_part(png)
            data=json.dumps(request).encode()
            if cell=='current' and data!=source['path'].read_bytes():raise ValueError('Current request differs from the historical control')
            for repeat in REPEATS:
                variant=f'{cell}_r{repeat}';relative=Path('requests')/f'{sample}.{variant}.json'
                exports.append((relative,data))
                task_lookup[(sample,cell,repeat)]={'sample_id':sample,'variant':variant,'condition':cell,
                    'repeat':repeat,'sha256':api.digest(data),'context_sha256':context,
                    'primary_photo_sha256':api.digest(png),'relative_path':relative.as_posix()}
        historical_hashes.append({'sample_id':sample,
            'control_record_sha256':api.digest(historical[(sample,previous.CONTROL)][0]),
            'half_soft_record_sha256':api.digest(historical[(sample,previous.CANDIDATE)][0])})
    # Each round contains all cells. Shuffle subjects and cell order, without
    # putting all full-strength or all first-image requests into a single block.
    rng=random.Random(ORDER_SEED);tasks=[]
    for repeat in REPEATS:
        samples=list(SAMPLES);rng.shuffle(samples)
        for sample in samples:
            cells=[c[0] for c in CELLS];rng.shuffle(cells)
            tasks.extend(task_lookup[(sample,cell,repeat)] for cell in cells)
    manifest={'purpose':'processing_factorial_repeat_inputs_v1','phase':'development',
        'samples':list(SAMPLES),'cells':[{'condition':n,'correction_gain':g,'clahe_clip':c} for n,g,c in CELLS],
        'repeats':list(REPEATS),'order_seed':ORDER_SEED,'historical_answers_reused':False,
        'model_requested':old_identity['model_requested'],'prompt':old_identity['prompt'],
        'generation_config':old_identity['generation_config'],'reference_images':old_identity['reference_images'],
        'context_sha256':context,'private_manifest_sha256':old_identity['private_manifest_sha256'],
        'processing_config':config,'historical_config_sha256':api.digest((args.historical_run/'run_config.json').read_bytes()),
        'historical_records':historical_hashes,'query_labels_supplied':False,'query_annotations_supplied':False,
        'images':tasks,'files':[{'relative_path':p.as_posix(),'sha256':api.digest(b)} for p,b in exports]}
    path=args.inputs/'preparation_manifest.json'
    if args.inputs.exists():
        if not path.is_file() or json.loads(path.read_bytes())!=manifest:raise ValueError('Prepared factorial protocol differs')
        for relative,data in exports:
            if (args.inputs/relative).read_bytes()!=data:raise ValueError('Prepared factorial input changed')
    elif write:
        args.inputs.mkdir(parents=True)
        for relative,data in exports:
            target=args.inputs/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    else:raise FileNotFoundError('Run --prepare-only first')
    print('VERIFIED/PREPARED: 6 development queries x 4 processing cells x 2 repeats = 48 fresh tasks; historical answers are not reused. No API calls.',flush=True)
    return manifest


def plan(args,manifest):
    tasks=[{**{k:v for k,v in r.items() if k!='relative_path'},'path':args.inputs/r['relative_path']} for r in manifest['images']]
    identity={k:v for k,v in manifest.items() if k not in ('files','images')}
    identity['purpose']='processing_factorial_repeat_development_v1'
    identity['ground_truth_supplied']=True
    identity['ground_truth_scope']='four fixed reference whole-image labels only'
    identity['input_hash_scope']='serialized_api_request_json'
    identity['preparation_manifest_sha256']=api.digest((args.inputs/'preparation_manifest.json').read_bytes())
    identity['images']=[{k:v for k,v in t.items() if k!='path'} for t in tasks]
    if args.output.exists():
        saved=json.loads((args.output/'run_config.json').read_bytes())
        for k,v in identity.items():
            if saved.get(k)!=v:raise ValueError(f'Resume refused: different {k}')
    cache=engine.load_records(args.output,tasks,identity['model_requested'])
    return tasks,identity,cache,{k for k,(_,r) in cache.items() if r['status']=='ok'}


def report(args,manifest):
    truth_path=ROOT/'outputs/development/private_manifest.csv'
    if api.digest(truth_path.read_bytes())!=manifest['private_manifest_sha256']:raise ValueError('Development truth changed')
    truth=previous.auxiliary.few.read_truth(truth_path)
    summary,_=evaluator.evaluate(args.output,truth_path)
    records={}
    for task in manifest['images']:
        record=json.loads((args.output/f'{task["sample_id"]}.{task["variant"]}.json').read_bytes())
        api.validate_record(record,{k:v for k,v in task.items() if k!='relative_path'},manifest['model_requested'])
        if record['status']!='ok':raise ValueError('Complete all 48 logical tasks; do not omit failures')
        records[(task['sample_id'],task['condition'],task['repeat'])]=record
    if len(records)!=48:raise ValueError('Expected complete 6 x 4 x 2 matrix')
    repeatability={};averages={}
    for cell,_,_ in CELLS:
        differing={k:[] for k in api.CLASSES};changed=[]
        for sample in SAMPLES:
            a=records[(sample,cell,1)]['prediction'];b=records[(sample,cell,2)]['prediction']
            if a!=b:changed.append(sample)
            for k in api.CLASSES:
                if a[k]!=b[k]:differing[k].append(sample)
        repeatability[cell]={'changed_images':changed,'changed_class_decisions':sum(len(s) for s in differing.values()),
            'class_decision_pairs':24,'per_class_changed_images':differing,
            'identical_request_sha256_verified':all(records[(s,cell,1)]['sha256']==records[(s,cell,2)]['sha256'] for s in SAMPLES)}
        averages[cell]={
            'macro_f1_mean':sum(summary['variants'][f'{cell}_r{r}']['macro_f1'] for r in REPEATS)/2,
            'exact_sets_each_repeat':[summary['variants'][f'{cell}_r{r}']['exact_match_count'] for r in REPEATS],
            'macro_f1_each_repeat':[summary['variants'][f'{cell}_r{r}']['macro_f1'] for r in REPEATS]}
    contrasts={}
    for name,a,b in [('gain_at_clip2','current','half_correction'),('gain_at_clip1','full_soft_clahe','half_soft_clahe'),
                     ('clip_at_gain1','current','full_soft_clahe'),('clip_at_gain_half','half_correction','half_soft_clahe')]:
        contrasts[name]={'higher_setting':a,'lower_setting':b,
            'macro_f1_delta_each_repeat':[summary['variants'][f'{a}_r{r}']['macro_f1']-summary['variants'][f'{b}_r{r}']['macro_f1'] for r in REPEATS]}
    historical_changes={}
    for cell,old_variant,hash_field in [('current',previous.CONTROL,'control_record_sha256'),
                                      ('half_soft_clahe',previous.CANDIDATE,'half_soft_record_sha256')]:
        historical_changes[cell]={}
        for repeat in REPEATS:
            changed=0
            for sample in SAMPLES:
                raw=(args.historical_run/f'{sample}.{old_variant}.json').read_bytes()
                if api.digest(raw)!=next(r[hash_field] for r in manifest['historical_records'] if r['sample_id']==sample):raise ValueError('Historical record changed')
                old=json.loads(raw)
                if api.parse_prediction(old['raw_response'])!=old['prediction']:raise ValueError('Historical response invalid')
                changed+=sum(old['prediction'][k]!=records[(sample,cell,repeat)]['prediction'][k] for k in api.CLASSES)
            historical_changes[cell][f'repeat_{repeat}_class_disagreements']=changed
    supports={k:sum(truth[s][k]=='1' for s in SAMPLES) for k in api.CLASSES}
    versions=sorted({str(r.get('returned_model_version')) for r in records.values()})
    lines=['# Processing factors and observed response repeatability','',
        'Six selected, repeatedly examined development images; no independent test or significance claim. '
        'All 48 responses are fresh. Each repeated pair has identical API payload bytes and settings. '
        'Two repeats measure observed disagreement here, not a reliable population variance estimate.','',
        '| Condition | Gain | CLAHE clip | Macro-F1 r1 | Macro-F1 r2 | Mean Macro-F1 | Exact sets r1 / r2 | Changed images between repeats | Changed class decisions |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |']
    for cell,gain,clip in CELLS:
        a=averages[cell];v=repeatability[cell]
        lines.append(f'| {cell} | {gain} | {clip} | {a["macro_f1_each_repeat"][0]:.3f} | {a["macro_f1_each_repeat"][1]:.3f} | '
            f'{a["macro_f1_mean"]:.3f} | {a["exact_sets_each_repeat"][0]}/6 / {a["exact_sets_each_repeat"][1]}/6 | {len(v["changed_images"])}/6 | {v["changed_class_decisions"]}/24 |')
    lines+=['','## One-factor contrasts','','Positive delta means the higher setting scored higher in that repeat; negative means the lower setting scored higher.',
        '', '| Contrast | Higher minus lower | Delta Macro-F1 r1 | Delta Macro-F1 r2 |','| --- | --- | ---: | ---: |']
    for name,c in contrasts.items():lines.append(f'| {name} | {c["higher_setting"]} - {c["lower_setting"]} | {c["macro_f1_delta_each_repeat"][0]:+.3f} | {c["macro_f1_delta_each_repeat"][1]:+.3f} |')
    lines+=['','Class support per repeat: '+json.dumps(supports),
        '','See evaluation/evaluation.md for per-class TP/FP/FN, precision, recall and F1 for every repeat. '
        'Averaging two repeat scores does not create twelve independent images. Binary balanced accuracy is unstable with one negative image. '
        'Inspect both recall and false positives; do not select a filter from a single favorable score.',
        '', 'Returned model versions: '+json.dumps(versions),
        '', 'Historical control disagreements (same bytes, earlier request dates): '+json.dumps(historical_changes)]
    folder=args.output/'factorial_report';folder.mkdir(exist_ok=True)
    (folder/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (folder/'metrics.json').write_text(json.dumps({'final_test':False,'summary':summary,'supports':supports,
        'repeatability':repeatability,'condition_averages':averages,'one_factor_contrasts':contrasts,
        'historical_disagreements':historical_changes,'returned_model_versions':versions},indent=2),encoding='utf-8')
    print('\n'.join(lines[4:10]));print(f'Factor/repeatability report: {folder.resolve()}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,default=ROOT/'outputs/gemini-3.5-whole-reference-development-v1')
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs/gemini-3.5-illumination-development-v1')
    p.add_argument('--pilot',type=Path,default=ROOT/'outputs/gemini-3.5-fewshot-v1')
    p.add_argument('--zero-shot',type=Path,default=ROOT/'outputs/gemini-3.5-classical-v2-pilot')
    p.add_argument('--atlas-run',type=Path,default=ROOT/'outputs/gemini-3.5-reference-atlas-v1')
    p.add_argument('--historical-run',type=Path,default=ROOT/'outputs/gemini-3.5-classical-refinement-check-v1')
    p.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    p.add_argument('--inputs',type=Path,default=ROOT/'outputs/processing-factorial-inputs-v1')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/gemini-3.5-processing-factorial-v1')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--prepare-only',action='store_true');mode.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    protected=[args.source_run,args.baseline,args.pilot,args.zero_shot,args.atlas_run,args.historical_run,args.data]
    if args.inputs.resolve()==args.output.resolve() or any(x.resolve() in {args.inputs.resolve(),args.output.resolve()} for x in protected):raise ValueError('Use separate inputs/output folders')
    manifest=prepare(args,write=args.prepare_only)
    if args.prepare_only:return 0
    tasks,identity,cache,reusable=plan(args,manifest)
    engine.plan=lambda _:(tasks,identity,cache,reusable)
    allowed={t['sha256'] for t in tasks}
    def payload(data):
        if api.digest(data) not in allowed:raise ValueError('Unknown sealed request')
        return json.loads(data)
    api.build_payload=payload
    print('Six development queries, 2x2 processing factors, two fresh repeats: 48 new tasks. No historical answers reused.',flush=True)
    print('The requested model, four references, prompt, native image size and generation settings remain fixed.',flush=True)
    sys.argv=[sys.argv[0],'--model',manifest['model_requested'],'--seed-run',str(args.historical_run),'--output',str(args.output),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    result=engine.main()
    if result==0 and not args.dry_run:report(args,manifest)
    return result


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
