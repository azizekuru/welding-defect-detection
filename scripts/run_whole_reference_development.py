"""Extend the unchanged atlas-experiment control to all 26 development queries.

Reuse twelve whole_references answers byte-for-byte; request only fourteen more.
No atlas is sent. This remains development, not an independent accuracy test.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import evaluate_pilot as evaluator
import run_reference_atlas as atlas
import run_fewshot_development as expanded
import run_development as engine
import run_gemini_pilot as api

ROOT=Path(__file__).resolve().parents[1]
VARIANT='whole_references'
SAMPLES=expanded.QUERIES
ADDITIONAL=tuple(s for s in SAMPLES if s not in atlas.SAMPLES)


def prepare(args,write=False):
    old_args=argparse.Namespace(baseline=args.baseline,pilot=args.pilot,zero_shot=args.zero_shot,
        data=args.data,inputs=args.atlas_inputs,output=args.seed_run)
    old_manifest=atlas.prepare(old_args,write=False)
    old_tasks,old_identity,old_cache,old_success=atlas.plan(old_args,old_manifest)
    if len(old_tasks)!=24 or len(old_success)!=24:raise ValueError('Complete the original 24-task reference-atlas run first')
    control_tasks=[t for t in old_tasks if t['variant']==VARIANT]
    template=json.loads(control_tasks[0]['path'].read_bytes())
    parts=template['contents'][0]['parts']
    if len([p for p in parts if 'inlineData' in p])!=5 or parts[-3]!={'text':'QUERY PHOTOGRAPH:'}:
        raise ValueError('Expected four whole references and one final query, without atlas')
    if template['generationConfig']!=api.GENERATION:raise ValueError('Generation settings changed')
    seed_index={t['sample_id']:t for t in control_tasks}
    classical=ROOT/'outputs/classical-v2'
    # atlas.prepare verifies all 330 prepared image hashes and all 30 source groups.
    native=json.loads((classical/'preparation_manifest.json').read_bytes())
    photos={r['sample_id']:r for r in native['images'] if r['role']=='variants' and r['variant']=='illumination_clahe'}
    tasks=[];exports=[]
    for sample in SAMPLES:
        row=photos[sample];photo=(classical/row['relative_path']).read_bytes()
        if api.digest(photo)!=row['sha256']:raise ValueError('Prepared query image changed')
        body=copy.deepcopy(template)
        body['contents'][0]['parts'][-2]=atlas.auxiliary.image_part(photo)
        data=json.dumps(body).encode()
        relative=Path('requests')/f'{sample}.{VARIANT}.json';exports.append((relative,data))
        task={'sample_id':sample,'variant':VARIANT,'sha256':api.digest(data),
              'context_sha256':old_identity['context_sha256'],'primary_photo_sha256':api.digest(photo),
              'atlas_sha256':None,'relative_path':relative.as_posix()}
        if sample in seed_index:
            expected={k:v for k,v in seed_index[sample].items() if k!='path'}
            if {k:v for k,v in task.items() if k!='relative_path'}!=expected or data!=seed_index[sample]['path'].read_bytes():
                raise ValueError('Existing control request differs; reuse refused')
        tasks.append(task)
    manifest={'purpose':'26_query_whole_reference_development_inputs','phase':'development',
              'model_requested':old_identity['model_requested'],'prompt':old_identity['prompt'],
              'generation_config':old_identity['generation_config'],'context_sha256':old_identity['context_sha256'],
              'reference_images':old_identity['reference_images'],
              'private_manifest_sha256':old_identity['private_manifest_sha256'],
              'seed_run_config_sha256':api.digest((args.seed_run/'run_config.json').read_bytes()),
              'seed_input_manifest_sha256':api.digest((args.atlas_inputs/'preparation_manifest.json').read_bytes()),
              'baseline_run_config_sha256':api.digest((args.baseline/'run_config.json').read_bytes()),
              'seed_records':[{'sample_id':s,'variant':VARIANT,'sha256':api.digest(old_cache[(s,VARIANT)][0])} for s in atlas.SAMPLES],
              'initial_samples':list(atlas.SAMPLES),'additional_samples':list(ADDITIONAL),'samples':list(SAMPLES),
              'query_labels_supplied':False,'query_region_annotations_supplied':False,'atlas_supplied':False,
              'primary_photo_condition':'illumination_clahe','input_hash_scope':'serialized_api_request_json',
              'images':tasks,'files':[{'relative_path':p.as_posix(),'sha256':api.digest(data)} for p,data in exports]}
    path=args.inputs/'preparation_manifest.json'
    if args.inputs.exists():
        if not path.is_file() or json.loads(path.read_bytes())!=manifest:raise ValueError('Existing inputs differ; create a new versioned folder')
        for relative,data in exports:
            if (args.inputs/relative).read_bytes()!=data:raise ValueError(f'Sealed request changed: {relative}')
        print('VERIFIED: 26 sealed whole-reference requests; initial twelve wire payloads unchanged. No API calls.',flush=True)
    elif write:
        args.inputs.mkdir(parents=True)
        for relative,data in exports:
            target=args.inputs/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print('PREPARED: 26 sealed whole-reference requests; twelve cached answers and fourteen new tasks. No API calls.',flush=True)
    else:raise FileNotFoundError('Run --prepare-only first')
    return manifest,{k:v for k,v in old_cache.items() if k[1]==VARIANT}


def plan(args,manifest,seed):
    tasks=[{**{k:v for k,v in r.items() if k!='relative_path'},'path':args.inputs/r['relative_path']} for r in manifest['images']]
    identity={'purpose':'26_query_fixed_whole_reference_development','phase':'development',
              'model_requested':manifest['model_requested'],'prompt':manifest['prompt'],
              'prompt_sha256':api.digest(manifest['prompt'].encode()),'generation_config':manifest['generation_config'],
              'context_sha256':manifest['context_sha256'],'reference_images':manifest['reference_images'],
              'private_manifest_sha256':manifest['private_manifest_sha256'],
              'ground_truth_supplied':True,'ground_truth_scope':'reference_whole_image_labels_only',
              'query_labels_supplied':False,'query_region_annotations_supplied':False,'atlas_supplied':False,
              'primary_photo_condition':'illumination_clahe','input_hash_scope':'serialized_api_request_json',
              'seed_run_config_sha256':manifest['seed_run_config_sha256'],'seed_records':manifest['seed_records'],
              'preparation_manifest_sha256':api.digest((args.inputs/'preparation_manifest.json').read_bytes()),
              'initial_samples':manifest['initial_samples'],'additional_samples':manifest['additional_samples'],
              'images':[{k:v for k,v in t.items() if k!='path'} for t in tasks]}
    if args.output.exists():
        saved=json.loads((args.output/'run_config.json').read_bytes())
        for k,v in identity.items():
            if saved.get(k)!=v:raise ValueError(f'Resume refused: different {k}')
    existing=engine.load_records(args.output,tasks,identity['model_requested'])
    for pair,(data,_) in seed.items():
        if pair in existing and existing[pair][0]!=data:raise ValueError('Existing answer conflicts with immutable control seed')
    cache={**seed,**existing}
    reusable={k for k,(_,r) in cache.items() if r['status']=='ok'}
    return tasks,identity,cache,reusable


def comparison(args):
    truth=ROOT/'outputs/development/private_manifest.csv'
    previous,_=evaluator.evaluate(args.baseline,truth)
    current,_=evaluator.evaluate(args.output,truth)
    if previous['samples_per_variant']!=26 or current['samples_per_variant']!=26:raise ValueError('Compare the same 26 queries')
    old_config=json.loads((args.baseline/'run_config.json').read_bytes())
    new_config=json.loads((args.output/'run_config.json').read_bytes())
    for k in ('model_requested','reference_images','generation_config','private_manifest_sha256'):
        if old_config[k]!=new_config[k]:raise ValueError(f'Protocol comparison source mismatch: {k}')
    if {t['sample_id'] for t in old_config['images']}!={t['sample_id'] for t in new_config['images']}:raise ValueError('Query sample mismatch')
    variants=[('previous_guidance',v,r) for v,r in previous['variants'].items()]+[('current_guidance','illumination_clahe',current['variants'][VARIANT])]
    lines=['# Matched-sample development protocol comparison','',
        'Same 26 queries, four reference photographs and generation settings. Current guidance is the unchanged atlas-control instruction; no atlas is sent.',
        'Development only. Guidance and request dates differ; the table does not establish that prompt wording caused a change.',
        'The additional fourteen queries contain zero pore-positive and zero deposit-positive images; their false positives matter, but their target-class recall cannot be measured.','',
        '| Guidance | Processing | Pore F1 | Deposit F1 | Discontinuity F1 | Stain F1 | Macro-F1 | Exact sets | Binary accuracy | Balanced binary accuracy |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for protocol,condition,r in variants:
        lines.append('| '+ ' | '.join([protocol,condition,*[f'{r["per_class"][k]["f1"]:.3f}' for k in api.CLASSES],
            f'{r["macro_f1"]:.3f}',f'{r["exact_match_count"]}/26',f'{r["binary"]["accuracy"]:.1%}',f'{r["binary"]["balanced_accuracy"]:.1%}'])+' |')
    folder=args.output/'protocol_comparison';folder.mkdir(exist_ok=True)
    (folder/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (folder/'metrics.json').write_text(json.dumps({'final_test':False,'previous':previous,'current':current},indent=2),encoding='utf-8')
    print('\n'.join(lines[6:]));print(f'Protocol comparison: {folder.resolve()}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=ROOT/'outputs/gemini-3.5-illumination-development-v1')
    parser.add_argument('--pilot',type=Path,default=ROOT/'outputs/gemini-3.5-fewshot-v1')
    parser.add_argument('--zero-shot',type=Path,default=ROOT/'outputs/gemini-3.5-classical-v2-pilot')
    parser.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--seed-run',type=Path,default=ROOT/'outputs/gemini-3.5-reference-atlas-v1')
    parser.add_argument('--atlas-inputs',type=Path,default=ROOT/'outputs/reference-atlas-inputs-v1')
    parser.add_argument('--inputs',type=Path,default=ROOT/'outputs/whole-reference-development-inputs-v1')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/gemini-3.5-whole-reference-development-v1')
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.prepare_only and args.dry_run:raise ValueError('Choose preparation or dry run')
    paths=[args.inputs,args.output,args.baseline,args.pilot,args.zero_shot,args.seed_run,args.atlas_inputs]
    if len({p.resolve() for p in paths})!=len(paths):raise ValueError('Use separate input, output and source folders')
    manifest,seed=prepare(args,write=args.prepare_only)
    if args.prepare_only:return 0
    tasks,identity,cache,reusable=plan(args,manifest,seed)
    engine.plan=lambda _:(tasks,identity,cache,reusable)
    allowed={t['sha256'] for t in tasks}
    def load_payload(data):
        if api.digest(data) not in allowed:raise ValueError('Unknown sealed request')
        return json.loads(data)
    api.build_payload=load_payload
    print('26 development queries; twelve original control answers reused; fourteen new tasks.',flush=True)
    print('Same guidance, four whole references, model and background-correction + CLAHE. No atlas or query labels.',flush=True)
    sys.argv=[sys.argv[0],'--model',identity['model_requested'],'--seed-run',str(args.seed_run),
              '--output',str(args.output),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    result=engine.main()
    if result==0 and not args.dry_run:
        expanded.report(args.output,variants=(VARIANT,),subsets=[('initial_12',atlas.SAMPLES),('additional_14',ADDITIONAL),('all_26',SAMPLES)])
        comparison(args)
    return result


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
