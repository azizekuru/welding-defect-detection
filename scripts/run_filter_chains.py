"""Eight-query four-reference chain pilot: 16 cached + 16 new answers.

All four eligible pore-positive development queries are included, plus deposit,
stain, discontinuity and two annotation-negative queries. No reference is scored.
"""
import argparse
import json
from pathlib import Path
import sys

import prepare_filter_chains as chains
import run_fewshot_check as few
import run_fewshot_development as expanded
import run_development as engine
import run_gemini_pilot as api

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=('dev_001','dev_003','dev_004','dev_006','dev_008','dev_013','dev_026','dev_029')


def plan(args, check_output=True):
    seed_args=argparse.Namespace(seed_run=args.pilot,output=args.output,model='gemini-3.5-flash-lite')
    base_tasks,base_identity,_,_,refs=expanded.plan(seed_args,args.zero_shot,args.data,check_output=False)
    manifest=chains.prepare(args.prepared,write=False)
    baseline_bytes=(args.baseline/'run_config.json').read_bytes()
    baseline=json.loads(baseline_bytes)
    for field in ('model_requested','prompt','prompt_sha256','generation_config','context_sha256',
                  'reference_images','ground_truth_supplied','ground_truth_scope','query_labels_supplied',
                  'references_native_original_in_both_conditions','private_manifest_sha256'):
        if baseline.get(field)!=base_identity[field]:
            raise ValueError(f'Completed baseline uses different {field}')
    expected=[{k:v for k,v in t.items() if k!='path'} for t in base_tasks]
    if baseline.get('images')!=expected:
        raise ValueError('Expected unchanged 26-query baseline')
    all_records=engine.load_records(args.baseline,base_tasks,base_identity['model_requested'])
    if len(all_records)!=52 or any(r['status']!='ok' for _,r in all_records.values()):
        raise ValueError('The 26-query baseline must be complete')
    index={(r['sample_id'],r['variant']):r for r in manifest['images']}
    tasks=[];seed={}
    for sample in SAMPLES:
        for variant in chains.VARIANTS:
            r=index[(sample,variant)]
            task={'sample_id':sample,'variant':variant,'sha256':r['sha256'],
                  'context_sha256':base_identity['context_sha256'],'path':args.prepared/r['relative_path']}
            tasks.append(task)
            if variant in few.VARIANTS:
                data,record=all_records[(sample,variant)]
                api.validate_record(record,task,base_identity['model_requested'])
                seed[(sample,variant)]=(data,record)
    identity={**base_identity,'purpose':'eight_query_fixed_reference_filter_chain_diagnostic',
              'images':[{k:v for k,v in t.items() if k!='path'} for t in tasks],
              'query_ids':list(SAMPLES),'processing_settings':manifest['settings'],
              'chain_manifest_sha256':api.digest((args.prepared/'preparation_manifest.json').read_bytes()),
              'seed_config_sha256':api.digest(baseline_bytes),
              'seed_records':[{'sample_id':k[0],'variant':k[1],'record_sha256':api.digest(data)} for k,(data,_) in sorted(seed.items())]}
    if check_output and args.output.exists():
        saved=json.loads((args.output/'run_config.json').read_bytes())
        for k,v in identity.items():
            if saved.get(k)!=v:raise ValueError(f'Resume refused: different {k}')
    existing=engine.load_records(args.output,tasks,base_identity['model_requested']) if check_output else {}
    for k,(data,_) in seed.items():
        if k in existing and existing[k][0]!=data:raise ValueError('Cached baseline response conflict')
    cache={**seed,**existing}
    reusable={k for k,(_,r) in cache.items() if r['status']=='ok'}
    return tasks,identity,cache,reusable,refs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=ROOT/'outputs/gemini-3.5-fewshot-development-v1')
    parser.add_argument('--pilot',type=Path,default=ROOT/'outputs/gemini-3.5-fewshot-v1')
    parser.add_argument('--zero-shot',type=Path,default=ROOT/'outputs/gemini-3.5-classical-v2-pilot')
    parser.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--prepared',type=Path,default=ROOT/'outputs/filter-chains-v1')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/gemini-3.5-filter-chains-v1')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.output.resolve() in {p.resolve() for p in (args.baseline,args.pilot,args.zero_shot,args.prepared)}:
        raise ValueError('Keep new outputs separate from prior runs and preparation')
    tasks,identity,cache,reusable,refs=plan(args)
    engine.plan=lambda _:(tasks,identity,cache,reusable)
    api.build_payload=few.payload_builder(refs)
    print('Eight development queries, four conditions: original, CLAHE, bilateral -> CLAHE, bilateral -> CLAHE -> unsharp.',flush=True)
    print('Same four original references and instructions. Sixteen baseline responses reused; sixteen new tasks.',flush=True)
    sys.argv=[sys.argv[0],'--model',identity['model_requested'],'--seed-run',str(args.baseline),
              '--output',str(args.output),'--timeout','300']
    if args.dry_run:sys.argv.append('--dry-run')
    return engine.main()


if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,OSError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
