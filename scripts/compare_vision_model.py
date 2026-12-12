"""List provider model IDs, then compare one selected Gemini model on fixed dev inputs.

--list sends metadata GET requests only. --model sends eight unchanged development
requests; no test queries. No key is logged. Existing successful responses resume.
"""
import argparse
import getpass
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import warnings

import run_gemini_pilot as api
import run_development as engine
import run_classwise_pilot as classwise

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=classwise.SAMPLES


def list_models(key,opener=urllib.request.urlopen):
    models=[];token=None;seen=set();pages=0
    while True:
        params={'pageSize':100}
        if token:params['pageToken']=token
        request=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models?'+urllib.parse.urlencode(params),
                                      headers={'x-goog-api-key':key},method='GET')
        with opener(request,timeout=60) as response:body=json.loads(response.read().decode('utf-8'))
        page=body.get('models')
        if not isinstance(page,list) or any(not isinstance(m,dict) or not isinstance(m.get('name'),str) for m in page):raise ValueError('Invalid models response')
        models.extend(page);pages+=1;token=body.get('nextPageToken')
        if not token:break
        if not isinstance(token,str) or token in seen or pages>=10:raise ValueError('Unexpected or repeated pagination token')
        seen.add(token)
    if len({m['name'] for m in models})!=len(models):raise ValueError('Duplicate model IDs')
    return {'purpose':'provider_model_metadata','pages':pages,'models':models,
            'generation_requests':0,'image_uploads':0,'quota_verified':False,'image_input_verified':False}


def context(args):
    config=json.loads((args.baseline/'run_config.json').read_bytes())
    if config.get('purpose')!='26_query_fixed_whole_reference_development' or config.get('phase')!='development':raise ValueError('Use the 26-query whole-reference baseline')
    if args.model==config['model_requested']:raise ValueError('Choose a different model; baseline answers already exist')
    truth=ROOT/'outputs/development/private_manifest.csv'
    if api.digest(truth.read_bytes())!=config['private_manifest_sha256']:raise ValueError('Development truth changed')
    all_records=engine.load_records(args.baseline,config['images'],config['model_requested'])
    if len(all_records)!=26 or any(r['status']!='ok' for _,r in all_records.values()):raise ValueError('Incomplete baseline')
    budget=getattr(args,'max_output_tokens',None)
    generation=json.loads(json.dumps(config['generation_config']))
    prepared=None;exports=[]
    if budget is not None:
        if not 2048<=budget<=65536:raise ValueError('Output token limit must be between 2048 and 65536')
        generation['maxOutputTokens']=budget
        prepared=ROOT/'outputs'/f'model-check-inputs-{args.model}-tokens{budget}-v1'
    tasks=[];baseline=[]
    for sample in SAMPLES:
        old=next(t for t in config['images'] if t['sample_id']==sample and t['variant']=='whole_references')
        path=args.inputs/'requests'/f'{sample}.whole_references.json'
        data=path.read_bytes()
        if api.digest(data)!=old['sha256'] or json.dumps(json.loads(data)).encode()!=data:raise ValueError('Source wire payload changed')
        body=json.loads(data)
        if body['generationConfig']!=config['generation_config'] or sum('inlineData' in p for p in body['contents'][0]['parts'])!=5:raise ValueError('Wrong source protocol')
        if prepared is not None:
            body['generationConfig']=generation
            changed=json.dumps(body).encode()
            relative=Path('requests')/f'{sample}.whole_references.json'
            exports.append((relative,changed));path=prepared/relative
            task={**old,'sha256':api.digest(changed),
                'context_sha256':api.digest(json.dumps({'source_context':old['context_sha256'],
                    'generation_config':generation},sort_keys=True).encode()),'source_input_sha256':old['sha256'],'path':path}
        else:task={**old,'path':path}
        tasks.append(task)
        baseline.append({'sample_id':sample,'record_sha256':api.digest(all_records[(sample,'whole_references')][0])})
    if prepared is not None:
        manifest={'purpose':'model_output_budget_development_inputs','model_requested':args.model,
            'generation_config':generation,'source_config_sha256':api.digest((args.baseline/'run_config.json').read_bytes()),
            'images':[{k:v for k,v in t.items() if k!='path'} for t in tasks],
            'files':[{'relative_path':p.as_posix(),'sha256':api.digest(b)} for p,b in exports]}
        manifest_path=prepared/'preparation_manifest.json'
        if prepared.exists():
            if not manifest_path.is_file() or json.loads(manifest_path.read_bytes())!=manifest:raise ValueError('Prepared budget protocol changed')
            for relative,data in exports:
                if (prepared/relative).read_bytes()!=data:raise ValueError('Prepared budget payload changed')
        elif getattr(args,'prepare_only',False):
            prepared.mkdir(parents=True)
            for relative,data in exports:
                target=prepared/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
            manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        else:raise FileNotFoundError('Prepare the new budget protocol with --prepare-only first')
        print(f'VERIFIED/PREPARED: same eight visual inputs and instructions; maxOutputTokens={budget}. Separate protocol; no old-budget answers reused.',flush=True)
    identity={'purpose':'fixed_input_model_development_comparison','phase':'development','model_requested':args.model,
        'baseline_model':config['model_requested'],'prompt':config['prompt'],'generation_config':generation,
        'reference_images':config['reference_images'],'private_manifest_sha256':config['private_manifest_sha256'],
        'baseline_config_sha256':api.digest((args.baseline/'run_config.json').read_bytes()),'baseline_records':baseline,
        'query_labels_supplied':False,'query_annotations_supplied':False,
        'input_hash_scope':'serialized_api_request_json','images':[{k:v for k,v in t.items() if k!='path'} for t in tasks]}
    if budget is not None:
        identity['baseline_generation_config']=config['generation_config']
        identity['preparation_manifest_sha256']=api.digest((prepared/'preparation_manifest.json').read_bytes())
        identity['comparison_limitation']='Visual inputs, references and prompt unchanged; candidate output-token cap differs to prevent reasoning truncation. Not a strictly identical-generation-settings model comparison.'
    if args.output.exists():
        saved=json.loads((args.output/'run_config.json').read_bytes())
        for k,v in identity.items():
            if saved.get(k)!=v:raise ValueError(f'Resume refused: different {k}')
    cache=engine.load_records(args.output,tasks,args.model)
    return tasks,identity,cache,{k for k,(_,r) in cache.items() if r['status']=='ok'}


def score(args,identity):
    truth=classwise.auxiliary.few.read_truth(ROOT/'outputs/development/private_manifest.csv')
    baseline_config=json.loads((args.baseline/'run_config.json').read_bytes())
    if api.digest((args.baseline/'run_config.json').read_bytes())!=identity['baseline_config_sha256']:raise ValueError('Baseline protocol changed')
    rows={name:[] for name in ('baseline','candidate')}
    for sample in SAMPLES:
        old_raw=(args.baseline/f'{sample}.whole_references.json').read_bytes()
        if api.digest(old_raw)!=next(r['record_sha256'] for r in identity['baseline_records'] if r['sample_id']==sample):raise ValueError('Baseline changed')
        task=next(t for t in identity['images'] if t['sample_id']==sample)
        for name,raw,model in [('baseline',old_raw,identity['baseline_model']),
            ('candidate',(args.output/f'{sample}.whole_references.json').read_bytes(),args.model)]:
            expected=next(t for t in baseline_config['images'] if t['sample_id']==sample) if name=='baseline' else task
            record=json.loads(raw);api.validate_record(record,expected,model)
            if record['status']!='ok':raise ValueError('Complete every comparison task')
            rows[name].append(record['prediction'])
    y=[{k:truth[s][k]=='1' for k in api.CLASSES} for s in SAMPLES]
    results={name:classwise.metrics(y,p) for name,p in rows.items()}
    folder=args.output/'evaluation';folder.mkdir(exist_ok=True)
    (folder/'metrics.json').write_text(json.dumps({'final_test':False,'baseline_model':identity['baseline_model'],
        'candidate_model':args.model,'candidate_generation_config':identity['generation_config'],
        'baseline_generation_config':baseline_config['generation_config'],'results':results},indent=2),encoding='utf-8')
    comparison_note=identity.get('comparison_limitation','Identical serialized request bodies and settings; model ID and request time differ.')
    lines=['# Fixed-input model comparison','','Eight selected development images, not test accuracy. '+comparison_note,'',
        '| Model | Pore F1 | Deposit F1 | Discontinuity F1 | Stain F1 | Macro-F1 | Exact sets | Binary accuracy |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,r in results.items():lines.append('| '+' | '.join([identity['baseline_model'] if name=='baseline' else args.model,
        *[f'{r["per_class"][k]["f1"]:.3f}' for k in api.CLASSES],f'{r["macro_f1"]:.3f}',f'{r["exact_sets"]}/8',f'{r["binary"]["accuracy"]:.1%}'])+' |')
    (folder/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    summary=json.loads((args.output/'summary.json').read_bytes());summary['accuracy_evaluated']=True
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\n'.join(lines[4:]));print(f'Model comparison: {folder.resolve()}');return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--list',action='store_true');mode.add_argument('--model')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--max-output-tokens',type=int)
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs/gemini-3.5-whole-reference-development-v1')
    p.add_argument('--inputs',type=Path,default=ROOT/'outputs/whole-reference-development-inputs-v1')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.prepare_only and (args.dry_run or args.list):raise ValueError('Use --prepare-only with --model only')
    if args.list:
        if args.dry_run:
            print('DRY RUN: model metadata listing only; no key read, GET request, image upload or generation.');return 0
        key=os.environ.get('GEMINI_API_KEY','').strip()
        if not key:
            with warnings.catch_warnings():
                warnings.simplefilter('error',getpass.GetPassWarning)
                key=getpass.getpass('Gemini API key (hidden; paste here, then Enter): ').strip()
        if not key:raise ValueError('Missing key')
        try:result=list_models(key)
        except urllib.error.HTTPError as exc:
            print(f'Model listing failed: HTTP {exc.code}. No generation requests sent.');return 1
        except (OSError,ValueError) as exc:
            print('Model listing failed: '+str(exc).replace(key,'[REDACTED]'));return 1
        folder=ROOT/'outputs/model-discovery';folder.mkdir(exist_ok=True)
        (folder/'models.json').write_text(json.dumps(result,indent=2).replace(key,'[REDACTED]'),encoding='utf-8')
        print('generateContent model metadata (listing does not verify image input, free quota or successful access):')
        for m in result['models']:
            if 'generateContent' in m.get('supportedGenerationMethods',[]):print(m['name'].removeprefix('models/')+' | '+m.get('displayName',''))
        print(f'Metadata: {(folder/"models.json").resolve()}');return 0
    if not re.fullmatch(r'gemini-[a-zA-Z0-9._-]+',args.model):raise ValueError('This comparison runner currently expects a Gemini API model ID')
    suffix=f'-tokens{args.max_output_tokens}' if args.max_output_tokens is not None else ''
    args.output=args.output or ROOT/'outputs'/f'model-check-{args.model}{suffix}-v1'
    if args.output.resolve() in (args.baseline.resolve(),args.inputs.resolve()):raise ValueError('Use a separate output folder')
    tasks,identity,cache,reusable=context(args)
    if args.prepare_only:
        print('Preparation only. No key read and no API calls.');return 0
    engine.plan=lambda _:(tasks,identity,cache,reusable)
    allowed={t['sha256'] for t in tasks}
    def body(data):
        if api.digest(data) not in allowed:raise ValueError('Unknown sealed input')
        return json.loads(data)
    api.build_payload=body;engine.evaluate_locally=lambda _:score(args,identity)
    sys.argv=[sys.argv[0],'--model',args.model,'--seed-run',str(args.baseline),'--output',str(args.output),'--timeout','300','--interval','15']
    if args.dry_run:sys.argv.append('--dry-run')
    return engine.main()


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError,getpass.GetPassWarning) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
