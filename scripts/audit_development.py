"""Consolidate saved 26-image results and render HUMAN-ONLY error evidence.

No API calls. Manual query rectangles appear in this offline report only.
Never send these sheets to an LLM as query inputs.
"""
import argparse
import csv
import html
import json
import math
from pathlib import Path

import cv2
import numpy as np

import evaluate_pilot as evaluator
import prepare_classical_v2 as prep
import prepare_filter_chains as chains
import run_gemini_pilot as api
import run_development as engine
import run_fewshot_check as few

ROOT=Path(__file__).resolve().parents[1]
VARIANTS=('original','clahe','bilateral_clahe','illumination_clahe')
COLORS={'pore':(30,70,220),'deposit':(0,170,190),'discontinuity':(210,130,0),'stain':(180,50,170)}


def table(headers,rows):
    esc=lambda v:html.escape(str(v))
    return '<table><thead><tr>'+''.join('<th>'+esc(v)+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'


def sheet(sample,images,boxes):
    h,w=images['original'].shape
    canvas=np.full((750,1400,3),247,np.uint8)
    cv2.putText(canvas,f'{sample} - HUMAN REVIEW ONLY - manual rectangles below',(20,28),0,.65,(25,25,120),1,cv2.LINE_AA)
    panels=[('Original + dataset rectangles',images['original']),*[(v,images[v]) for v in VARIANTS]]
    for i,(title,image) in enumerate(panels):
        left=20+(i%2)*690;top=60+(i//2)*210
        cv2.putText(canvas,title,(left,top),0,.55,(25,25,25),1,cv2.LINE_AA)
        factor=min(4,650//w,165//h)
        if factor<1:raise ValueError('Image too large for fixed review sheet')
        shown=cv2.cvtColor(cv2.resize(image,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
        if i==0:
            for b in boxes:
                x1,y1,x2,y2=b['box']
                cv2.rectangle(shown,(int(x1*factor),int(y1*factor)),(min(shown.shape[1]-1,int(x2*factor)),min(shown.shape[0]-1,int(y2*factor))),COLORS[b['label']],1)
        canvas[top+15:top+15+shown.shape[0],left:left+shown.shape[1]]=shown
    for i,(label,color) in enumerate(COLORS.items()):
        cv2.rectangle(canvas,(20+i*335,700),(38+i*335,718),color,-1)
        cv2.putText(canvas,label,(47+i*335,716),0,.6,(25,25,25),1,cv2.LINE_AA)
    return prep.encode(canvas)


def run(args):
    truth_path=ROOT/'outputs/development/private_manifest.csv'
    truth=few.read_truth(truth_path)
    config=json.loads((args.run/'run_config.json').read_bytes())
    if config.get('purpose')!='26_query_fixed_reference_illumination_development' or config.get('phase')!='development':
        raise ValueError('Use the completed 26-image four-condition development run')
    if config['private_manifest_sha256']!=api.digest(truth_path.read_bytes()):raise ValueError('Ground-truth identity changed')
    tasks=config['images'];records=engine.load_records(args.run,tasks,config['model_requested'])
    samples=sorted({t['sample_id'] for t in tasks})
    if len(samples)!=26 or {t['variant'] for t in tasks}!=set(VARIANTS) or len(records)!=104:
        raise ValueError('Expected 26 matched queries and 104 valid records')
    if set(samples)&set(few.REFERENCES) or any(r['status']!='ok' for _,r in records.values()):raise ValueError('Incomplete run or reference/query overlap')
    summary,errors=evaluator.evaluate(args.run,truth_path)
    classical=prep.verify(ROOT/'outputs/development/images',ROOT/'outputs/classical-v2',prep.load_config(ROOT/'configs/classical_v2.json'))
    chain=chains.prepare(ROOT/'outputs/filter-chains-v1',write=False)
    index={(r['sample_id'],r['variant']):ROOT/'outputs/classical-v2'/r['relative_path'] for r in classical['images'] if r['role']=='variants'}
    index.update({(r['sample_id'],r['variant']):ROOT/'outputs/filter-chains-v1'/r['relative_path'] for r in chain['images']})
    for t in tasks:
        if api.digest(index[(t['sample_id'],t['variant'])].read_bytes())!=t['sha256']:raise ValueError('Model input pixels changed')
    details=[];exports=[];annotation_sources=[]
    inspect_ids=samples+list(few.REFERENCES)
    for sample in inspect_ids:
        original=prep.load_image(ROOT/'outputs/development/images'/f'{sample}.png')
        source=args.data/truth[sample]['source_image']
        decoded=cv2.imdecode(np.frombuffer(source.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
        if api.digest(source.read_bytes())!=truth[sample]['source_sha256'] or not np.array_equal(decoded,original):
            raise ValueError('Original source identity mismatch')
        raw=source.with_suffix('.json').read_bytes();annotation=json.loads(raw);boxes=[]
        h,w=original.shape
        for shape in annotation['shapes']:
            pts=np.asarray(shape['points'],float)
            if shape.get('shape_type')!='rectangle' or shape['label'] not in COLORS or pts.shape!=(2,2) or not np.isfinite(pts).all():raise ValueError('Unsupported annotation')
            lo=pts.min(axis=0);hi=pts.max(axis=0)
            if (lo<0).any() or hi[0]>w or hi[1]>h or (hi<=lo).any():raise ValueError('Annotation outside decoded pixels')
            boxes.append({'label':shape['label'],'box':[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])]})
        if any((truth[sample][k]=='1')!=any(b['label']==k for b in boxes) for k in api.CLASSES):raise ValueError('CSV/rectangle class mismatch')
        annotation_sources.append({'sample_id':sample,'sha256':api.digest(raw)})
        if sample in samples:
            images={v:prep.load_image(index[(sample,v)]) for v in VARIANTS}
        else:images={v:original for v in VARIANTS}
        exports.append((Path('sheets')/f'{sample}.png',sheet(sample,images,boxes)))
        crops=[]
        for j,b in enumerate(boxes):
            if b['label'] not in ('pore','deposit'):continue
            x1,y1,x2,y2=b['box'];x1=max(0,math.floor(x1)-2);y1=max(0,math.floor(y1)-2)
            x2=min(w,math.ceil(x2)+2);y2=min(h,math.ceil(y2)+2)
            a=original[y1:y2,x1:x2];b_image=images['illumination_clahe'][y1:y2,x1:x2]
            factor=min(8,320//a.shape[1],190//a.shape[0])
            view=np.hstack([cv2.resize(im,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST) for im in (a,b_image)])
            relative=Path('manual-crops')/f'{sample}_{j:02d}_{b["label"]}.png'
            exports.append((relative,prep.encode(view)))
            crops.append({'label':b['label'],'box':b['box'],'relative_path':relative.as_posix()})
        predictions={v:records[(sample,v)][1]['prediction'] for v in VARIANTS} if sample in samples else {}
        details.append({'sample_id':sample,'role':'query' if sample in samples else 'reference',
                        'width':w,'height':h,'truth':{k:truth[sample][k]=='1' for k in api.CLASSES},
                        'boxes':boxes,'manual_crops':crops,'predictions':predictions})
    patterns={}
    for label in ('pore','deposit'):
        positive=[d for d in details if d['role']=='query' and d['truth'][label]]
        negative=[d for d in details if d['role']=='query' and not d['truth'][label]]
        patterns[label]={'positive_images':len(positive),
            'missed_in_all_four':[d['sample_id'] for d in positive if not any(p[label] for p in d['predictions'].values())],
            'false_positive_in_all_four':[d['sample_id'] for d in negative if all(p[label] for p in d['predictions'].values())]}
    reference_coverage={k:[d['sample_id'] for d in details if d['role']=='reference' and d['truth'][k]] for k in api.CLASSES}
    missed_box_sizes=[{'sample_id':d['sample_id'],'class':b['label'],
                      'native_box_width':b['box'][2]-b['box'][0],
                      'native_box_height':b['box'][3]-b['box'][1]}
                     for d in details for b in d['boxes'] if b['label'] in patterns
                     and d['sample_id'] in patterns[b['label']]['missed_in_all_four']]
    evidence={'positive_reference_images_per_class':reference_coverage,
              'native_box_sizes_for_persistent_misses':missed_box_sizes,
              'interpretation':'One positive reference specimen each for pore and deposit limits demonstrated appearance diversity. '
              'Small native regions may be difficult to interpret. These observations motivate hypotheses; '
              'they do not establish the cause of an individual model error or prove incorrect annotations.'}
    rows=[[v,*[f'{summary["variants"][v]["per_class"][k]["f1"]:.3f}' for k in api.CLASSES],
           f'{summary["variants"][v]["macro_f1"]:.3f}'] for v in VARIANTS]
    overview=table(['Method',*api.CLASSES,'Macro-F1'],rows)
    count_rows=[]
    for v in VARIANTS:
        for label in api.CLASSES:
            c=summary['variants'][v]['per_class'][label]
            count_rows.append([v,label,c['support'],c['tp'],c['fp'],c['fn'],f'{c["precision"]:.1%}',f'{c["recall"]:.1%}'])
    limitations=('Development only: 26 selected queries, including only four pore-positive and six deposit-positive photographs. '
        'Repeated tuning on this set prevents an independent accuracy claim. Rectangle overlays and manual crops below are '
        'HUMAN-ONLY evidence; they must never become query inputs. A whole-image false positive does not identify which '
        'image region the model interpreted. Other annotated classes co-occurring with errors do not prove class confusion. '
        'Annotation absence is not industrial acceptance or proof that a region is physically normal.')
    sections=[]
    for d in details:
        s=d['sample_id'];role=d['role'];actual=', '.join(k for k,v in d['truth'].items() if v) or 'none'
        prediction_rows=[[v,*['YES' if d['predictions'][v][k] else 'no' for k in api.CLASSES],
                          ', '.join(k for k in api.CLASSES if d['predictions'][v][k] and not d['truth'][k]) or '-',
                          ', '.join(k for k in api.CLASSES if not d['predictions'][v][k] and d['truth'][k]) or '-'] for v in VARIANTS] if role=='query' else []
        sections.append(f'<section id="{s}"><h2>{s} ({role}) — {d["width"]} × {d["height"]} native pixels</h2>'
            +'<p>Dataset labels: '+html.escape(actual)+'</p>'
            +(table(['Method',*api.CLASSES,'False positives','Missed'],prediction_rows) if prediction_rows else '<p>Reference only. Repeated panels below show the same original photograph.</p>')
            +f'<img class="sheet" src="sheets/{s}.png" alt="Human-only annotation review">'
            +'<details><summary>Human-only annotated pore/deposit crops (original | processed)</summary>'
            +''.join('<p>'+html.escape(c['label']+' '+str(c['box']))+'</p><img src="'+c['relative_path']+'">' for c in d['manual_crops'])+'</details></section>')
    document=('<!doctype html><html lang="en"><meta charset="utf-8"><title>Development error audit</title>'
        '<style>body{font:16px system-ui;max-width:1400px;margin:24px auto;padding:16px;color:#222}table{border-collapse:collapse;margin:18px 0}th,td{border:1px solid #ccc;padding:7px;text-align:left}th{background:#edf0f4}.sheet{width:100%}section{border-top:2px solid #aaa;margin-top:35px}summary{cursor:pointer}nav a{margin-right:12px;display:inline-block}</style>'
        '<h1>Saved development predictions: offline error audit</h1><p>'+limitations+'</p>'+overview
        +'<h2>Counts, precision and recall</h2>'+table(['Method','Class','Support','TP','FP','FN','Precision','Recall'],count_rows)
        +'<h2>Errors that survive all four processing methods</h2><pre>'+html.escape(json.dumps(patterns,indent=2))+'</pre>'
        +'<h2>Reference coverage and native pixel evidence</h2><pre>'+html.escape(json.dumps(evidence,indent=2))+'</pre>'
        +'<nav>'+''.join(f'<a href="#{d["sample_id"]}">{d["sample_id"]}</a>' for d in details)+'</nav>'+''.join(sections)+'</html>')
    exports.append((Path('index.html'),document.encode('utf-8')))
    report={'purpose':'human_only_development_error_audit','api_requests':0,'final_test':False,
            'source_run_config_sha256':api.digest((args.run/'run_config.json').read_bytes()),
            'source_records':[{'sample_id':s,'variant':v,'sha256':api.digest(raw)} for (s,v),(raw,_) in sorted(records.items())],
            'private_manifest_sha256':api.digest(truth_path.read_bytes()),'annotation_sources':annotation_sources,
            'summary':summary,'persistent_errors':patterns,'reference_and_pixel_evidence':evidence,'details':details,'limitations':limitations}
    exports.append((Path('audit.json'),json.dumps(report,indent=2).encode()))
    lines=['# Development error audit','','No API requests. Not independent test accuracy.','',
           '| Method | Pore F1 | Deposit F1 | Discontinuity F1 | Stain F1 | Macro-F1 |',
           '| --- | ---: | ---: | ---: | ---: | ---: |',*['| '+' | '.join(r)+' |' for r in rows],
           '', '## Persistent errors','',*['- '+label+': '+json.dumps(p) for label,p in patterns.items()],
           '', '## Reference and native pixel evidence','',json.dumps(evidence,indent=2),
           '',limitations,'','The HTML contains all 26 queries and four fixed references, with predictions, manual rectangles and crops for human inspection only.']
    exports.append((Path('audit.md'),'\n'.join(lines).encode()))
    for relative,data in exports:
        target=args.output/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    print('\n'.join(lines[:11]));print('Persistent errors: '+json.dumps(patterns));print(f'Human-only review: {(args.output/"index.html").resolve()}')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'outputs/gemini-3.5-illumination-development-v1')
    parser.add_argument('--data',type=Path,default=ROOT/'data/lohi-weld/low_resolution_welds')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/development-error-audit-v1')
    args=parser.parse_args()
    if args.output.resolve()==args.run.resolve() or args.output.resolve()==args.data.resolve():raise ValueError('Use a separate report folder')
    run(args)
