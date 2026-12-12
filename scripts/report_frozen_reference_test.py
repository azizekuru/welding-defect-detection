"""Post-completion reports only; no API calls, sampling or method changes."""
import csv
import json
import math
from pathlib import Path

import evaluate_pilot as evaluator
import run_development as engine
import run_gemini_pilot as api


def wilson(correct,total):
    if not total:return None
    z=1.959963984540054;p=correct/total;den=1+z*z/total
    center=(p+z*z/(2*total))/den
    margin=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return [max(0.,center-margin),min(1.,center+margin)]


def report(output,truth_path):
    config=json.loads((output/'run_config.json').read_bytes())
    if config.get('phase')!='test' or config.get('purpose')!='frozen_reference_holdout_comparison':raise ValueError('Use the frozen reference holdout run')
    if api.digest(truth_path.read_bytes())!=config['private_manifest_sha256']:raise ValueError('Holdout labels changed')
    records=engine.load_records(output,config['images'],config['model_requested'])
    if len(records)!=200 or any(r['status']!='ok' for _,r in records.values()):raise ValueError('Complete all 200 tasks before reporting; no omission of failures')
    summary,_=evaluator.evaluate(output,truth_path)
    with truth_path.open(encoding='utf-8',newline='') as stream:truth={r['sample_id']:{k:r[k]=='1' for k in api.CLASSES} for r in csv.DictReader(stream)}
    intervals={}
    for variant,r in summary['variants'].items():
        intervals[variant]={'binary_accuracy':wilson(r['binary']['tp']+r['binary']['tn'],r['images']),
            'exact_set_accuracy':wilson(r['exact_match_count'],r['images']),
            'per_class':{k:{'precision':wilson(c['tp'],c['tp']+c['fp']),
                            'recall':wilson(c['tp'],c['tp']+c['fn'])} for k,c in r['per_class'].items()}}
    paired={name:{'processed_correct_original_wrong':0,'original_correct_processed_wrong':0,'both_correct':0,'both_wrong':0}
            for name in ('binary','exact_sets',*api.CLASSES)}
    for sample,y in truth.items():
        a=records[(sample,'original')][1]['prediction'];b=records[(sample,'illumination_clahe')][1]['prediction']
        correctness={'binary':(any(a.values())==any(y.values()),any(b.values())==any(y.values())),
                     'exact_sets':(a==y,b==y),**{k:(a[k]==y[k],b[k]==y[k]) for k in api.CLASSES}}
        for name,(old,new) in correctness.items():
            key='both_correct' if old and new else 'both_wrong' if not old and not new else 'processed_correct_original_wrong' if new else 'original_correct_processed_wrong'
            paired[name][key]+=1
    lines=['# Frozen reference holdout results','',summary['limitation'],'',
        'Primary method was fixed before testing: illumination correction + CLAHE, four whole references, unchanged guidance and requested model. '
        'Original photographs are the paired control. Do not choose a new method or retune based on these scores.','',
        '| Condition | Macro-F1 | Correct class decisions | Exact label sets | Binary accuracy | Balanced binary accuracy |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for v,r in summary['variants'].items():
        lines.append(f'| {v} | {r["macro_f1"]:.3f} | {r["correct_label_decisions"]}/{r["label_decisions"]} | '
                     f'{r["exact_match_count"]}/{r["images"]} | {r["binary"]["accuracy"]:.1%} | {r["binary"]["balanced_accuracy"]:.1%} |')
    lines+=['','## Per-class results','','| Condition | Class | Support | TP | FP | FN | Precision | Recall | F1 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for v,r in summary['variants'].items():
        for k,c in r['per_class'].items():lines.append(f'| {v} | {k} | {c["support"]} | {c["tp"]} | {c["fp"]} | {c["fn"]} | {c["precision"]:.3f} | {c["recall"]:.3f} | {c["f1"]:.3f} |')
    lines+=['','## Paired changes','','| Target | Processed correct / original wrong | Original correct / processed wrong | Both correct | Both wrong |',
            '| --- | ---: | ---: | ---: | ---: |']
    for name,c in paired.items():lines.append('| '+name+' | '+' | '.join(str(v) for v in c.values())+' |')
    lines+=['','95% Wilson intervals for per-image binary/exact accuracy and per-class precision/recall are saved in metrics.json. '
        'They describe approximate sampling uncertainty within this enriched grouped sample; they do not cover model variability, '
        'annotation uncertainty or natural production prevalence. No confidence interval is computed by treating four labels of one image as independent.',
        '','Good/bad means annotation presence/absence, not industrial weld acceptance. API success rate is separate from classification accuracy. '
        'The previously consumed holdout remains a historical experiment, not a second untouched test of this method.']
    folder=output/'final_report';folder.mkdir(exist_ok=True)
    (folder/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (folder/'metrics.json').write_text(json.dumps({'final_test':True,'summary':summary,'paired_changes':paired,
        'wilson_95_intervals':intervals,'protocol_sha256':config['protocol_sha256']},indent=2),encoding='utf-8')
    print('\n'.join(lines[6:10]));print(f'Final report: {folder.resolve()}')
    return summary
