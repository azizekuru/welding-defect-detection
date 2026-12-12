"""Compare two prompts only on matching saved development image/variant pairs.

No API calls. The subset was selected after error analysis and is not test data.
"""
import argparse
import csv
import json
from pathlib import Path

from evaluate_pilot import CLASSES, counts, metrics

ROOT = Path(__file__).resolve().parents[1]


def score(rows, key):
    n = len(rows)
    per_class = {label: metrics(counts([r['truth'][label] for r in rows],
                                      [r[key][label] for r in rows])) for label in CLASSES}
    return {'images': n, 'correct_label_decisions': sum(r['truth'][k] == r[key][k] for r in rows for k in CLASSES),
            'label_decisions': n * len(CLASSES),
            'exact_matches': sum(r['truth'] == r[key] for r in rows),
            'macro_f1': sum(r['f1'] for r in per_class.values()) / len(CLASSES),
            'per_class': per_class}


def compare(baseline, revised, truth_path):
    old_config = json.loads((baseline / 'run_config.json').read_text(encoding='utf-8'))
    new_config = json.loads((revised / 'run_config.json').read_text(encoding='utf-8'))
    for field in ('model_requested', 'generation_config', 'ground_truth_supplied'):
        if old_config[field] != new_config[field]:
            raise ValueError(f'Cannot isolate prompt changes: different {field}')
    old_lines, new_lines = old_config['prompt'].splitlines(), new_config['prompt'].splitlines()
    if len(old_lines) != len(new_lines):
        raise ValueError('Prompt differences exceed the intended definition change')
    changed = [(a, b) for a, b in zip(old_lines, new_lines) if a != b]
    if len(changed) != 1 or not all(s.startswith('- discontinuity:') for s in changed[0]):
        raise ValueError('Expected only the discontinuity definition to differ')
    old_tasks = {(r['sample_id'], r['variant']): r for r in old_config['images']}
    truth = {r['sample_id']: {k: r[k] == '1' for k in CLASSES}
             for r in csv.DictReader(truth_path.open(encoding='utf-8'))}
    comparisons, grouped, seen = [], {}, set()
    for image in new_config['images']:
        pair = (image['sample_id'], image['variant'])
        if pair in seen or pair not in old_tasks or old_tasks[pair]['sha256'] != image['sha256']:
            raise ValueError('Missing, duplicate or differently processed matched input')
        seen.add(pair)
        sample, variant = pair
        row = {'sample_id': sample, 'variant': variant, 'truth': truth[sample]}
        for key, folder in [('baseline', baseline), ('revised', revised)]:
            record = json.loads((folder / f'{sample}.{variant}.json').read_text(encoding='utf-8'))
            if (record.get('status'), record.get('sample_id'), record.get('variant'),
                record.get('sha256'), record.get('requested_model')) != (
                    'ok', sample, variant, image['sha256'], new_config['model_requested']):
                raise ValueError('Saved result identity differs or task failed')
            prediction = record['prediction']
            if set(prediction) != set(CLASSES) or any(type(v) is not bool for v in prediction.values()):
                raise ValueError('Invalid prediction')
            row[key] = prediction
        comparisons.append(row)
        grouped.setdefault(variant, []).append(row)
    sample_sets = [{r['sample_id'] for r in rows} for rows in grouped.values()]
    if not sample_sets or any(s != sample_sets[0] for s in sample_sets):
        raise ValueError('Every condition must use the same selected images')
    report = {'purpose': 'matched_development_prompt_diagnostic', 'final_test': False,
              'model': new_config['model_requested'], 'samples_per_condition': len(sample_sets[0]),
              'matched_pairs': len(comparisons), 'baseline_prompt_hash': old_config['prompt_sha256'],
              'revised_prompt_hash': new_config['prompt_sha256'],
              'only_changed_prompt_line': 'discontinuity definition',
              'conditions': {variant: {key: score(rows, key) for key in ('baseline', 'revised')}
                             for variant, rows in grouped.items()},
              'limitation': 'Error-selected development samples; one response per input/prompt; no independent test or significance claim.'}
    return report, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'outputs/gemini-3.5-development-v1')
    parser.add_argument('--revised', type=Path, default=ROOT / 'outputs/gemini-3.5-prompt-v2-check')
    parser.add_argument('--truth', type=Path, default=ROOT / 'outputs/development/private_manifest.csv')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report, rows = compare(args.baseline, args.revised, args.truth)
    output = args.output or args.revised / 'matched_comparison'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    flat = []
    for r in rows:
        flat.append({'sample_id': r['sample_id'], 'variant': r['variant'],
                     **{f'true_{k}': int(r['truth'][k]) for k in CLASSES},
                     **{f'old_{k}': int(r['baseline'][k]) for k in CLASSES},
                     **{f'new_{k}': int(r['revised'][k]) for k in CLASSES}})
    with (output / 'paired_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines = ['# Matched development prompt check', '',
             'Only the six selected images are compared here, under matching model/settings/image hashes.',
             'The baseline is a matched subset of the existing 30-image run, not the entire run.', '',
             '| Image condition | Prompt | Discontinuity found / positives | False positives / negatives | Correct class decisions | Exact label sets |',
             '| --- | --- | --- | --- | --- | --- |']
    for variant, conditions in report['conditions'].items():
        for key, result in conditions.items():
            c = result['per_class']['discontinuity']
            line = (f'| {variant} | {key} | {c["tp"]}/{c["tp"] + c["fn"]} | {c["fp"]}/{c["fp"] + c["tn"]} | '
                    f'{result["correct_label_decisions"]}/{result["label_decisions"]} | {result["exact_matches"]}/{result["images"]} |')
            lines.append(line);print(line)
    lines += ['', report['limitation'],
              'The revised definition did not recover the four consistently missed discontinuity examples.',
              'On the original image of dev_008, an earlier true positive became a false negative.',
              'On contrast dev_013, a false positive became a true negative. Other class decisions also changed.',
              'These mixed outcomes do not establish a general classification improvement.']
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Offline report: {output.resolve()}')


if __name__ == '__main__':
    main()
