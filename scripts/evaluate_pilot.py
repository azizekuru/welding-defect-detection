"""Evaluate saved development predictions offline; no model/API calls.

This report is a small development diagnostic, not final test accuracy.
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('pore', 'deposit', 'discontinuity', 'stain')


def divide(a, b):
    return a / b if b else 0.0


def counts(truth, predicted):
    return {'tp': sum(a and b for a, b in zip(truth, predicted)),
            'fp': sum(not a and b for a, b in zip(truth, predicted)),
            'fn': sum(a and not b for a, b in zip(truth, predicted)),
            'tn': sum(not a and not b for a, b in zip(truth, predicted))}


def metrics(c):
    return {**c, 'precision': divide(c['tp'], c['tp'] + c['fp']),
            'recall': divide(c['tp'], c['tp'] + c['fn']),
            'f1': divide(2 * c['tp'], 2 * c['tp'] + c['fp'] + c['fn'])}


def evaluate(run, truth_path, exclude_samples=()):
    config = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
    truth_rows = list(csv.DictReader(truth_path.open(encoding='utf-8')))
    if len({row['sample_id'] for row in truth_rows}) != len(truth_rows):
        raise ValueError('Duplicate ground truth IDs')
    truth = {}
    for row in truth_rows:
        if any(row[k] not in ('0', '1') for k in CLASSES):
            raise ValueError('Ground truth must contain 0/1 labels')
        truth[row['sample_id']] = {k: row[k] == '1' for k in CLASSES}
    grouped, comparisons, expected_pairs = {}, [], set()
    excluded = set(exclude_samples)
    if not excluded <= {task['sample_id'] for task in config['images']}:
        raise ValueError('Unknown sample in metric exclusions')
    for task in config['images']:
        sample, variant = task['sample_id'], task['variant']
        if (sample, variant) in expected_pairs:
            raise ValueError('Duplicate task in run config')
        expected_pairs.add((sample, variant))
        if sample not in truth:
            raise ValueError(f'Ground truth missing: {sample}')
        path = run / f'{sample}.{variant}.json'
        if not path.is_file():
            raise ValueError('Pilot incomplete; do not silently omit missing responses')
        record = json.loads(path.read_text(encoding='utf-8'))
        if record.get('status') != 'ok':
            raise ValueError(f'Failed task: {sample} {variant}')
        if (record.get('sample_id'), record.get('variant'), record.get('sha256'), record.get('requested_model')) != (
                sample, variant, task['sha256'], config['model_requested']):
            raise ValueError('Task/model/input identity mismatch')
        predicted = record.get('prediction')
        if not isinstance(predicted, dict) or set(predicted) != set(CLASSES) or any(type(v) is not bool for v in predicted.values()):
            raise ValueError('Invalid prediction')
        if sample in excluded:
            continue
        grouped.setdefault(variant, []).append((sample, truth[sample], predicted))
        false_positive = [k for k in CLASSES if predicted[k] and not truth[sample][k]]
        false_negative = [k for k in CLASSES if truth[sample][k] and not predicted[k]]
        comparisons.append({'sample_id': sample, 'variant': variant,
                            'actual_labels': ', '.join(k for k in CLASSES if truth[sample][k]) or 'none',
                            'predicted_labels': ', '.join(k for k in CLASSES if predicted[k]) or 'none',
                            'false_positive_labels': ', '.join(false_positive),
                            'missed_labels': ', '.join(false_negative),
                            'correct_label_decisions': sum(truth[sample][k] == predicted[k] for k in CLASSES),
                            'exact_match': int(not false_positive and not false_negative),
                            'returned_model_version': record.get('returned_model_version')})
    sample_sets = [{r[0] for r in rows} for rows in grouped.values()]
    if not sample_sets:
        raise ValueError('No tasks available for evaluation')
    if any(s != sample_sets[0] for s in sample_sets):
        raise ValueError('Variants must be compared on the same images')
    is_test = config.get('phase') == 'test' and config.get('purpose') in ('frozen_holdout_comparison', 'frozen_reference_holdout_comparison')
    summary = {'purpose': config.get('purpose', 'development_only'), 'final_test': is_test,
               'model_requested': config['model_requested'], 'samples_per_variant': len(sample_sets[0]),
               'zero_division': 0, 'variants': {},
               'limitation': 'Selected development images; no population estimate, significance claim or model ranking.'}
    if is_test:
        summary['limitation'] = ('Frozen enriched holdout: 120 annotation-positive and 30 annotation-negative images. '
                                 'Scores describe this sample, not natural prevalence or industrial acceptance. Do not retune after testing.')
        if config.get('purpose') == 'frozen_reference_holdout_comparison':
            selection = config['test_sampling_summary']
            summary['limitation'] = (f'Frozen class-enriched grouped holdout: {selection["annotation_positive"]} annotation-positive and '
                                    f'{selection["annotation_negative"]} annotation-negative images. Scores describe this sample, '
                                    'not natural prevalence or industrial acceptance. Excludes known prior development/test components '
                                    'and exact decoded duplicates; visually similar near-duplicates are not exhaustively identified. Do not retune after testing.')
    for variant, rows in grouped.items():
        n = len(rows)
        per_class = {k: metrics(counts([y[k] for _, y, _ in rows], [p[k] for _, _, p in rows])) for k in CLASSES}
        for label_metrics in per_class.values():
            label_metrics['support'] = label_metrics['tp'] + label_metrics['fn']
        exact = sum(y == p for _, y, p in rows)
        correct = sum(y[k] == p[k] for _, y, p in rows for k in CLASSES)
        binary_counts = counts([any(y.values()) for _, y, _ in rows], [any(p.values()) for _, _, p in rows])
        positives = binary_counts['tp'] + binary_counts['fn']
        negatives = binary_counts['tn'] + binary_counts['fp']
        balanced = ((binary_counts['tp'] / positives + binary_counts['tn'] / negatives) / 2
                    if positives and negatives else None)
        micro_counts = {key: sum(c[key] for c in per_class.values()) for key in ('tp', 'fp', 'fn', 'tn')}
        summary['variants'][variant] = {
            'images': n, 'exact_match_count': exact, 'exact_match_accuracy': exact / n,
            'correct_label_decisions': correct, 'label_decisions': n * len(CLASSES),
            'label_accuracy': correct / (n * len(CLASSES)),
            'macro_f1': sum(m['f1'] for m in per_class.values()) / len(CLASSES),
            'micro_f1': metrics(micro_counts)['f1'],
            'per_class': per_class,
            'binary': {**metrics(binary_counts), 'accuracy': (binary_counts['tp'] + binary_counts['tn']) / n,
                       'balanced_accuracy': balanced,
                       'always_positive_baseline_accuracy': sum(any(y.values()) for _, y, _ in rows) / n}}
    return summary, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'outputs/gemini-3.5-pilot-v1')
    parser.add_argument('--truth', type=Path, default=ROOT / 'outputs/development/private_manifest.csv')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--exclude-sample', action='append', default=[])
    args = parser.parse_args()
    summary, comparisons = evaluate(args.run, args.truth, args.exclude_sample)
    output = args.output or args.run / 'evaluation'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (output / 'image_errors.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader(); writer.writerows(comparisons)
    title = 'Frozen holdout evaluation' if summary['final_test'] else 'Development evaluation'
    lines = [f'# {title}', '',
             f'Model: `{summary["model_requested"]}`. {summary["samples_per_variant"]} images per condition.',
             summary['limitation'], 'API request success is not classification accuracy.', '',
             '| Condition | Correct class decisions | Exact label sets | Macro-F1 | Binary accuracy | Balanced binary accuracy |',
             '| --- | --- | --- | --- | --- | --- |']
    print(lines[-2]);print(lines[-1])
    for variant, result in summary['variants'].items():
        line = f'| {variant} | {result["correct_label_decisions"]}/{result["label_decisions"]} ({result["label_accuracy"]:.1%}) | '
        balanced = result['binary']['balanced_accuracy']
        balanced_text = f'{balanced:.1%}' if balanced is not None else 'n/a'
        line += f'{result["exact_match_count"]}/{result["images"]} | {result["macro_f1"]:.3f} | {result["binary"]["accuracy"]:.1%} | {balanced_text} |'
        lines.append(line)
        print(line)
    lines += ['', 'Each image has four independent class decisions. Label accuracy includes correct absences.',
              'Exact match requires every class decision for an image to be correct.',
              'Binary accuracy merges all defects into a single defect-present decision.',
              'See image_errors.csv for false positives and missed labels.',
              'The dataset annotation presence defines binary ground truth; it does not certify industrial weld quality.']
    if all(r['binary']['tp'] + r['binary']['fp'] == r['images'] for r in summary['variants'].values()):
        lines.append('All conditions predict defect-present for every sample: binary accuracy equals the always-positive baseline.')
    lines += ['', '## Per-class results', '', '| Condition | Class | Positive support | Precision | Recall | F1 |',
              '| --- | --- | --- | --- | --- | --- |']
    for variant, result in summary['variants'].items():
        for label, values in result['per_class'].items():
            lines.append(f'| {variant} | {label} | {values["support"]} | {values["precision"]:.3f} | {values["recall"]:.3f} | {values["f1"]:.3f} |')
    (output / 'evaluation.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Offline report: {output.resolve()}')


if __name__ == '__main__':
    main()
