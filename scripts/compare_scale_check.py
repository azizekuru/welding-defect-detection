"""Offline, matched comparison of native and exactly 4x-replicated image inputs."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import run_gemini_pilot as pilot
from compare_prompt_check import score
from evaluate_pilot import CLASSES

ROOT = Path(__file__).resolve().parents[1]


def compare(args):
    old_config = json.loads((args.baseline / 'run_config.json').read_bytes())
    new_config = json.loads((args.revised / 'run_config.json').read_bytes())
    manifest = json.loads((args.prepared / 'scale_manifest.json').read_bytes())
    for field in ('model_requested', 'prompt', 'prompt_sha256', 'generation_config', 'ground_truth_supplied'):
        if old_config[field] != new_config[field]:
            raise ValueError(f'Cannot isolate scale effect: different {field}')
    if manifest['source_run_config_sha256'] != pilot.digest((args.baseline / 'run_config.json').read_bytes()):
        raise ValueError('Wrong source run for scaled preparation')
    if manifest['scale_factor'] != 4 or manifest['interpolation'] != 'INTER_NEAREST' or manifest['annotations_used']:
        raise ValueError('Unexpected transformation')
    original = {(r['sample_id'], r['variant']): r for r in old_config['images']}
    transforms = {(r['sample_id'], r['variant']): r for r in manifest['images']}
    truth = {r['sample_id']: {k: r[k] == '1' for k in CLASSES}
             for r in csv.DictReader(args.truth.open(encoding='utf-8'))}
    rows, grouped, seen = [], {}, set()
    for task in new_config['images']:
        sample, variant = task['sample_id'], task['variant']
        pair = sample, variant
        if pair in seen or pair not in transforms or pair not in original:
            raise ValueError('Invalid matched pair')
        seen.add(pair)
        transform = transforms[pair]
        source_path = args.source_images / variant / f'{sample}.png'
        scaled_path = args.prepared / 'variants' / variant / f'{sample}.png'
        if (pilot.digest(source_path.read_bytes()) != transform['source_sha256']
                or original[pair]['sha256'] != transform['source_sha256']
                or pilot.digest(scaled_path.read_bytes()) != transform['scaled_sha256']
                or task['sha256'] != transform['scaled_sha256']):
            raise ValueError('Source/scaled input hashes differ from the declared transformation')
        native, scaled = cv2.imread(str(source_path), 0), cv2.imread(str(scaled_path), 0)
        if not np.array_equal(scaled, native.repeat(4, axis=0).repeat(4, axis=1)):
            raise ValueError('Scaled pixels are not exactly the declared nearest-neighbour replication')
        row = {'sample_id': sample, 'variant': variant, 'truth': truth[sample]}
        for key, folder, image_task in [('native', args.baseline, original[pair]), ('scaled4', args.revised, task)]:
            record = json.loads((folder / f'{sample}.{variant}.json').read_bytes())
            pilot.validate_record(record, {**image_task, 'path': source_path}, new_config['model_requested'])
            if record['status'] != 'ok':
                raise ValueError('Failed/incomplete task cannot be omitted')
            row[key] = record['prediction']
        rows.append(row)
        grouped.setdefault(variant, []).append(row)
    if seen != set(transforms):
        raise ValueError('Scaled run must cover every prepared pair')
    sets = [{r['sample_id'] for r in values} for values in grouped.values()]
    if not sets or any(s != sets[0] for s in sets):
        raise ValueError('Conditions must use the same samples')
    report = {'purpose': 'matched_development_scale_diagnostic', 'final_test': False,
              'model': new_config['model_requested'], 'samples_per_condition': len(sets[0]),
              'matched_pairs': len(rows), 'scale_factor': 4, 'interpolation': 'INTER_NEAREST',
              'conditions': {variant: {key: score(values, key) for key in ('native', 'scaled4')}
                             for variant, values in grouped.items()},
              'limitation': 'Error-selected development examples; no new visual information; one response per image/condition; not independent test accuracy.'}
    return report, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'outputs/gemini-3.5-development-v1')
    parser.add_argument('--revised', type=Path, default=ROOT / 'outputs/gemini-3.5-scale4-check')
    parser.add_argument('--prepared', type=Path, default=ROOT / 'outputs/scale4-check-inputs')
    parser.add_argument('--source-images', type=Path, default=ROOT / 'outputs/preprocessing-v1/variants')
    parser.add_argument('--truth', type=Path, default=ROOT / 'outputs/development/private_manifest.csv')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report, rows = compare(args)
    output = args.output or args.revised / 'matched_comparison'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    flat = [{'sample_id': r['sample_id'], 'variant': r['variant'],
             **{f'true_{k}': int(r['truth'][k]) for k in CLASSES},
             **{f'native_{k}': int(r['native'][k]) for k in CLASSES},
             **{f'scaled4_{k}': int(r['scaled4'][k]) for k in CLASSES}} for r in rows]
    with (output / 'paired_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines = ['# Matched development scale check', '', report['limitation'], '',
             '| Condition | Input scale | Discontinuity found / positives | False positives / negatives | Correct class decisions | Exact label sets |',
             '| --- | --- | --- | --- | --- | --- |']
    for variant, conditions in report['conditions'].items():
        for key, result in conditions.items():
            c = result['per_class']['discontinuity']
            line = (f'| {variant} | {key} | {c["tp"]}/{c["tp"] + c["fn"]} | {c["fp"]}/{c["fp"] + c["tn"]} | '
                    f'{result["correct_label_decisions"]}/{result["label_decisions"]} | {result["exact_matches"]}/{result["images"]} |')
            lines.append(line);print(line)
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Offline report: {output.resolve()}')


if __name__ == '__main__':
    main()
