"""Thirty-image development comparison with immutable pilot reuse and resume.

Only anonymous image data and the fixed prompt are sent to Gemini. Ground truth
is read by the offline evaluator after completion. No extra packages are needed.
"""
import argparse
import getpass
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings

import run_gemini_pilot as pilot

ROOT = Path(__file__).resolve().parents[1]


def load_records(folder, tasks, model):
    result = {}
    for task in tasks:
        path = folder / f'{task["sample_id"]}.{task["variant"]}.json'
        if path.exists():
            data = path.read_bytes()
            record = json.loads(data)
            pilot.validate_record(record, task, model)
            result[(task['sample_id'], task['variant'])] = (data, record)
    return result


def frozen_test_plan(args):
    protocol_bytes = args.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    plan_bytes = args.test_plan.read_bytes()
    prepared = json.loads(plan_bytes)
    if (protocol['phase'] != 'test' or prepared['phase'] != 'test'
            or prepared['protocol_sha256'] != pilot.digest(protocol_bytes)
            or args.model != protocol['model'] or protocol['prompt'] != pilot.PROMPT
            or protocol['generation_config'] != pilot.GENERATION
            or prepared['development_overlap'] != 0):
        raise ValueError('Frozen test protocol/model/prompt/settings do not match')
    if pilot.digest(args.truth.read_bytes()) != prepared['private_manifest_sha256']:
        raise ValueError('Private holdout labels changed after preparation')
    expected = {(f'test_{i:03d}', v) for i in range(1, protocol['test_images'] + 1)
                for v in protocol['conditions']}
    tasks, seen = [], set()
    for image in prepared['images']:
        pair = image['sample_id'], image['variant']
        if pair not in expected or pair in seen:
            raise ValueError('Unexpected or duplicate test pair')
        seen.add(pair)
        path = args.input / image['variant'] / f'{image["sample_id"]}.png'
        data = path.read_bytes()
        if pilot.digest(data) != image['sha256']:
            raise ValueError('Frozen test input changed')
        pilot.build_payload(data)
        tasks.append({**image, 'path': path})
    if seen != expected:
        raise ValueError('Incomplete frozen test input plan')
    identity = {'model_requested': args.model, 'purpose': 'frozen_holdout_comparison', 'phase': 'test',
                'prompt': pilot.PROMPT, 'prompt_sha256': protocol['prompt_sha256'],
                'generation_config': pilot.GENERATION, 'ground_truth_supplied': False,
                'protocol_sha256': pilot.digest(protocol_bytes), 'test_plan_sha256': pilot.digest(plan_bytes),
                'selection': prepared['selection'], 'positive_samples': prepared['positive_samples'],
                'negative_samples': prepared['negative_samples'],
                'images': [{k: v for k, v in task.items() if k != 'path'} for task in tasks]}
    config_path = args.output / 'run_config.json'
    if args.output.exists():
        if not config_path.is_file():
            raise ValueError('Output exists without its frozen test run configuration')
        saved = json.loads(config_path.read_bytes())
        for field, value in identity.items():
            if saved.get(field) != value:
                raise ValueError(f'Frozen test resume refused: different {field}')
    cache = load_records(args.output, tasks, args.model)
    reusable = {key for key, (_, record) in cache.items() if record['status'] == 'ok'}
    return tasks, identity, cache, reusable


def plan(args):
    if getattr(args, 'test_plan', None) is not None:
        return frozen_test_plan(args)
    samples = [f'dev_{i:03d}' for i in range(1, 31)]
    for variant in pilot.VARIANTS:
        actual = {p.stem for p in (args.input / variant).glob('*.png')}
        if actual != set(samples):
            raise ValueError(f'{variant}: expected exactly dev_001 through dev_030')
    tasks = []
    for sample in samples:
        for variant in pilot.VARIANTS:
            path = args.input / variant / f'{sample}.png'
            data = path.read_bytes()
            pilot.build_payload(data)
            tasks.append({'sample_id': sample, 'variant': variant,
                          'sha256': pilot.digest(data), 'path': path})
    seed_bytes = (args.seed_run / 'run_config.json').read_bytes()
    seed_config = json.loads(seed_bytes)
    for field, value in {'model_requested': args.model, 'prompt': pilot.PROMPT,
                         'prompt_sha256': pilot.digest(pilot.PROMPT.encode()),
                         'generation_config': pilot.GENERATION,
                         'ground_truth_supplied': False}.items():
        if seed_config.get(field) != value:
            raise ValueError(f'Pilot cannot be reused: different {field}')
    by_key = {(t['sample_id'], t['variant']): t for t in tasks}
    seed_tasks = []
    for image in seed_config['images']:
        pair = (image['sample_id'], image['variant'])
        if pair not in by_key or image['sha256'] != by_key[pair]['sha256']:
            raise ValueError('Pilot input does not match development images')
        seed_tasks.append(by_key[pair])
    if len({(t['sample_id'], t['variant']) for t in seed_tasks}) != len(seed_tasks):
        raise ValueError('Duplicate pilot tasks')
    seed_records = load_records(args.seed_run, seed_tasks, args.model)
    if len(seed_records) != len(seed_tasks) or any(r['status'] != 'ok' for _, r in seed_records.values()):
        raise ValueError('Seed pilot must be complete and successful')
    identity = {'model_requested': args.model, 'purpose': '30_image_development_comparison',
                'prompt': pilot.PROMPT, 'prompt_sha256': pilot.digest(pilot.PROMPT.encode()),
                'generation_config': pilot.GENERATION, 'ground_truth_supplied': False,
                'images': [{k: v for k, v in t.items() if k != 'path'} for t in tasks],
                'seed_config_sha256': pilot.digest(seed_bytes),
                'seed_records': [{'sample_id': k[0], 'variant': k[1],
                                  'record_sha256': pilot.digest(data)}
                                 for k, (data, _) in sorted(seed_records.items())]}
    config_path = args.output / 'run_config.json'
    if args.output.exists():
        if not config_path.is_file():
            raise ValueError('Output exists without run config; choose a new output directory')
        saved = json.loads(config_path.read_bytes())
        for field, value in identity.items():
            if saved.get(field) != value:
                raise ValueError(f'Resume refused: different {field}')
    existing = load_records(args.output, tasks, args.model)
    for pair, (data, _) in seed_records.items():
        if pair in existing and existing[pair][0] != data:
            raise ValueError('Existing result conflicts with the immutable seed pilot')
    cache = dict(seed_records)
    cache.update(existing)
    reusable = {k for k, (_, r) in cache.items() if r['status'] == 'ok'}
    return tasks, identity, cache, reusable


def evaluate_locally(args):
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/evaluate_pilot.py'),
                           '--run', str(args.output), '--truth', str(args.truth)], check=False).returncode
    if result == 0:
        path = args.output / 'summary.json'
        summary = json.loads(path.read_bytes())
        summary['accuracy_evaluated'] = True
        summary['evaluation_directory'] = 'evaluation'
        path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='gemini-3.5-flash-lite')
    parser.add_argument('--input', type=Path, default=ROOT / 'outputs/preprocessing-v1/variants')
    parser.add_argument('--seed-run', type=Path, default=ROOT / 'outputs/gemini-3.5-pilot-v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gemini-3.5-development-v1')
    parser.add_argument('--truth', type=Path, default=ROOT / 'outputs/development/private_manifest.csv')
    parser.add_argument('--test-plan', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--interval', type=float, default=6.0)
    parser.add_argument('--timeout', type=float, default=300.0)
    parser.add_argument('--max-retries', type=int, choices=(0, 1, 2), default=2)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if (args.test_plan is None) != (args.protocol is None):
        raise ValueError('Frozen test requires both a protocol and prepared test plan')
    if not re.fullmatch(r'gemini-[a-zA-Z0-9._-]+', args.model):
        raise ValueError('Invalid model identifier')
    if args.interval < 5 or args.timeout <= 0:
        raise ValueError('Interval must be >= 5 seconds and timeout positive')
    if not args.truth.is_file() or not (ROOT / 'scripts/evaluate_pilot.py').is_file():
        raise FileNotFoundError('Offline evaluator or private manifest is missing')
    if args.output.resolve() == args.seed_run.resolve():
        raise ValueError('Keep development outputs separate from the pilot')
    tasks, identity, cache, reusable = plan(args)
    remaining = len(tasks) - len(reusable)
    print(f'Model: {args.model}; total tasks: {len(tasks)}; '
          f'reusable successful: {len(reusable)}; requests remaining: {remaining}', flush=True)
    print('Frozen held-out comparison; settings must remain fixed.' if args.test_plan else
          'Development comparison only; not final test accuracy.', flush=True)
    if args.dry_run:
        print('DRY RUN OK: no key read, no API requests and no files written.')
        return 0
    if not remaining:
        print('All responses already present; no new requests or API key needed.', flush=True)
        return evaluate_locally(args)
    key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not key:
        with warnings.catch_warnings():
            warnings.simplefilter('error', getpass.GetPassWarning)
            key = getpass.getpass('Gemini API key (hidden; paste here, then Enter): ').strip()
    if not key:
        raise ValueError('No API key supplied')
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / 'run_config.json'
    if not config_path.exists():
        config_path.write_text(json.dumps({**identity, 'created_utc': pilot.utc_now()}, indent=2), encoding='utf-8')
    for (sample, variant), (data, _) in cache.items():
        pilot.archive_record(args.output, data)
        path = args.output / f'{sample}.{variant}.json'
        if not path.exists():
            path.write_bytes(data)
    session_time = pilot.utc_now()
    session = {'started_utc': session_time, 'timeout_seconds': args.timeout,
               'interval_seconds': args.interval, 'max_retries_per_task': args.max_retries,
               'retryable_http_statuses': [408, 500, 502, 503, 504],
               'reusable_successful': len(reusable), 'requests_remaining': remaining}
    sessions = args.output / 'sessions'
    sessions.mkdir(exist_ok=True)
    (sessions / f'{pilot.digest(session_time.encode())}.json').write_text(json.dumps(session, indent=2), encoding='utf-8')
    summary_path = args.output / 'summary.json'
    summary_path.write_text(json.dumps(pilot.run_summary(args.output, tasks), indent=2), encoding='utf-8')
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{args.model}:generateContent'
    last_start = None
    for index, task in enumerate(tasks, 1):
        if (task['sample_id'], task['variant']) in reusable:
            print(f'[{index}/{len(tasks)}] {task["sample_id"]} {task["variant"]}: CACHED (no request)', flush=True)
            continue
        for attempt in range(1, args.max_retries + 2):
            if last_start is not None:
                time.sleep(max(0, args.interval - (time.monotonic() - last_start)))
            data = task['path'].read_bytes()
            if pilot.digest(data) != task['sha256']:
                raise ValueError('Input changed while running; stopping')
            request = urllib.request.Request(url, data=json.dumps(pilot.build_payload(data)).encode(),
                                             headers={'Content-Type': 'application/json', 'x-goog-api-key': key},
                                             method='POST')
            record = {k: v for k, v in task.items() if k != 'path'}
            record.update({'requested_model': args.model, 'started_utc': pilot.utc_now(),
                           'request_timeout_seconds': args.timeout, 'session_attempt': attempt})
            last_start, retryable = time.monotonic(), False
            try:
                with urllib.request.urlopen(request, timeout=args.timeout) as response:
                    raw = json.loads(response.read().decode('utf-8'))
                record['raw_response'] = raw
                record['prediction'] = pilot.parse_prediction(raw)
                record['returned_model_version'] = raw.get('modelVersion')
                record['status'] = 'ok'
                print(f'[{index}/{len(tasks)}] {task["sample_id"]} {task["variant"]}: '
                      + json.dumps(record['prediction']), flush=True)
            except urllib.error.HTTPError as exc:
                record.update({'status': 'error', 'http_status': exc.code,
                               'error_body': exc.read().decode('utf-8', errors='replace').replace(key, '[REDACTED]')})
                retryable = exc.code in (408, 500, 502, 503, 504)
                print(f'[{index}/{len(tasks)}] HTTP {exc.code}; attempt {attempt}', flush=True)
            except (urllib.error.URLError, OSError) as exc:
                record.update({'status': 'error', 'error_type': type(exc).__name__,
                               'error': str(exc).replace(key, '[REDACTED]')})
                retryable = True
                print(f'[{index}/{len(tasks)}] Network/timeout error; attempt {attempt}', flush=True)
            except (ValueError, KeyError) as exc:
                record.update({'status': 'error', 'error_type': type(exc).__name__,
                               'error': str(exc).replace(key, '[REDACTED]')})
                print(f'[{index}/{len(tasks)}] Response validation failed; no automatic retry', flush=True)
            record['duration_seconds'] = round(time.monotonic() - last_start, 3)
            serialized = json.dumps(record, indent=2).replace(key, '[REDACTED]')
            pilot.archive_record(args.output, serialized.encode())
            (args.output / f'{task["sample_id"]}.{task["variant"]}.json').write_text(serialized, encoding='utf-8')
            summary = pilot.run_summary(args.output, tasks)
            summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
            if record['status'] == 'ok':
                break
            if retryable and attempt <= args.max_retries:
                delay = 15 * (2 ** (attempt - 1)) + random.uniform(0, 3)
                print(f'Transient error; retrying after {delay:.1f}s. Attempt remains recorded.', flush=True)
                time.sleep(delay)
            else:
                print(json.dumps(summary, indent=2), flush=True)
                print('Stopped. Run the same command later to resume without resending successes.', flush=True)
                return 1
    key = ''
    print(json.dumps(pilot.run_summary(args.output, tasks), indent=2), flush=True)
    return evaluate_locally(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, getpass.GetPassWarning) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
