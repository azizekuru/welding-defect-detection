"""Small development pilot using Gemini REST; no extra packages are needed.

Run once with --dry-run, then without it for real requests. API keys are read
from GEMINI_API_KEY or a hidden console prompt and are never written to disk.
No private labels, source filenames, review sheets or other responses are sent.
"""
import argparse
import base64
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
import warnings

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('pore', 'deposit', 'discontinuity', 'stain')
VARIANTS = ('original', 'contrast', 'contrast_bilateral')
PROMPT = '''Inspect this grayscale photograph of a weld bead. Classify visible
surface defects using ONLY the image. Several defect types may coexist.
Definitions:
- pore: a small cavity or hole in the weld surface, often round and sometimes clustered;
- deposit: localized excess welding material or an accumulation along the bead;
- discontinuity: a local interruption or partial absence of weld material along the bead;
- stain: a localized change in the surface appearance, tone or texture, rather than a hole or material accumulation.
Do not treat every shadow, reflection or regular weld ripple as a defect.
For each of the four classes, return true when you judge it visibly present,
otherwise false. All false means no visible defect among these four categories;
it does not certify industrial acceptance. Return only the four boolean fields
pore, deposit, discontinuity, stain as a JSON object. Do not provide explanations.'''
SCHEMA = {'type': 'object', 'properties': {key: {'type': 'boolean'} for key in CLASSES},
          'required': list(CLASSES), 'additionalProperties': False}
GENERATION = {'temperature': 0, 'maxOutputTokens': 2048,
              'responseMimeType': 'application/json', 'responseJsonSchema': SCHEMA}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build_payload(image_bytes, prompt=None):
    if not image_bytes.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('Expected a PNG file')
    return {'contents': [{'role': 'user', 'parts': [
        {'text': PROMPT if prompt is None else prompt},
        {'inlineData': {'mimeType': 'image/png',
                        'data': base64.b64encode(image_bytes).decode('ascii')}}]}],
        'generationConfig': GENERATION}


def parse_prediction(response):
    candidates = response.get('candidates', [])
    if len(candidates) != 1:
        raise ValueError('Expected exactly one response candidate')
    candidate = candidates[0]
    if candidate.get('finishReason') != 'STOP':
        raise ValueError(f'Incomplete response: {candidate.get("finishReason", "unknown")}')
    parts = candidate.get('content', {}).get('parts', [])
    answer = ''.join(p.get('text', '') for p in parts if not p.get('thought', False))
    prediction = json.loads(answer)
    if not isinstance(prediction, dict) or set(prediction) != set(CLASSES):
        raise ValueError('Unexpected prediction fields')
    if any(type(prediction[k]) is not bool for k in CLASSES):
        raise ValueError('All class values must be JSON booleans')
    return {k: prediction[k] for k in CLASSES}


def validate_record(record, task, model):
    expected = {k: v for k, v in task.items() if k != 'path'}
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f'Saved result does not match current input: {task["sample_id"]} {key}')
    if record.get('requested_model') != model:
        raise ValueError('Saved result uses another model')
    if record.get('status') == 'ok':
        if parse_prediction(record.get('raw_response', {})) != record.get('prediction'):
            raise ValueError('Saved successful response failed validation')
    elif record.get('status') != 'error':
        raise ValueError('Unknown status in saved result')


def archive_record(output, data):
    # Content-addressed history preserves every previous error and successful
    # attempt. No previously saved result is deleted or changed in history.
    history = output / 'attempt_history'
    history.mkdir(exist_ok=True)
    destination = history / f'{digest(data)}.json'
    if not destination.exists():
        destination.write_bytes(data)


def run_summary(output, tasks):
    summary = {'planned': len(tasks), 'successful': 0, 'failed': 0,
               'pending': 0, 'completed': False, 'accuracy_evaluated': False}
    for task in tasks:
        path = output / f'{task["sample_id"]}.{task["variant"]}.json'
        if not path.exists():
            summary['pending'] += 1
        else:
            record = json.loads(path.read_text(encoding='utf-8'))
            summary['successful' if record['status'] == 'ok' else 'failed'] += 1
    attempts = [json.loads(p.read_text(encoding='utf-8'))
                for p in (output / 'attempt_history').glob('*.json')]
    # Resume can archive the same JSON with LF and Windows CRLF encodings.
    # Preserve all history files, but count equivalent records only once.
    unique_attempts = {json.dumps(r, sort_keys=True, separators=(',', ':')): r
                       for r in attempts}
    summary['history_record_files'] = len(attempts)
    summary['duplicate_history_copies'] = len(attempts) - len(unique_attempts)
    summary['recorded_attempts'] = len(unique_attempts)
    summary['failed_attempts_including_history'] = sum(r['status'] == 'error' for r in unique_attempts.values())
    summary['completed'] = summary['successful'] == summary['planned']
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='gemini-3.1-flash-lite')
    parser.add_argument('--prompt-file', type=Path,
                        help='Optional development prompt; changing it requires a separate output directory')
    parser.add_argument('--samples', nargs='+', default=['dev_001', 'dev_004', 'dev_006'])
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--input', type=Path, default=ROOT / 'outputs/preprocessing-v1/variants')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gemini-pilot-v1')
    parser.add_argument('--interval', type=float, default=6.0)
    parser.add_argument('--timeout', type=float, default=300.0)
    parser.add_argument('--resume', action='store_true',
                        help='Preserve validated successes; retry failed/missing tasks from the identical experiment')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    effective_prompt = args.prompt_file.read_text(encoding='utf-8').strip() if args.prompt_file else PROMPT
    if not effective_prompt:
        raise ValueError('Prompt must not be empty')
    if not re.fullmatch(r'gemini-[a-zA-Z0-9._-]+', args.model):
        raise ValueError('Invalid model identifier')
    if args.interval < 5:
        raise ValueError('Keep at least five seconds between request starts')
    if args.timeout < 1:
        raise ValueError('Timeout must be positive')
    if len(set(args.samples)) != len(args.samples) or len(set(args.variants)) != len(args.variants):
        raise ValueError('Duplicate sample IDs or variants')
    if len(args.samples) * len(args.variants) > 30:
        raise ValueError('Pilot is limited to 30 requests; use a separate full-experiment runner later')
    tasks = []
    for sample in args.samples:
        if not re.fullmatch(r'dev_\d{3}', sample):
            raise ValueError('Only anonymous development IDs are accepted')
        for variant in args.variants:
            path = args.input / variant / f'{sample}.png'
            image_bytes = path.read_bytes()
            build_payload(image_bytes, effective_prompt)
            tasks.append({'sample_id': sample, 'variant': variant,
                          'sha256': digest(image_bytes), 'path': path})
    identity = {'model_requested': args.model, 'prompt': effective_prompt,
                'prompt_sha256': digest(effective_prompt.encode()), 'generation_config': GENERATION,
                'images': [{k: v for k, v in t.items() if k != 'path'} for t in tasks],
                'ground_truth_supplied': False}
    cached, previous = set(), []
    config_path = args.output / 'run_config.json'
    if args.resume:
        if not config_path.is_file():
            raise ValueError('Resume requires an existing run_config.json')
        saved_config = json.loads(config_path.read_text(encoding='utf-8'))
        for field, value in identity.items():
            if saved_config.get(field) != value:
                raise ValueError(f'Resume refused: experiment configuration differs at {field}')
        for task in tasks:
            path = args.output / f'{task["sample_id"]}.{task["variant"]}.json'
            if path.exists():
                data = path.read_bytes()
                record = json.loads(data)
                validate_record(record, task, args.model)
                previous.append(data)
                if record['status'] == 'ok':
                    cached.add((task['sample_id'], task['variant']))
    elif args.output.exists() and not args.dry_run:
        raise FileExistsError('Existing run is preserved. Use --resume for identical inputs/model/prompt.')
    remaining = len(tasks) - len(cached)
    print(f'Model: {args.model}; total tasks: {len(tasks)}; '
          f'cached successful: {len(cached)}; requests remaining: {remaining}', flush=True)
    print('Development access/format pilot, not a final accuracy experiment.', flush=True)
    if args.dry_run:
        print('DRY RUN OK: images validated; no key read, no API call, no output files created.')
        return 0
    if remaining == 0:
        print('All tasks already succeeded. No requests sent; no key read.')
        return 0
    key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not key:
        with warnings.catch_warnings():
            warnings.simplefilter('error', getpass.GetPassWarning)
            key = getpass.getpass('Gemini API key (hidden; paste here, then Enter): ').strip()
    if not key:
        raise ValueError('No API key supplied')
    args.output.mkdir(parents=True, exist_ok=args.resume)
    if not args.resume:
        run_config = {**identity, 'created_utc': utc_now(),
                  'purpose': 'development_access_and_format_pilot',
                  'request_interval_seconds': args.interval, 'automatic_retries': 0,
                  'request_timeout_seconds': args.timeout}
        config_path.write_text(json.dumps(run_config, indent=2), encoding='utf-8')
    for data in previous:
        archive_record(args.output, data)
    sessions = args.output / 'sessions'
    sessions.mkdir(exist_ok=True)
    session_time = utc_now()
    session = {'started_utc': session_time, 'resume': args.resume,
               'cached_successful': len(cached), 'requests_remaining': remaining,
               'timeout_seconds': args.timeout, 'interval_seconds': args.interval,
               'automatic_retries': 0}
    (sessions / f'{digest(session_time.encode())}.json').write_text(json.dumps(session, indent=2), encoding='utf-8')
    summary = run_summary(args.output, tasks)
    last_start = None
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{args.model}:generateContent'
    for i, task in enumerate(tasks, 1):
        if (task['sample_id'], task['variant']) in cached:
            print(f'[{i}/{len(tasks)}] {task["sample_id"]} {task["variant"]}: CACHED (no request)', flush=True)
            continue
        if last_start is not None:
            time.sleep(max(0, args.interval - (time.monotonic() - last_start)))
        payload = build_payload(task['path'].read_bytes(), effective_prompt)
        request = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'),
                                         headers={'Content-Type': 'application/json', 'x-goog-api-key': key},
                                         method='POST')
        record = {k: v for k, v in task.items() if k != 'path'}
        record.update({'requested_model': args.model, 'started_utc': utc_now(),
                       'request_timeout_seconds': args.timeout})
        last_start = time.monotonic()
        status = 'error'
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                raw = json.loads(response.read().decode('utf-8'))
            record['raw_response'] = raw
            record['prediction'] = parse_prediction(raw)
            record['returned_model_version'] = raw.get('modelVersion')
            status = 'ok'
            print(f'[{i}/{len(tasks)}] {task["sample_id"]} {task["variant"]}: '
                  + json.dumps(record['prediction']), flush=True)
        except urllib.error.HTTPError as exc:
            record['http_status'] = exc.code
            record['error_body'] = exc.read().decode('utf-8', errors='replace').replace(key, '[REDACTED]')
            print(f'HTTP {exc.code}: stopped; no automatic retry. Error saved in run output.', flush=True)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            record['error'] = str(exc).replace(key, '[REDACTED]')
            record['error_type'] = type(exc).__name__
            print(f'{record["error_type"]}: {record["error"]}. Stopped; details saved.', flush=True)
        record['status'] = status
        record['duration_seconds'] = round(time.monotonic() - last_start, 3)
        # Redact any accidental occurrence in a server error/response before saving.
        serialized = json.dumps(record, indent=2).replace(key, '[REDACTED]')
        archive_record(args.output, serialized.encode('utf-8'))
        (args.output / f'{task["sample_id"]}.{task["variant"]}.json').write_text(serialized, encoding='utf-8')
        summary = run_summary(args.output, tasks)
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        if status != 'ok':
            break
    key = ''
    print(json.dumps(summary, indent=2))
    print(f'Results: {args.output.resolve()}')
    return 0 if summary['completed'] else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, getpass.GetPassWarning) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(1)
