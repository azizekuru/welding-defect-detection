"""Run a 12-request development check with only the class definition changed.

This explicitly selected diagnostic set is not a test or performance estimate.
Reuses the original runner's validation/history/resume without changing its
default prompt or previous results. The model receives no annotated sheets.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    command = [sys.executable, str(ROOT / 'scripts/run_gemini_pilot.py'),
               '--model', 'gemini-3.5-flash-lite',
               '--samples', 'dev_001', 'dev_002', 'dev_003', 'dev_006', 'dev_008', 'dev_013',
               '--variants', 'original', 'contrast',
               '--prompt-file', str(ROOT / 'configs/prompts/discontinuity_v2.txt'),
               '--output', str(ROOT / 'outputs/gemini-3.5-prompt-v2-check'),
               '--timeout', '300']
    if args.dry_run:
        command.append('--dry-run')
    if args.resume:
        command.append('--resume')
    print('Development diagnostic: same model/images/processing; only the discontinuity definition changes.', flush=True)
    return subprocess.run(command, check=False).returncode


if __name__ == '__main__':
    sys.exit(main())
