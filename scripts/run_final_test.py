"""Run or resume the frozen holdout protocol. Never tune against its results."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    prepared = ROOT / 'outputs/final-test-v1'
    command = [sys.executable, str(ROOT / 'scripts/run_development.py'),
               '--model', 'gemini-3.5-flash-lite', '--input', str(prepared / 'variants'),
               '--test-plan', str(prepared / 'test_plan.json'),
               '--protocol', str(ROOT / 'configs/final_protocol_v1.json'),
               '--truth', str(prepared / 'private_manifest.csv'),
               '--output', str(ROOT / 'outputs/gemini-3.5-final-test-v1')]
    if args.dry_run:
        command.append('--dry-run')
    return subprocess.run(command, check=False).returncode


if __name__ == '__main__':
    sys.exit(main())
