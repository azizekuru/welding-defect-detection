"""Copy original LoHi-WELD images and annotations without k-fold duplicates."""
import argparse
import hashlib
import shutil
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--destination', type=Path, default=Path('data/lohi-weld'))
    args = parser.parse_args()
    source, destination = args.source.resolve(), args.destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Source and destination must be separate directories')
    folders = ('low_resolution_welds', 'high_resolution_welds')
    for name in folders:
        if not (source / name).is_dir():
            raise FileNotFoundError(source / name)
    copied = reused = 0
    for name in folders:
        target = destination / name
        target.mkdir(parents=True, exist_ok=True)
        for path in sorted((source / name).iterdir()):
            if path.suffix.lower() not in ('.jpg', '.json', '.yolo'):
                continue
            output = target / path.name
            if output.exists():
                if digest(path) != digest(output):
                    raise FileExistsError(f'Different file already exists: {output}')
                reused += 1
                continue
            shutil.copy2(path, output)
            if digest(path) != digest(output):
                raise OSError(f'Copy verification failed: {output}')
            copied += 1
    print(f'Copied {copied}; already present and identical: {reused}')


if __name__ == '__main__':
    main()
