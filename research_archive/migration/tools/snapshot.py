"""Capture the actual working tree, including uncommitted files, before migration."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'research_archive'
RECEIPTS = ARCHIVE / 'migration'
SKIP = {'.git', '.venv', 'research_archive', 'Library', 'Temp', 'obj', 'Logs',
        '__pycache__', '.pytest_cache', '.playwright-cli', 'tiny-cuda-nn-src'}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    target = RECEIPTS / 'before_inventory.jsonl'
    if target.exists():
        raise FileExistsError(target)
    status = subprocess.run(['git', 'status', '--porcelain=v1', '-uall'], cwd=ROOT,
                            capture_output=True, check=True).stdout
    (RECEIPTS / 'before_git_status.txt').write_bytes(status)
    source = ARCHIVE / 'pre_refactor_sources'
    roots = ['neural_shadow/src', 'neural_shadow/configs', 'neural_shadow/contracts',
             'neural_shadow/scripts', 'neural_shadow/tests', 'neural_shadow/cli',
             'neural_shadow/docs', 'Packages/com.portfolio.neural-shadow',
             'NeuralRendering/Assets/NeuralShadow', 'NeuralRendering/Assets/Editor',
             'NeuralRendering/ProjectSettings', 'NeuralRendering/Packages']
    for rel in roots:
        p = ROOT / rel
        if p.exists():
            shutil.copytree(p, source / rel, ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=False)
    for p in list(ROOT.glob('*.cmd')) + [ROOT/'neural_shadow/README.md', ROOT/'neural_shadow/pyproject.toml', ROOT/'.gitignore']:
        dest = source / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    count = size = 0
    start = last = time.monotonic()
    with target.open('x', encoding='utf8') as stream:
        for folder, dirs, files in os.walk(ROOT):
            dirs[:] = sorted(d for d in dirs if d not in SKIP)
            for name in sorted(files):
                p = Path(folder) / name
                if p.is_symlink():
                    raise ValueError('Unexpected symlink: ' + str(p))
                n = p.stat().st_size
                row = dict(path=p.relative_to(ROOT).as_posix(), bytes=n, sha256=sha256(p))
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                count += 1; size += n
                if time.monotonic() - last > 20:
                    print(json.dumps(dict(files=count, bytes=size, seconds=round(time.monotonic()-start))), flush=True)
                    last = time.monotonic()
    (RECEIPTS / 'snapshot.json').write_text(json.dumps(dict(files=count, bytes=size,
        source_snapshot=str(source.relative_to(ROOT)), excludes=sorted(SKIP),
        seconds=time.monotonic()-start), indent=2), encoding='utf8')
    print(json.dumps(dict(completed=True, files=count, bytes=size)), flush=True)


if __name__ == '__main__':
    main()
