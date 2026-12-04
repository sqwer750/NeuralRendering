"""Retain failed-run evidence and remove only task-created invalid float caches."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
TARGET=ROOT/'research_archive/migration/failed_captures'
if len(sys.argv)>1:TARGET=TARGET/sys.argv[1]


def main():
    before={json.loads(line)['path'] for line in (ROOT/'research_archive/migration/before_inventory.jsonl').read_text(encoding='utf8').splitlines()}
    TARGET.mkdir(parents=True,exist_ok=True);deleted=bytes_removed=0
    log=TARGET/'discarded_generated_float_buffers.jsonl'
    with log.open('x',encoding='utf8') as receipt:
        for name,keep in [('spatial_pairs','g620000/f000'),('bootstrap_motion','g620091/f084')]:
            source=ROOT/'neural_shadow/datasets/v14/captures'/name;target=TARGET/name
            if not source.resolve().is_relative_to(ROOT/'neural_shadow/datasets/v14/captures') or not target.resolve().is_relative_to(TARGET):raise ValueError('Outside task-created directories')
            if target.exists():raise FileExistsError(target)
            for path in source.rglob('*'):
                if path.is_file() and path.relative_to(ROOT).as_posix() in before:raise ValueError('Refusing to discard a pre-migration file')
            shutil.move(str(source),str(target))
            for path in target.rglob('*.f32x.gz'):
                if path.parent.relative_to(target).as_posix()==keep:continue
                if not path.resolve().is_relative_to(target.resolve()):raise ValueError('Outside failed capture')
                digest=hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
                size=path.stat().st_size
                receipt.write(json.dumps(dict(path=path.relative_to(ROOT).as_posix(),bytes=size,sha256=digest.hexdigest(),
                    reason='Task-generated invalid skybox-background capture; pre-existing project files untouched'))+'\n')
                receipt.flush();path.unlink();deleted+=1;bytes_removed+=size
            print(json.dumps(dict(profile=name,deleted_generated_buffers=deleted,bytes_released=bytes_removed)),flush=True)
    (TARGET/'summary.json').write_text(json.dumps(dict(deleted_generated_buffers=deleted,bytes_released=bytes_removed,
        retained='All capture metadata, manifests, audits, geometry witnesses and one full numerical example per profile',
        pre_existing_files_deleted=0),indent=2),encoding='utf8')


if __name__=='__main__':main()
