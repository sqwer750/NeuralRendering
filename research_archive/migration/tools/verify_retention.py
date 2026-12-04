"""Check each pre-existing project payload at its mapped or frozen location."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time

ROOT=next(p for p in [Path.cwd(),*Path(__file__).resolve().parents]
          if (p/'neural_shadow/pyproject.toml').is_file())
ARCHIVE=ROOT/'research_archive'
MIGRATION=ARCHIVE/'migration'


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def main():
    moves=[]
    for p in MIGRATION.glob('*.json'):
        value=json.loads(p.read_text(encoding='utf8'))
        if isinstance(value,list):moves.extend(row for row in value if isinstance(row,dict) and 'source' in row and 'target' in row)
    moves.sort(key=lambda row:-len(row['source']))
    (ARCHIVE/'path_map.json').write_text(json.dumps(moves,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    rows=[json.loads(line) for line in (MIGRATION/'before_inventory.jsonl').read_text(encoding='utf8').splitlines()]
    introduced=[r for r in rows if r['path'].startswith('tools/restructure_v14/')]
    rows=[r for r in rows if not r['path'].startswith('tools/restructure_v14/')]
    ide_changes=[r for r in rows if r['path'].startswith('NeuralRendering/') and r['path'].endswith(('.csproj','.slnx','.sln'))]
    rows=[r for r in rows if r not in ide_changes]
    def check(row):
        relative=row['path'];candidates=[]
        for move in moves:
            source=move['source'].replace('\\','/').rstrip('/')
            if relative==source or relative.startswith(source+'/'):
                candidates.append(ROOT/(move['target'].replace('\\','/')+relative[len(source):]))
        candidates.extend([ROOT/relative,ARCHIVE/'original_layout'/relative,ARCHIVE/'pre_refactor_sources'/relative])
        seen=set()
        for path in candidates:
            if path in seen:continue
            seen.add(path)
            if path.is_file() and path.stat().st_size==row['bytes'] and sha(path)==row['sha256']:
                return dict(row,retained_path=path.relative_to(ROOT).as_posix(),verified=True)
        return dict(row,verified=False,candidates=[str(p.relative_to(ROOT)) for p in seen])
    start=last=time.monotonic();failures=[];count=size=0
    with (ARCHIVE/'inventory.jsonl').open('w',encoding='utf8') as stream,ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(check,rows):
            count+=1;size+=result['bytes'];stream.write(json.dumps(result,ensure_ascii=False)+'\n')
            if not result['verified']:failures.append(result)
            if time.monotonic()-last>20:
                print(json.dumps(dict(verified=count-len(failures),checked=count,total=len(rows),failures=len(failures))),flush=True)
                last=time.monotonic()
    report=dict(passed=not failures,checked=count,bytes=size,failures=failures,seconds=time.monotonic()-start,
        introduced_migration_tool_files_excluded=len(introduced),
        regenerated_ide_files_excluded=[r['path'] for r in ide_changes],
        scope='Every pre-migration project file except declared generated caches and newly introduced migration tools')
    (MIGRATION/'retention_verification.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='failures'}),flush=True)
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
