"""Package the single canonical Unity implementation without copying research operators."""
from pathlib import Path
import tarfile
import shutil
from neural_shadow.common.io import sha256,write_json
from neural_shadow.common.project import resolve_project_path


def build_unity_package(output,*,root=None):
    source=resolve_project_path('Packages/com.portfolio.neural-shadow',root)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    inventory={p.relative_to(source).as_posix():sha256(p) for p in sorted(source.rglob('*')) if p.is_file()}
    with tarfile.open(output/'com.portfolio.neural-shadow.tgz','w:gz') as archive:
        for relative in inventory:archive.add(source/relative,arcname='package/'+relative,recursive=False)
    write_json(output/'receipt.json',dict(files=inventory,archive_sha256=sha256(output/'com.portfolio.neural-shadow.tgz'),
        scope='Current source packaging only; integration acceptance recorded separately'))
    return inventory
