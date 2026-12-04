"""Current source ownership; historical receipts never gate execution."""
from pathlib import Path
from .io import sha256
from .project import find_project_root
import shutil
import sys

def current_source_hashes(root=None):
    root = Path(root) if root else find_project_root()
    directory = root/'neural_shadow/src/neural_shadow'
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(directory.rglob('*.py'))}


def snapshot_run_sources(output,root=None):
    root=Path(root) if root else find_project_root();output=Path(output)
    for name,digest in current_source_hashes(root).items():
        target=output/'source_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha256(target)!=digest:raise ValueError('Saved run source changed: '+name)
        if not target.exists():shutil.copy2(root/name,target)


def current_environment(root=None):
    import torch
    import numpy as np
    root=Path(root) if root else find_project_root()
    return dict(python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        requirements_sha256=sha256(root/'neural_shadow/requirements.lock'))
