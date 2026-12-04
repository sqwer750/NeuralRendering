"""Current source ownership; historical receipts never gate execution."""
from pathlib import Path
from .io import sha256
from .project import find_project_root

def current_source_hashes(root=None):
    root = Path(root) if root else find_project_root()
    directory = root/'neural_shadow/src/neural_shadow'
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(directory.rglob('*.py'))}
