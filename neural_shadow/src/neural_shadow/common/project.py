"""项目路径是明确的，或者不需要添加导入搜索路径就能发现。"""
from pathlib import Path

def find_project_root(start=None):
    candidates = [Path(start or Path.cwd()).resolve(), *Path(__file__).resolve().parents]
    for candidate in candidates:
        for parent in [candidate, *candidate.parents]:
            if (parent/'neural_shadow/pyproject.toml').is_file():
                return parent
    raise FileNotFoundError('Pass a project root containing neural_shadow/pyproject.toml')

def resolve_project_path(value, root=None):
    path = Path(value)
    return path if path.is_absolute() else (Path(root) if root else find_project_root())/path
