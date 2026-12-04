"""Checks for the current model, owned inputs and import boundary."""
import ast
from pathlib import Path
import torch
import sys
import importlib.metadata
from neural_shadow.common.io import read_json,sha256
from neural_shadow.common.project import find_project_root,resolve_project_path
from .fusion_model import V14FusionHead


def validate_environment(root=None):
    root=Path(root) if root else find_project_root()
    versions={}
    for line in (root/'neural_shadow/requirements.lock').read_text(encoding='utf8').splitlines():
        if line.startswith(('numpy==','torch==')):
            name,expected=line.split('==');actual=importlib.metadata.version(name)
            if actual!=expected:raise ValueError(f'Validated dependency differs: {name}: {actual} != {expected}')
            versions[name]=actual
    if sys.version_info[:3]!=(3,13,14):raise ValueError('Validated environment requires Python 3.13.14')
    return dict(passed=True,python=sys.version.split()[0],packages=versions)


def validate_model_identity(root=None):
    root=Path(root) if root else find_project_root()
    manifest=read_json(root/'neural_shadow/models/v14_small/manifest.json')
    for key in ('checkpoint','feature_backbone','reference_bootstrap'):
        row=manifest[key]
        if sha256(root/row['path'])!=row['sha256']:raise ValueError('Model identity changed: '+key)
    model=V14FusionHead();saved=torch.load(root/manifest['checkpoint']['path'],weights_only=True,map_location='cpu')
    model.load_state_dict(saved['state'],strict=True)
    if sum(p.numel() for p in model.parameters())!=602:raise ValueError('Selected architecture changed')
    return dict(passed=True,model_id=manifest['id'],parameters=602)


def validate_input_manifest(root=None,*,hashes=True,full_reproduction=False):
    root=Path(root) if root else find_project_root()
    manifest=read_json(root/'neural_shadow/datasets/v14/queries/manifest.json');missing=[];changed=[];count=queries=0
    for domain in manifest['domains'].values():
        if domain.get('test_pixel_groups'):raise ValueError('Sealed pixels entered current training inputs')
        for row in domain['shards']:
            p=root/row['path'];count+=1;queries+=row['queries']
            if not p.is_file():missing.append(row['path'])
            elif hashes and sha256(p)!=row['sha256']:changed.append(row['path'])
    recapture=[]
    plan=read_json(root/'neural_shadow/configs/v14/capture_plan.json')
    for name,spec in plan['captures'].items():
        capture=root/spec['output']
        if not (capture/'complete.json').is_file() or not any(capture.glob('g*/f*/*.f32*.gz')):recapture.append(name)
    bootstrap=root/'neural_shadow/datasets/v14/bootstrap/manifest.json'
    bootstrap_ready=all((root/plan['captures'][name]['output']/'audit.json').is_file() and
        read_json(root/plan['captures'][name]['output']/'audit.json')['passed']
        for name in ('spatial_pairs','bootstrap_motion'))
    full_ready=bootstrap_ready and not missing and not changed
    return dict(passed=not missing and not changed and (full_ready if full_reproduction else True),
        query_shards=count,queries=queries,missing=missing,changed=changed,
        full_reproduction_ready=full_ready,recapture_required=recapture,
        bootstrap_capture_ready=bootstrap_ready,all_raw_queries_rebuild_ready=not any(n!='base_validation' for n in recapture),
        bootstrap_queries_available=bootstrap.is_file(),
        scope='Current final-training tensors; complete upstream reproduction is reported separately')


def validate_source_boundary(root=None):
    root=Path(root) if root else find_project_root();directory=root/'neural_shadow/src/neural_shadow';failures=[];count=0
    for path in directory.rglob('*.py'):
        tree=ast.parse(path.read_text(encoding='utf-8-sig'));count+=1
        for node in ast.walk(tree):
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                names=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module or '']
                if any('optimization' in n or 'research_archive' in n for n in names):failures.append(str(path))
    if (directory/'optimization').exists():failures.append('Historical optimization package is still active')
    return dict(passed=not failures,modules=count,failures=failures)
