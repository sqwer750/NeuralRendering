"""检查当前模型、已拥有的输入和导入边界。"""
import ast
from pathlib import Path
import torch
import sys
import importlib.metadata
from neural_shadow.common.io import read_json,sha256
from neural_shadow.common.project import find_project_root,resolve_project_path
from .fusion_model import V14FusionHead
from .bootstrap_data import bootstrap_capture_paths, read_bootstrap_capture, select_bootstrap_inputs, validate_bootstrap_dataset
from .query_data import SUPPLEMENTAL_DOMAIN, query_domain_entry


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
    for key in ('checkpoint','feature_backbone'):
        row=manifest[key]
        if sha256(root/row['path'])!=row['sha256']:raise ValueError('Model identity changed: '+key)
    model=V14FusionHead();saved=torch.load(root/manifest['checkpoint']['path'],weights_only=True,map_location='cpu')
    model.load_state_dict(saved['state'],strict=True)
    if sum(p.numel() for p in model.parameters())!=602:raise ValueError('Selected architecture changed')
    return dict(passed=True,model_id=manifest['id'],parameters=602)


def validate_input_manifest(root=None, *, hashes=True, full_reproduction=False, query_manifest=None,
                            bootstrap_dataset=None, spatial_capture=None, temporal_capture=None):
    root = Path(root).resolve() if root is not None else find_project_root()
    configs = root / 'neural_shadow/configs/v14'
    training = read_json(configs / 'training.json')
    manifest_path = resolve_project_path(query_manifest if query_manifest is not None else training['query_manifest'], root)
    manifest = read_json(manifest_path)
    missing, changed, domain_errors = [], [], {}
    count = queries = 0
    for name in (*training['base_counts'], SUPPLEMENTAL_DOMAIN):
        try:
            domain = query_domain_entry(manifest, name)
        except (KeyError, ValueError) as error:
            domain_errors[name] = str(error)
            continue
        for shard in domain['shards']:
            path = resolve_project_path(shard['path'], root)
            count += 1
            queries += shard['queries']
            if not path.is_file():
                missing.append(shard['path'])
            elif hashes and sha256(path) != shard['sha256']:
                changed.append(shard['path'])

    dataset, captures = select_bootstrap_inputs(root, bootstrap_dataset=bootstrap_dataset,
                                                spatial_capture=spatial_capture, temporal_capture=temporal_capture)
    bootstrap_config = read_json(configs / 'bootstrap_training.json')
    capture_paths = captures or bootstrap_capture_paths(root)
    frame_counts = dict(spatial_pairs=bootstrap_config['spatial_frames'], bootstrap_motion=bootstrap_config['temporal_frames'])
    capture_errors = {}
    for name, capture in capture_paths.items():
        try:
            read_bootstrap_capture(capture, frame_counts[name], configs / 'unity_capture_settings.json')
        except (OSError, KeyError, ValueError) as error:
            capture_errors[name] = str(error)
    dataset_ready = False
    bootstrap_error = None
    if dataset is not None:
        try:
            validate_bootstrap_dataset(dataset, bootstrap_config, hashes=hashes)
            dataset_ready = True
        except (OSError, KeyError, ValueError) as error:
            bootstrap_error = str(error)

    recapture = []
    plan = read_json(configs / 'capture_plan.json')['captures']
    for name, spec in plan.items():
        if name in capture_paths:
            if name in capture_errors:
                recapture.append(name)
            continue
        capture = root / spec['output']
        if not (capture / 'complete.json').is_file() or not any(capture.glob('g*/f*/*.f32*.gz')):
            recapture.append(name)
    final_ready = not (missing or changed or domain_errors)
    full_ready = final_ready and (dataset_ready if dataset is not None else not capture_errors)
    return dict(passed=final_ready and (full_ready if full_reproduction else True),
                query_shards=count, queries=queries, missing=missing, changed=changed, domain_errors=domain_errors,
                query_manifest=str(manifest_path), bootstrap_dataset=str(dataset) if dataset is not None else None,
                bootstrap_dataset_error=bootstrap_error, bootstrap_capture_errors=capture_errors,
                full_reproduction_ready=full_ready, recapture_required=recapture,
                bootstrap_capture_ready=not capture_errors,
                all_raw_queries_rebuild_ready=not any(name != 'base_validation' for name in recapture),
                bootstrap_queries_available=dataset_ready,
                scope='Training inputs for the selected V14 reproduction path')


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
