"""One-time extraction of the accepted mathematical implementation.

This migration utility is archived after use; current modules never import it.
AST extraction preserves operation order while removing historical imports.
"""
import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/'neural_shadow/src/neural_shadow'
OUT = ROOT/'tools/restructure_v14/staging/neural_shadow'
MAPPING = []


class Rename(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def visit_Name(self, node):
        node.id = self.names.get(node.id, node.id)
        return node

    def visit_FunctionDef(self, node):
        node.name = self.names.get(node.name, node.name)
        return self.generic_visit(node)

    def visit_ClassDef(self, node):
        node.name = self.names.get(node.name, node.name)
        return self.generic_visit(node)


def extract(file, names, renames=None):
    source = OLD/file
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    nodes = []
    for name in names:
        node = next(n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
        MAPPING.append(dict(source=source.relative_to(ROOT).as_posix(), symbol=name,
                            line=node.lineno, target_symbol=(renames or {}).get(name, name)))
        nodes.append(Rename(renames or {}).visit(copy.deepcopy(node)))
    return '\n\n\n'.join(ast.unparse(ast.fix_missing_locations(n)) for n in nodes)


def write(rel, content):
    p = OUT/rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content.strip()+'\n', encoding='utf8')


def main():
    for package in ['', 'common', 'backbone_v3', 'v14']:
        write((package+'/' if package else '')+'__init__.py', '"""'+('Current V3 backbone and final V14 pipeline.' if not package else package.replace('_',' ')+'.')+'"""')
    write('common/project.py', '''
"""Project paths are explicit or discovered without adding import search paths."""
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
''')
    write('common/io.py', '''
"""Streaming identities and atomic records for current inputs and outputs."""
import hashlib
import json
import os
from pathlib import Path

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\\n', encoding='utf8')
    os.replace(temporary, path)
''')
    write('common/randomness.py', '"""Reproducible initialization and model tensor identities."""\nimport hashlib\nimport os\nimport random\nimport numpy as np\nimport torch\nfrom torch import nn\n\n'+extract('training/engine.py', ['seed_everything', 'state_dict_sha256']))
    write('common/provenance.py', '''
"""Current source ownership; historical receipts never gate execution."""
from pathlib import Path
from .io import sha256
from .project import find_project_root

def current_source_hashes(root=None):
    root = Path(root) if root else find_project_root()
    directory = root/'neural_shadow/src/neural_shadow'
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(directory.rglob('*.py'))}
''')
    write('common/float_buffers.py', '"""Lossless float32 scalar, byte-plane and NSX1 capture storage."""\nimport gzip\nfrom pathlib import Path\nimport numpy as np\n\n'+extract('optimization/v6_codec.py', ['encode','decode','encode_xor','decode_xor_array','decode_xor','read_buffer','has_buffer','read_array']))
    write('backbone_v3/model.py', '"""V3 spatial feature backbone; tensor names preserve checkpoint compatibility."""\nimport numpy as np\nimport torch\nfrom torch import nn\nimport torch.nn.functional as F\n\n'+extract('optimization/v3.py',['Model'],{'Model':'V3SpatialBackbone'}))
    write('backbone_v3/resolve.py', '"""Geometry-aware native reconstruction used by the frozen backbone."""\nimport numpy as np\nimport torch\nimport torch.nn.functional as F\n\n'+extract('optimization/v3_quality.py',['decode_normal','resolve'],{'resolve':'resolve_native_shadow'}))
    write('backbone_v3/inference.py', '"""Load frozen V3 and reproduce its capture precision explicitly."""\nimport types\nimport numpy as np\nimport torch\nimport torch.nn.functional as F\nfrom .model import V3SpatialBackbone\nfrom .resolve import resolve_native_shadow\nfrom neural_shadow.v14.capture_data import array_to_tensor\nfrom neural_shadow.common.project import resolve_project_path\n\nBASELINE=resolve_project_path("neural_shadow/models/v3_backbone/selected.pt")\n\n'+extract('optimization/v6.py',['model_from','predict_native'],{'model_from':'load_v3_backbone','Model':'V3SpatialBackbone','predict_native':'predict_v3_native','tensor':'array_to_tensor','resolve':'resolve_native_shadow'}))
    # V3's own study remains available, with its earlier-model comparisons removed.
    v3_names={'Model':'V3SpatialBackbone','rows':'read_v3_records','frame':'load_v3_frame','validate':'validate_v3_dataset','evaluate':'evaluate_v3_model','patch_pool':'build_v3_patch_pool','train':'train_v3_backbone'}
    v3_source=extract('optimization/v3.py',['rows','frame','validate','evaluate','patch_pool','train'],v3_names)
    original=ast.parse((OLD/'optimization/v3.py').read_text(encoding='utf-8-sig'))
    configs=next(n for n in original.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIGS' for t in n.targets))
    v3_source=v3_source.replace("protocol.parent / 'optimization_v3_formal.json'", "protocol.parent / 'capture_manifest.json'")
    v3_source=v3_source.replace("Path(__file__).resolve().parents[3] / 'configs/optimization_v3_training.json'", "find_project_root() / 'neural_shadow/configs/backbone_v3/training.json'")
    write('backbone_v3/training.py','"""V3 training and held-out evaluation, independent of earlier model code."""\nimport argparse\nimport copy\nimport gzip\nimport hashlib\nimport json\nimport time\nfrom pathlib import Path\nimport numpy as np\nimport torch\nfrom .model import V3SpatialBackbone\nfrom neural_shadow.common.randomness import seed_everything,state_dict_sha256\nfrom neural_shadow.common.project import find_project_root\n\n'+ast.unparse(configs)+'\n\n'+v3_source)
    write('v14/bootstrap_model.py', '''
"""The 441-parameter temporal initialization head, trained with frozen V3 features."""
import torch
from torch import nn

class TemporalBootstrapHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(17,16), nn.ReLU(), nn.Linear(16,9))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        with torch.no_grad():
            self.layers[-1].bias[0] = 4
'''+ '\n'+ '\n'.join('    '+line for line in extract('optimization/v9.py',['Fusion']).split('    def forward',1)[1].join(['def forward','']).splitlines()) if False else '''
"""The 441-parameter temporal initialization head, trained with frozen V3 features."""
import torch
from torch import nn

'''+extract('optimization/v9.py',['Fusion'],{'Fusion':'TemporalBootstrapHead'}).replace("def __init__(self, variant='temporal_joint'):", 'def __init__(self):').replace('        self.variant = variant\n',''))
    write('v14/fusion_model.py', '''
"""Accepted 602-parameter small head: temporal mixture plus bounded spatial residual.

The V3 CNN is an independent frozen feature producer, not part of these 602 parameters.
"""
import torch
from torch import nn
from .bootstrap_model import TemporalBootstrapHead

class V14FusionHead(TemporalBootstrapHead):
    def __init__(self, maximum_residual=0.1):
        super().__init__()
        self.maximum_residual = maximum_residual
        self.spatial_head = nn.Sequential(nn.Linear(8,16), nn.ReLU(), nn.Linear(16,1))
        nn.init.zeros_(self.spatial_head[-1].weight)
        nn.init.zeros_(self.spatial_head[-1].bias)

    def correction(self, features):
        return self.maximum_residual*self.spatial_head(features[...,:8]).squeeze(-1).tanh()

    def forward(self, x, bases, active, reactive, classic):
        learned = super().forward(x[...,:16], bases, active, reactive, classic)
        learned = (learned+self.correction(x)).clamp(0,1)
        local = active & reactive & (x[...,16] > 0.5)
        result = torch.where(local, 0.75*classic+0.25*learned, learned)
        return torch.where(active, result, bases[...,0])
''')
    feature_names={'four_extrema':'surface_id_extrema','align':'align_previous_surface','shift':'shift_neighborhood','native_filter':'filter_native_shadow','prepare':'prepare_native_inputs','tensor':'array_to_tensor','footprint':'bilinear_footprint'}
    features='"""Current spatial and two-frame features; bootstrap and final contracts are explicit."""\nimport numpy as np\nimport torch\nimport torch.nn.functional as F\nfrom .capture_data import array_to_tensor\n\n'
    features+=extract('optimization/v6_checks.py',['four_extrema'],feature_names)+'\n\n'
    features+=extract('optimization/v6.py',['align'],feature_names)+'\n\n'
    features+=extract('optimization/v8.py',['shift','native_filter','prepare','features','footprint'],dict(feature_names,features='build_spatial_anchor_features'))+'\n\n'
    features+=extract('optimization/v9.py',['features','held_current'],dict(feature_names,features='build_bootstrap_features',v8_features='build_spatial_anchor_features',held_current='make_held_inputs'))+'\n\n'
    features+=extract('optimization/v10.py',['features','predict_image'],dict(feature_names,features='build_fusion_features',v9_features='build_bootstrap_features',predict_image='predict_shadow_frame'))
    write('v14/feature_pipeline.py', features)
    write('v14/capture_data.py','"""Explicit development/training capture access; sealed test pixels stay closed."""\nfrom concurrent.futures import ThreadPoolExecutor\nfrom pathlib import Path\nimport numpy as np\nimport torch\nfrom neural_shadow.common.io import read_json\nfrom neural_shadow.common.float_buffers import read_array,has_buffer\n\nRUNTIME_BUFFERS=("native_spatial","geometry","motion","mask","resolve_weights","v3","pcss32")\nLABELS=("teacher_check","teacher","blocker")\n\n'+extract('optimization/v6.py',['metadata','load','tensor'],{'metadata':'read_capture_records','load':'load_capture_frame','tensor':'array_to_tensor'})+'\n\n'+extract('optimization/v10_evaluate.py',['runtime_frames','identity_frame'],{'runtime_frames':'iter_capture_frames','load':'load_capture_frame','identity_frame':'make_identity_frame'})+'\n\n'+extract('optimization/v6_native.py',['static_frames'],{'static_frames':'iter_static_frames'}))
    sampling='"""Exact overlapping-region proposals for bootstrap and final training."""\nimport numpy as np\nimport torch\nfrom .feature_pipeline import bilinear_footprint\n\nQUERY_REGIONS=("receiver","edge","moving","moving_edge","contact","new_or_invalid")\n'
    sampling+=extract('optimization/v7_pool.py',['stratified_indices'],{'stratified_indices':'sample_bootstrap_regions','REGIONS':'BOOTSTRAP_REGIONS'})+'\n\nBOOTSTRAP_REGIONS=QUERY_REGIONS[:5]\n\n'
    sampling+=extract('optimization/v8_pool.py',['take','query'],{'take':'take_query_fields','query':'sample_bootstrap_queries','stratified_indices':'sample_bootstrap_regions','footprint':'bilinear_footprint'})+'\n\n'
    sampling+=extract('optimization/v9_pool.py',['held_queries'],{'held_queries':'sample_held_queries','stratified_indices':'sample_bootstrap_regions','take':'take_query_fields'})+'\n\n'
    sampling+=extract('optimization/v10_sampling.py',['stratified_indices','query'],{'stratified_indices':'sample_regions','query':'sample_training_queries','take':'take_query_fields','REGIONS':'QUERY_REGIONS','footprint':'bilinear_footprint'})+'\n\n'
    sampling+=extract('optimization/v14.py',['draw_queries'],{'draw_queries':'draw_training_indices'})
    write('v14/query_sampling.py',sampling)
    losses='"""Stage-specific training-only normalization and final quality-constrained objective."""\nimport torch\nfrom .query_sampling import QUERY_REGIONS\n\nFIELDS=("x","bases","active","reactive","classic")\n\n'
    losses+=extract('optimization/v8_learning.py',['normalizers'],{'normalizers':'compute_bootstrap_normalizers','REGIONS':'QUERY_REGIONS'})+'\n\n'
    losses+=extract('optimization/v9_learning.py',['loss_weights','objective'],{'loss_weights':'compute_bootstrap_weights','objective':'compute_bootstrap_loss','normalizers':'compute_bootstrap_normalizers'})+'\n\n'
    losses+=extract('optimization/v10_learning.py',['normalizers'],{'normalizers':'compute_query_normalizers','REGIONS':'QUERY_REGIONS'})+'\n\n'
    losses+=extract('optimization/v12_train.py',['domain_weights'],{'domain_weights':'compute_domain_weights','normalizers':'compute_query_normalizers'})+'\n\n'
    losses+=extract('optimization/v14.py',['static_penalty','objective','extra_weights'],{'static_penalty':'compute_static_quality_penalty','objective':'compute_fusion_loss','extra_weights':'compute_extra_weights','normalizers':'compute_query_normalizers'})
    losses=losses.replace("    if mode == 'imitate':\n        return 0.5 * ((held - baseline).square() + (reset - baseline).square())\n",'')
    write('v14/losses.py',losses)
    metrics='"""Region-wise spatial, motion and shadow-change metrics; original gates are diagnostic."""\nimport numpy as np\nimport torch\nimport torch.nn.functional as F\n\nREGIONS=("receiver","edge","moving","moving_edge","contact","new_or_invalid","fallback_influenced","without_fallback")\nGATED=("receiver","edge","moving","moving_edge")\n\n'
    metrics+=extract('optimization/v7_diagnostics.py',['statistics','longest_true','masks_for'],{'statistics':'summarize_values','longest_true':'longest_failure_run','masks_for':'build_evaluation_masks'})+'\n\n'
    metrics+=extract('optimization/v7_evaluate.py',['measure','summarize'],{'measure':'measure_region_errors','summarize':'summarize_sequence_quality','statistics':'summarize_values','longest_true':'longest_failure_run'})+'\n\n'
    metrics+=extract('optimization/v13.py',['shadow_regions','summarize_shadow'],{'shadow_regions':'build_shadow_change_masks','summarize_shadow':'summarize_shadow_change','statistics':'summarize_values'})
    write('v14/metrics.py',metrics)
    receipt=ROOT/'tools/restructure_v14/extraction_map.json'
    receipt.write_text(json.dumps(MAPPING,indent=2),encoding='utf8')
    print(json.dumps({'modules':len(list(OUT.rglob('*.py'))),'extracted_symbols':len(MAPPING)}))


if __name__ == '__main__':
    main()
