"""使用当前拥有的捕获代码来建立原始初始化课程。"""
from pathlib import Path
import json
import numpy as np
import torch
from neural_shadow.common.io import read_json,write_json,sha256
from neural_shadow.common.float_buffers import has_buffer
from neural_shadow.common.project import find_project_root
from neural_shadow.common.provenance import current_source_hashes
from .capture_data import LABELS, RUNTIME_BUFFERS, read_capture_records,iter_capture_frames
from .feature_pipeline import prepare_native_inputs,build_spatial_anchor_features,build_bootstrap_features,make_held_inputs
from .query_sampling import sample_bootstrap_queries,sample_held_queries


def select_bootstrap_inputs(root, *, bootstrap_dataset=None, spatial_capture=None, temporal_capture=None):
    """返回现有的数据集或用于构建它的两个捕获。"""
    explicit_capture = spatial_capture is not None or temporal_capture is not None
    if bootstrap_dataset is not None:
        if explicit_capture:
            raise ValueError('--bootstrap-dataset and capture overrides are mutually exclusive')
        return Path(bootstrap_dataset).resolve(), {}
    default_dataset = root / 'neural_shadow/datasets/v14/bootstrap'
    if not explicit_capture and (default_dataset / 'manifest.json').is_file():
        return default_dataset, {}
    return None, bootstrap_capture_paths(root, spatial_capture, temporal_capture)


def bootstrap_capture_paths(root, spatial_capture=None, temporal_capture=None):
    plan = read_json(root / 'neural_shadow/configs/v14/capture_plan.json')['captures']
    return {
        name: Path(override).resolve() if override is not None else root / plan[name]['output']
        for name, override in (('spatial_pairs', spatial_capture), ('bootstrap_motion', temporal_capture))
    }


def validate_bootstrap_dataset(dataset, config, *, hashes=True):
    manifest = read_json(dataset / 'manifest.json')
    if manifest.get('test_pixel_groups') or manifest['queries'] != config['training_queries']:
        raise ValueError('Bootstrap training population differs from the registered recipe')
    pool = dataset / 'pool.pt'
    if not pool.is_file():
        raise FileNotFoundError(f'Missing bootstrap queries: {pool}')
    if hashes and sha256(pool) != manifest['sha256']:
        raise ValueError('Bootstrap query identity changed')


def read_bootstrap_capture(capture, expected_frames, settings):
    manifest_path = capture / 'manifest.json'
    audit = read_json(capture / 'audit.json')
    if (not audit['passed'] or audit.get('test_pixel_groups') or audit['frames'] != expected_frames
            or audit['manifest_sha256'] != sha256(manifest_path)):
        raise ValueError(f'Bootstrap capture audit does not match: {capture}')
    if sha256(capture / 'capture_render_settings.json') != sha256(settings):
        raise ValueError(f'Bootstrap capture rendering recipe changed: {capture}')
    records = read_capture_records(capture, 'training')
    complete = read_json(capture / 'complete.json')
    cases = [case for case in read_json(manifest_path)['cases'] if case['split'] == 'training']
    expected = {
        (case['id'], frame): (case['width'], case['height'])
        for case in cases
        for frame in (case.get('sample_frames') or range(case['start_frame'], case['start_frame'] + case['frames']))
    }
    actual = {(record['scene']['id'], record['frame']): (record['scene']['width'], record['scene']['height'])
              for record in records}
    if (len(records) != expected_frames or complete['frames'] != expected_frames
            or complete['sequences'] != len(cases) or len(actual) != len(records) or actual != expected):
        raise ValueError(f'Bootstrap capture frames differ from the manifest: {capture}')
    for record in records:
        folder = record['directory']
        for name in RUNTIME_BUFFERS + LABELS:
            if not has_buffer(folder, name):
                raise FileNotFoundError(f'Missing bootstrap buffer: {folder / name}')
    return records


def build_bootstrap_dataset(spatial_root, temporal_root, config, output, *, root=None):
    cfg=read_json(config);output=Path(output)
    root = Path(root) if root is not None else find_project_root()
    settings = root / 'neural_shadow/configs/v14/unity_capture_settings.json'
    spatial_records = read_bootstrap_capture(Path(spatial_root), cfg['spatial_frames'], settings)
    temporal_records = read_bootstrap_capture(Path(temporal_root), cfg['temporal_frames'], settings)
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'registration.json',dict(config_sha256=sha256(config),sources=current_source_hashes(root),
        captures={str(folder):sha256(Path(folder)/'manifest.json') for folder in (spatial_root,temporal_root)},test_pixel_groups=[]))
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    spatial_parts=[];rng=np.random.default_rng(cfg['spatial_seed'])
    with torch.no_grad():
        for sid in sorted({r['scene']['id'] for r in spatial_records}):
            previous=last=None
            for ordinal,(record,frame) in enumerate(iter_capture_frames([r for r in spatial_records if r['scene']['id']==sid])):
                reset=last is None or record['frame']!=last['frame']+1 or record['cut']
                current=prepare_native_inputs(frame)
                packet=build_spatial_anchor_features(current,previous,reset,cfg)
                if ordinal%2==1:
                    query=sample_bootstrap_queries(frame,packet,rng,cfg['spatial_queries_per_pair'])
                    spatial_parts.append({k:v for k,v in query.items() if not k.startswith('previous_')})
                previous,last=current,record
            print(json.dumps(dict(stage='bootstrap_spatial',sequence=sid)),flush=True)
        rng=np.random.default_rng(cfg['seed']);temporal_parts=[]
        previous=oldpacket=oldtarget=last=None;chain=0
        for record,frame in iter_capture_frames(temporal_records):
            reset=last is None or record['scene']['id']!=last['scene']['id'] or record['frame']!=last['frame']+1 or record['cut']
            if reset:previous=oldpacket=oldtarget=None;chain=0
            current=prepare_native_inputs(frame);packet=build_bootstrap_features(current,previous,reset,cfg);chain+=1
            if chain>=3:
                state=rng.bit_generator.state
                query=sample_bootstrap_queries(frame,packet,rng,cfg['temporal_queries_per_pair'],oldpacket,oldtarget)
                for prefix,replay in [('held_',build_bootstrap_features(make_held_inputs(current),current,False,cfg)),
                                      ('reset_',build_bootstrap_features(current,None,True,cfg))]:
                    paired=np.random.default_rng();paired.bit_generator.state=state
                    query.update(sample_held_queries(frame,packet,replay,paired,cfg['temporal_queries_per_pair'],prefix))
                query['has_temporal']=torch.ones(len(query['target']),dtype=torch.bool);temporal_parts.append(query)
            previous,oldpacket,last=current,packet,record
            oldtarget=torch.from_numpy(frame['teacher_check'][:,:,0].copy()).cuda()
    spatial={k:torch.cat([q[k] for q in spatial_parts]) for k in spatial_parts[0]}
    temporal={k:torch.cat([q[k] for q in temporal_parts]) for k in temporal_parts[0]}
    count=len(spatial['target'])
    if not spatial['active'].all():raise ValueError('Spatial curriculum contains global-inactive pairs')
    result={}
    for key,value in temporal.items():
        if key in spatial:prefix=spatial[key]
        elif key=='has_temporal':prefix=torch.zeros(count,dtype=torch.bool)
        elif key.startswith('held_'):prefix=spatial[key[5:]]
        elif key.startswith('reset_'):prefix=spatial[key[6:]]
        elif key=='previous_weights':prefix=torch.full((count,4),.25)
        elif key=='previous_target':prefix=spatial['target'][:,None].expand(-1,4)
        elif key.startswith('previous_'):prefix=spatial[key[9:]][:,None].expand(-1,4,*spatial[key[9:]].shape[1:])
        else:raise KeyError(key)
        result[key]=torch.cat((prefix,value))
    result['valid'][:count]=False
    if len(result['target'])!=cfg['training_queries']:raise ValueError('Bootstrap query population changed')
    torch.save(result,output/'pool.pt')
    manifest=dict(queries=len(result['target']),sha256=sha256(output/'pool.pt'),
        spatial_queries=count,temporal_queries=len(temporal['target']),test_pixel_groups=[])
    write_json(output/'manifest.json',manifest)
    return manifest
