"""Build the original initialization curriculum using current owned capture code."""
from pathlib import Path
import json
import numpy as np
import torch
from neural_shadow.common.io import read_json,write_json,sha256
from neural_shadow.common.provenance import current_source_hashes
from .capture_data import read_capture_records,iter_capture_frames
from .feature_pipeline import prepare_native_inputs,build_spatial_anchor_features,build_bootstrap_features,make_held_inputs
from .query_sampling import sample_bootstrap_queries,sample_held_queries


def build_bootstrap_dataset(spatial_root, temporal_root, config, output, *, root=None):
    cfg=read_json(config);output=Path(output)
    for folder in (Path(spatial_root),Path(temporal_root)):
        if not read_json(folder/'audit.json')['passed']:raise ValueError('Bootstrap capture audit failed')
        expected=Path(root)/'neural_shadow/configs/v14/unity_capture_settings.json'
        if sha256(folder/'capture_render_settings.json')!=sha256(expected):raise ValueError('Bootstrap capture rendering recipe changed')
    spatial_records=read_capture_records(Path(spatial_root),'training')
    temporal_records=read_capture_records(Path(temporal_root),'training')
    if len(spatial_records)!=cfg['spatial_frames'] or len(temporal_records)!=cfg['temporal_frames']:
        raise ValueError('Incomplete bootstrap captures')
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
