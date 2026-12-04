"""Native sequence evaluation with fixed spatial, temporal, stop and shadow-change definitions."""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from neural_shadow.common.io import read_json,write_json,sha256
from neural_shadow.common.project import resolve_project_path
from neural_shadow.common.provenance import current_source_hashes
from .capture_data import read_capture_records,iter_capture_frames,array_to_tensor,iter_static_frames,make_identity_frame
from .feature_pipeline import prepare_native_inputs,build_fusion_features,predict_shadow_frame,make_held_inputs
from .inference import load_selected_model
from .metrics import (GATED,build_evaluation_masks,measure_region_errors,summarize_sequence_quality,
    summarize_values,build_shadow_change_masks,summarize_shadow_change)


def calibrate_reference_noise(rows,sid):
    regions={}
    for name in GATED:
        means={m:summarize_values([r['regions'][name]['motion'][m] for r in rows])['mean']
               for m in ('reference_delta','v3','pcss32')}
        if any(v is None for v in means.values()):
            raise ValueError('Insufficient valid temporal support for calibration')
        floor=max(1e-8,3*means['reference_delta'])
        regions[name]=dict(reference_delta_mse=means['reference_delta'],absolute_floor=floor,
                           near_zero=means['v3']<=floor and means['pcss32']<=floor)
    return dict(id=sid,regions=regions)


def evaluate_quality_sequences(config,output,*,domain='composite_motion',checkpoint=None,root=None):
    cfg=read_json(config);spec=cfg['domains'][domain];output=Path(output)
    capture=resolve_project_path(spec['capture'],root)
    records=read_capture_records(capture,'validation')
    if len(records)!=spec['frames']:raise ValueError('Incomplete evaluation population')
    output.mkdir(parents=True,exist_ok=True)
    models={'accepted_v14':load_selected_model(device='cuda',root=root)}
    if checkpoint is not None:models['candidate']=load_selected_model(checkpoint,device='cuda',root=root)
    methods=tuple(models)+('v3','pcss32','reference_delta')
    registration=dict(config_sha256=sha256(config),manifest_sha256=sha256(capture/'manifest.json'),
        checkpoint_sha256=sha256(resolve_project_path(checkpoint or 'neural_shadow/models/v14_small/selected.pt',root)),
        sources=current_source_hashes(root),domain=domain,test_pixel_groups=[])
    regpath=output/'registration.json'
    if regpath.exists() and read_json(regpath)!=registration:raise ValueError('Evaluation lineage changed')
    write_json(regpath,registration)
    frozen={}
    if spec.get('calibration'):
        frozen={r['id']:r for r in read_json(resolve_project_path(spec['calibration'],root))['sequences']}
    previous=old_errors=old_outputs=old_target=last=None;rows=[];summaries=[]
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with torch.no_grad():
        for record,frame in iter_capture_frames(records):
            sid,idx=record['scene']['id'],record['frame']
            reset=last is None or sid!=last['scene']['id'] or idx!=last['frame']+1 or record['cut']
            if reset:previous=old_errors=old_outputs=old_target=None
            current=prepare_native_inputs(frame);packet=build_fusion_features(current,previous,reset,cfg)
            predictions=[predict_shadow_frame(m,packet) for m in models.values()]
            outputs=torch.stack(predictions+[current['spatial'][0],current['classic'],array_to_tensor(frame['teacher'],'cuda')[0]])
            target=array_to_tensor(frame['teacher_check'],'cuda')[0];errors=outputs-target
            temporal=errors-F.grid_sample(old_errors[:,None],packet['grid'].expand(len(methods),-1,-1,-1),align_corners=False)[:,0] if old_errors is not None and packet['grid'] is not None else None
            valid=packet['valid'].cpu().numpy();warp=None
            if previous is not None and packet['grid'] is not None:
                def warp(array):
                    return F.grid_sample(array_to_tensor(array,'cuda')[None],packet['grid'],align_corners=False)[0].permute(1,2,0).cpu().numpy()
            regions=build_evaluation_masks(frame,valid,previous['fallback'].cpu().numpy() if warp else None,warp)
            stop={}
            if old_outputs is not None and any(a<=idx<=b for a,b in spec.get('holds',[])):
                delta=(outputs-old_outputs).square()
                for name in ('receiver','edge','moving_edge'):
                    mask=torch.from_numpy(regions[name].copy()).cuda()
                    stop[name]=dict(zip(methods,(delta[:,mask].sum(1,dtype=torch.float64)/mask.sum().clamp(min=1)).cpu().tolist()))
            shadow=build_shadow_change_masks(target,old_target,packet['grid'],current['mask'],packet['valid'],
                array_to_tensor(frame['motion'],'cuda')[3],temporal[-1] if temporal is not None else None,cfg['additional_quality'])
            rows.append(dict(frame=idx,cut=bool(record['cut']),
                regions=measure_region_errors(errors,temporal,regions,valid,methods),
                shadow_regions=measure_region_errors(errors,temporal,{k:v.cpu().numpy() for k,v in shadow.items()},valid,methods),
                stationary_output_delta=stop))
            previous,old_errors,old_outputs,old_target,last=current,errors,outputs,target,record
            if len(rows)==record['scene']['frames']:
                calibration=frozen.get(sid) or calibrate_reference_noise(rows,sid)
                summary=summarize_sequence_quality(rows,record['scene'],methods,calibration)
                summary['calibration']=calibration
                summary['shadow_change']=summarize_shadow_change(rows,methods,cfg['additional_quality'])
                summary['actual_stops']={str(stopframe):{region:{m:summarize_values([
                    r['stationary_output_delta'][region][m] for r in rows
                    if stopframe<=r['frame']<=stopframe+3 and region in r['stationary_output_delta']]) for m in methods}
                    for region in ('receiver','edge','moving_edge')} for stopframe in spec.get('stops',[])}
                write_json(output/f'g{sid}.json',dict(summary=summary,rows=rows));summaries.append(summary);rows=[]
                print(json.dumps(dict(domain=domain,sequence=sid,sequences=len(summaries))),flush=True)
    if rows or len(summaries)!=spec['sequences']:raise ValueError('Incomplete sequence evaluation')
    receipt=dict(completed=True,frames=len(records),sequences=summaries,test_pixel_groups=[],model_promoted=False,
        scope='Native offline quality evaluation. Original diagnostic gates retained; not Unity performance acceptance.')
    write_json(output/'receipt.json',receipt)
    return receipt


def evaluate_static_regression(capture,output,config,*,checkpoint=None,root=None):
    cfg=read_json(config);model=load_selected_model(checkpoint,device='cuda',root=root);rows=[]
    with torch.no_grad():
        for frame in iter_static_frames(Path(capture)):
            current=prepare_native_inputs(make_identity_frame(frame))
            target=array_to_tensor(frame['teacher_check'],'cuda')[0];baseline=current['spatial'][0]
            predictions={
                'reset':predict_shadow_frame(model,build_fusion_features(current,None,True,cfg)),
                'steady':predict_shadow_frame(model,build_fusion_features(make_held_inputs(current),current,False,cfg))}
            regions={'receiver':current['mask'],'edge':current['mask']&(target>.005)&(target<.995)}
            rows.append(dict(sequence=frame['meta']['scene']['id'],regions={name:{
                mode:float((value[mask]-target[mask]).double().square().mean()) for mode,value in
                dict(v3=baseline,**predictions).items()} for name,mask in regions.items()}))
    if len(rows)!=12:raise ValueError('Static regression requires the complete twelve captures')
    result=dict(completed=True,rows=rows,test_pixel_groups=[],model_promoted=False)
    write_json(Path(output)/'receipt.json',result);return result
