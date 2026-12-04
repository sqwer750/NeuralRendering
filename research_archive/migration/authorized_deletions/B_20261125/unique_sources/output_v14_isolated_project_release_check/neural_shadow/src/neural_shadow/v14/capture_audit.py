"""Reject incomplete, nonconverged or physically invalid numerical captures."""
from pathlib import Path
import json
import numpy as np
from neural_shadow.common.io import read_json,write_json,sha256
from neural_shadow.common.float_buffers import read_array
from .capture_data import read_capture_records


def receiver_interior(mask,radius=3):
    """Use the original capture geometry check's receiver-interior support."""
    vertical=mask.copy()
    for offset in range(1,radius+1):
        vertical[offset:]&=mask[:-offset];vertical[:-offset]&=mask[offset:]
    result=vertical.copy()
    for offset in range(1,radius+1):
        result[:,offset:]&=vertical[:,:-offset];result[:,:-offset]&=vertical[:,offset:]
    return result


def audit_capture(capture,split):
    capture=Path(capture);records=read_capture_records(capture,split);complete=read_json(capture/'complete.json')
    failures=[];maximum_teacher=maximum_normal_error=0.;receivers=0;boundary_observations=0
    for index,record in enumerate(records):
        folder=record['directory'];case=record['scene'];h,w=case['height'],case['width']
        label=f"{case['id']}/{record['frame']}"
        if not record.get('controls_skipped') or not record.get('neural_scheduled'):failures.append(label+': invalid method scheduling')
        if record['convergence_mse']>5e-6 or record['repeat_v3_max_abs']>1e-5:failures.append(label+': reference or repeat gate failed')
        maximum_teacher=max(maximum_teacher,record['convergence_mse'])
        mask_values=read_array(folder,'mask').reshape(h,w)
        if not ((mask_values==0)|(mask_values==1)).all():failures.append(label+': receiver mask is not binary; check camera clear flags')
        mask=mask_values>.5
        geometry=read_array(folder,'geometry').reshape(h,w,4)
        target=read_array(folder,'teacher_check').reshape(h,w)
        if not np.isfinite(geometry).all() or not np.isfinite(target).all():failures.append(label+': nonfinite buffers')
        if not mask.any():failures.append(label+': empty receivers')
        else:
            interior=receiver_interior(mask)
            boundary_observations+=int((mask&~interior).sum())
            if not interior.any():failures.append(label+': empty geometry-check interior');continue
            error=float(np.max(np.abs(np.linalg.norm(geometry[interior,:3],axis=-1)-1)))
            maximum_normal_error=max(maximum_normal_error,error)
            if error>.005 or (geometry[interior,3]<=0).any():failures.append(label+': invalid surface geometry')
            if target[mask].min()<-1e-5 or target[mask].max()>1.00001:failures.append(label+': invalid reference visibility')
        receivers+=int(mask.sum())
        if (index+1)%64==0:print(json.dumps(dict(audit_frames=index+1,total=len(records))),flush=True)
    if complete['frames']!=len(records):failures.append('Capture completion population differs')
    result=dict(passed=not failures,frames=len(records),receiver_pixels=receivers,failures=failures,
        maximum_teacher_mse=maximum_teacher,maximum_normal_length_error=maximum_normal_error,
        geometry_support='receiver interior, radius 3; receiver edges retained in input data',boundary_observations=boundary_observations,
        manifest_sha256=sha256(capture/'manifest.json'),
        scope='Numerical scheduling/reference/geometry sanity; CPU projection source evidence retained separately',test_pixel_groups=[])
    write_json(capture/'audit.json',result)
    if failures:raise ValueError('Capture audit failed: '+str(failures[:5]))
    return result
