"""导出融合头和全操作员 Python/GPU 对应的输入。"""
import math
from pathlib import Path
import numpy as np
import torch
from neural_shadow.common.io import sha256,write_json,read_json
from .inference import load_selected_model
from .feature_pipeline import prepare_native_inputs,build_fusion_features,predict_shadow_frame
from .capture_data import read_capture_records,load_capture_frame,RUNTIME_BUFFERS


def export_fusion_weights(output,*,checkpoint=None,root=None):
    from neural_shadow.common.project import resolve_project_path
    path=resolve_project_path(checkpoint or 'neural_shadow/models/v14_small/selected.pt',root)
    model=load_selected_model(checkpoint,root=root);state=model.state_dict()
    names=[('FusionW0','layers.0.weight'),('FusionB0','layers.0.bias'),('FusionW1','layers.2.weight'),('FusionB1','layers.2.bias'),
           ('SpatialW0','spatial_head.0.weight'),('SpatialB0','spatial_head.0.bias'),('SpatialW1','spatial_head.2.weight'),('SpatialB1','spatial_head.2.bias')]
    lines=['// Accepted V14 checkpoint SHA256: '+sha256(path)]
    def literal(value):
        text=format(value,'.9g')
        if '.' not in text and 'e' not in text:text+='.0'
        return text+'f'
    maximum_residual = float(model.maximum_residual)
    if not math.isfinite(maximum_residual) or not 0 <= maximum_residual <= torch.finfo(torch.float32).max:
        raise ValueError('maximum_residual must be a finite, nonnegative FP32 value')
    lines.append(f'static const float FusionMaximumResidual = {literal(maximum_residual)};')
    for name,key in names:
        values=state[key].flatten().tolist()
        lines.append(f'static const float {name}[{len(values)}] = {{'+','.join(map(literal,values))+'};')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    content='\n'.join(lines)+'\n'
    if output.exists() and output.read_text()!=content:raise FileExistsError('Keep the previous exported weights')
    output.write_text(content,encoding='utf8')
    return dict(path=str(output),sha256=sha256(output),checkpoint_sha256=sha256(path),
                maximum_residual=maximum_residual)


def build_gpu_parity_cases(output,config,*,checkpoint=None,capture=None,root=None):
    from .synthetic_inputs import make_synthetic_sequence
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    cfg=read_json(config);model=load_selected_model(checkpoint,device='cuda',root=root)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cases=[('synthetic_64x48',make_synthetic_sequence(64,48),{0,4}),('odd_83x45',make_synthetic_sequence(83,45),{0})]
    if capture is not None:
        records=read_capture_records(Path(capture),'validation')
        for sid in (634012,634052):
            rows=[r for r in records if r['scene']['id']==sid and 10<=r['frame']<=13]
            if len(rows)!=4:raise ValueError('Native parity sequence is missing')
            cases.append((f'native_{sid}',[load_capture_frame(r,RUNTIME_BUFFERS) for r in rows],{0}))
    manifest=[];files={}
    with torch.no_grad():
        for name,frames,resets in cases:
            previous=None;entries=[]
            for index,frame in enumerate(frames):
                folder=output/name/f'f{index:03d}';folder.mkdir(parents=True)
                current=prepare_native_inputs(frame);packet=build_fusion_features(current,previous,index in resets,cfg)
                arrays={k:frame[k] for k in RUNTIME_BUFFERS}
                arrays['expected']=predict_shadow_frame(model,packet).cpu().numpy()
                arrays['flags']=np.stack((packet['valid'].cpu().numpy(),packet['reactive'].cpu().numpy()),-1).astype('float32')
                for key,value in arrays.items():
                    path=folder/(key+'.bytes');np.asarray(value,dtype='<f4').tofile(path)
                    files[path.relative_to(output).as_posix()]=sha256(path)
                entries.append(dict(path=folder.relative_to(output).as_posix(),reset=index in resets));previous=current
            h,w=frames[0]['mask'].shape[:2]
            manifest.append(dict(name=name,width=w,height=h,frames=entries,atol=2e-5,rtol=2e-5))
    value=dict(cases=manifest,files=files,test_pixel_groups=[],scope='Synthetic and native development operator parity')
    write_json(output/'fixtures.json',value);return value
