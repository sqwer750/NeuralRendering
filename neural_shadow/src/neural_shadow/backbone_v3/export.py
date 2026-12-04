"""将冻结的 V3 检查点导出到一个独立的目录，而无需编辑 Unity。"""
from pathlib import Path
import numpy as np
import torch
from .model import V3SpatialBackbone
from .compute_template import generate_backbone_compute
from neural_shadow.common.io import sha256,write_json


def export_v3_backbone(checkpoint,output):
    import onnx
    import onnxruntime as ort
    checkpoint=Path(checkpoint);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    saved=torch.load(checkpoint,weights_only=True,map_location='cpu');config=saved['config']
    if config['width']!=4 or config['dilation']!=2 or config['cosine'] or config.get('blocker',False):
        raise ValueError('V14 requires the frozen width4/dilation2 V3 feature contract')
    model=V3SpatialBackbone(config).eval();model.load_state_dict(saved['state'])
    generator=torch.Generator().manual_seed(183)
    inputs=(torch.rand(1,4,48,64,generator=generator),torch.rand(1,4,48,64,generator=generator),torch.rand(1,4,generator=generator))
    path=output/'sparse_shadow_v3.onnx'
    torch.onnx.export(model,inputs,str(path),opset_version=18,dynamo=False,
        input_names=['spatial_input','aux_input','light_condition'],output_names=['filtered_shadow'],
        dynamic_axes={'spatial_input':{2:'H',3:'W'},'aux_input':{2:'H',3:'W'},'filtered_shadow':{2:'H',3:'W'}},external_data=False)
    onnx.checker.check_model(onnx.load(path),full_check=True)
    actual=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']).run(None,
        dict(zip(['spatial_input','aux_input','light_condition'],[v.numpy() for v in inputs])))[0]
    with torch.no_grad():expected=model(*inputs).numpy()
    if not np.allclose(actual,expected,atol=1e-4,rtol=1e-3):raise ValueError('Backbone ONNX parity failed')
    state=model.state_dict();w0,w1,w2=[state[f'body.{i}.weight'] for i in (0,2,4)]
    number=lambda value:format(float(value),'.9g')
    vector=lambda values:'float4('+','.join(number(v) for v in values)+')'
    array=lambda name,values:f'static const float4 {name}[{len(values)}]={{\n'+',\n'.join(vector(v) for v in values)+'\n};\n'
    text='// Generated V3 backbone; checkpoint SHA256 '+sha256(checkpoint)+'\n'
    for name,first in [('W0Spatial',0),('W0Aux',4)]:text+=array(name,[w0[o,first:first+4,y,x] for y in range(3) for x in range(3) for o in range(4)])
    text+=array('W0Light',[w0[o,8:12].sum(dim=(1,2)) for o in range(4)])
    text+=array('W1',[w1[o,:,y,x] for y in range(3) for x in range(3) for o in range(4)])
    text+=array('W2',[w2[0,:,y,x] for y in range(3) for x in range(3)])
    text+='static const float4 B0='+vector(state['body.0.bias'])+';\nstatic const float4 B1='+vector(state['body.2.bias'])+';\nstatic const float B2='+number(state['body.4.bias'][0])+';\n'
    (output/'SparseV3Weights.hlsl').write_text(text,encoding='utf8')
    (output/'SparseV3Network.compute').write_text(generate_backbone_compute(config),encoding='utf8')
    write_json(output/'sparse_shadow_v3.contract.json',dict(schema_version=3,model_sha256=sha256(path),
        checkpoint_sha256=sha256(checkpoint),width=4,dilation=2,parameters=sum(p.numel() for p in model.parameters()),
        inputs=['spatial_input','aux_input','light_condition'],precision='FP32 arithmetic; hidden storage explicitly selected by the caller'))
    write_json(output/'receipt.json',dict(checkpoint_sha256=sha256(checkpoint),onnx_sha256=sha256(path),
        maximum_onnx_delta=float(np.max(np.abs(actual-expected))),test_pixel_groups=[],
        scope='Independent V3 export only; the accepted V14 package was not changed'))
