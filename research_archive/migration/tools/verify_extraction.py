"""Compare old and new mathematical paths before archiving old imports."""
import importlib.util
import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'neural_shadow/src'))
from neural_shadow.optimization.v14 import Fusion, objective
from neural_shadow.optimization.v10 import prepare,features,predict_image
from neural_shadow.optimization.v9 import Fusion as Bootstrap
from neural_shadow.optimization.v3 import Model
from neural_shadow.optimization.v10_learning import normalizers
from neural_shadow.optimization.v12_train import domain_weights
from neural_shadow.optimization.v14 import extra_weights

spec=importlib.util.spec_from_file_location('old_export',ROOT/'neural_shadow/scripts/export_v14_runtime.py')
old_export=importlib.util.module_from_spec(spec);spec.loader.exec_module(old_export)
old_functions=(Fusion,objective,prepare,features,predict_image,Bootstrap,Model,normalizers,domain_weights,extra_weights)
for key in list(sys.modules):
    if key=='neural_shadow' or key.startswith('neural_shadow.'):
        del sys.modules[key]
sys.path.insert(0,str(ROOT/'tools/restructure_v14/staging'))
from neural_shadow.v14.fusion_model import V14FusionHead
from neural_shadow.v14.bootstrap_model import TemporalBootstrapHead
from neural_shadow.backbone_v3.model import V3SpatialBackbone
from neural_shadow.v14.feature_pipeline import prepare_native_inputs,build_fusion_features,predict_shadow_frame
from neural_shadow.v14.losses import compute_fusion_loss,compute_query_normalizers,compute_domain_weights,compute_extra_weights


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    state=torch.load(ROOT/'neural_shadow/research_baselines/v14_small_s934702/selected.pt',weights_only=True,map_location='cpu')['state']
    old=Fusion('small').cuda();new=V14FusionHead().cuda()
    old.load_state_dict(state);new.load_state_dict(state)
    checks=[];golden=[]
    previous_old=previous_new=None
    for i,frame in enumerate(old_export.synthetic(48,32)):
        a=prepare(frame);b=prepare_native_inputs(frame)
        for key in a:
            if isinstance(a[key],torch.Tensor):
                assert torch.equal(a[key],b[key]),('prepare',i,key)
        pa=features(a,previous_old,i==0);pb=build_fusion_features(b,previous_new,i==0)
        for key in pa:
            if isinstance(pa[key],torch.Tensor):
                assert torch.equal(pa[key],pb[key]),('features',i,key)
        expected=predict_image(old,pa);actual=predict_shadow_frame(new,pb)
        assert torch.equal(expected,actual),('prediction',i,float((expected-actual).abs().max()))
        checks.append(dict(case='synthetic',frame=i,bitwise_equal=True))
        golden.append(dict(frame=frame,expected=expected.detach().cpu()))
        previous_old=a;previous_new=b
    shard=next((ROOT/'neural_shadow/artifacts/optimization/v12_cache001/hard').glob('*.pt'))
    pool={k:v[:512].cuda() for k,v in torch.load(shard,weights_only=True,map_location='cpu').items()}
    weights={k:torch.ones(len(pool['target']),device='cuda') for k in ('spatial','temporal','hold')}
    la,parts_a=objective(old,pool,weights,'quality',dict(temporal=1,stop=1,static=1))
    lb,parts_b=compute_fusion_loss(new,pool,weights,'quality',dict(temporal=1,stop=1,static=1))
    assert torch.equal(la,lb)
    la.backward();lb.backward()
    for (ka,va),(kb,vb) in zip(old.named_parameters(),new.named_parameters()):
        assert ka==kb and torch.equal(va.grad,vb.grad),('gradient',ka)
    checks.append(dict(case='real_query_loss_and_all_gradients',queries=512,bitwise_equal=True))
    wa,ra=normalizers(pool);wb,rb=compute_query_normalizers(pool)
    assert torch.equal(wa,wb) and ra==rb
    checks.append(dict(case='training_normalization',bitwise_equal=True))
    backbone=torch.load(ROOT/'neural_shadow/releases/neural_shadow_sparse_v003/selected.pt',weights_only=True,map_location='cpu')
    v3_old=Model(backbone['config']);v3_new=V3SpatialBackbone(backbone['config'])
    v3_old.load_state_dict(backbone['state']);v3_new.load_state_dict(backbone['state'])
    torch.manual_seed(42)
    spatial=torch.rand(2,4,16,24);aux=torch.rand(2,4,16,24);light=torch.rand(2,4)
    assert torch.equal(v3_old(spatial,aux,light),v3_new(spatial,aux,light))
    checks.append(dict(case='v3_backbone',bitwise_equal=True))
    out=ROOT/'research_archive/migration'
    torch.save(golden,out/'synthetic_reference.pt')
    report=dict(passed=True,checks=checks,scope='Mathematical extraction before archive; not full training or Unity acceptance')
    (out/'extraction_parity.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report))


if __name__=='__main__':main()
