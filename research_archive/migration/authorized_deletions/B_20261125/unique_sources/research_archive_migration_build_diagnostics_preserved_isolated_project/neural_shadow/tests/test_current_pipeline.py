"""Regression evidence for the accepted operator and the independent training lifecycle."""
from pathlib import Path
import tempfile
import unittest
import torch
from neural_shadow.common.project import find_project_root
from neural_shadow.common.io import read_json
from neural_shadow.v14.inference import load_selected_model
from neural_shadow.v14.feature_pipeline import prepare_native_inputs,build_fusion_features,predict_shadow_frame
from neural_shadow.v14.export import export_fusion_weights
from neural_shadow.v14.validation import validate_model_identity,validate_source_boundary
from neural_shadow.v14.checkpoints import save_training_state,restore_training_state
from neural_shadow.common.randomness import seed_everything

ROOT=find_project_root()


class CurrentPipelineTests(unittest.TestCase):
    def test_frozen_model_and_import_boundary(self):
        self.assertTrue(validate_model_identity(ROOT)['passed'])
        self.assertTrue(validate_source_boundary(ROOT)['passed'])

    @unittest.skipUnless(torch.cuda.is_available(),'GPU parity requires CUDA')
    def test_five_frozen_sequence_frames_are_bitwise_equal(self):
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
        golden=torch.load(ROOT/'neural_shadow/datasets/v14/validation/synthetic_reference.pt',weights_only=True)
        config=read_json(ROOT/'neural_shadow/configs/v14/features.json')
        model=load_selected_model(device='cuda',root=ROOT);previous=None
        with torch.no_grad():
            for index,row in enumerate(golden):
                frame={k:v.numpy() for k,v in row['frame'].items()}
                current=prepare_native_inputs(frame);packet=build_fusion_features(current,previous,index==0,config)
                self.assertTrue(torch.equal(predict_shadow_frame(model,packet).cpu(),row['expected']),str(index))
                previous=current

    def test_export_preserves_the_canonical_weight_declarations(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
            path=Path(folder)/'weights.hlsl';export_fusion_weights(path,root=ROOT)
            expected=ROOT/'Packages/com.portfolio.neural-shadow/Runtime/Shaders/V14RuntimeWeights.hlsl'
            declarations=lambda p:b'\n'.join(line for line in p.read_bytes().splitlines() if not line.lstrip().startswith(b'//'))
            self.assertEqual(declarations(path),declarations(expected))

    @unittest.skipUnless(torch.cuda.is_available(),'Training restart requires CUDA')
    def test_restart_preserves_optimizer_schedule_and_three_random_streams(self):
        from neural_shadow.v14.fusion_model import V14FusionHead
        def setup():
            seed_everything(37,deterministic=True)
            model=V14FusionHead().cuda();opt=torch.optim.Adam(model.parameters(),lr=.0005)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8)
            gens=[torch.Generator().manual_seed(37+n) for n in (0,130000,140000)]
            return model,opt,sched,gens
        def advance(state,start,stop):
            model,opt,sched,gens=state
            for _ in range(start,stop):
                x=torch.stack([torch.rand(17,generator=g) for g in gens]).cuda()
                bases=torch.rand(3,8,generator=gens[0]).cuda();active=torch.ones(3,dtype=torch.bool,device='cuda')
                reactive=torch.tensor([False,True,False],device='cuda');classic=bases[:,0]
                loss=(model(x,bases,active,reactive,classic)-.3).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        full=setup();advance(full,0,8)
        split=setup();advance(split,0,4)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
            path=Path(folder)/'resume.pt'
            save_training_state(path,model=split[0],optimizer=split[1],scheduler=split[2],generators=split[3],
                                step=4,registration_sha256='fixed-registration',history=[],stage='final_fusion')
            resumed=setup()
            restore_training_state(path,model=resumed[0],optimizer=resumed[1],scheduler=resumed[2],generators=resumed[3],
                                   registration_sha256='fixed-registration',stage='final_fusion')
            advance(resumed,4,8)
            for key,value in full[0].state_dict().items():self.assertTrue(torch.equal(value,resumed[0].state_dict()[key]),key)
            for a,b in zip(full[3],resumed[3]):self.assertTrue(torch.equal(a.get_state(),b.get_state()))
            self.assertEqual(full[2].state_dict(),resumed[2].state_dict())


if __name__=='__main__':unittest.main()
