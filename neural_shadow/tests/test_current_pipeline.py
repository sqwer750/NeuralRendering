"""关于已接受的操作员和独立训练生命周期的回归证据。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from neural_shadow.common.project import find_project_root
from neural_shadow.common.io import read_json, sha256, write_json
from neural_shadow.v14.independent_evaluation import ASSET_BUFFERS, evaluate_independent_assets
from neural_shadow.v14 import pipeline
from neural_shadow.v14.inference import load_selected_model
from neural_shadow.v14.feature_pipeline import prepare_native_inputs,build_fusion_features,predict_shadow_frame
from neural_shadow.v14.export import export_fusion_weights
from neural_shadow.v14.validation import validate_input_manifest, validate_model_identity,validate_source_boundary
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

    def test_export_carries_custom_residual_limit(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            directory = Path(folder)
            checkpoint = directory / 'candidate.pt'
            state = torch.load(ROOT / 'neural_shadow/models/v14_small/selected.pt', weights_only=True)
            state['maximum_residual'] = 0.2
            torch.save(state, checkpoint)
            output = directory / 'V14RuntimeWeights.hlsl'
            export_fusion_weights(output, checkpoint=checkpoint, root=ROOT)
            self.assertIn('static const float FusionMaximumResidual = 0.2f;', output.read_text())

    def test_independent_evaluation_rejects_a_missing_frame_directory(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            directory = Path(folder)
            capture = directory / 'capture'
            write_json(capture / 'protocol.json', dict(cases=[dict(id=0)], dynamic_frames=2))
            write_json(capture / 'complete.json', dict(complete=True, frames=3, cases=1, unconverged=0))
            for path in ('dynamic/c0/f000', 'static/c0/f001'):
                frame = capture / path
                write_json(frame / 'frame.json', {})
                for name in ASSET_BUFFERS:
                    (frame / f'{name}.f32.gz').touch()

            result = evaluate_independent_assets(capture, directory / 'quality')

            self.assertFalse(result['passed'])
            self.assertEqual(result['missing_frames'], 1)
            self.assertEqual(result['missing_buffers'], 0)

    def test_independent_evaluation_rejects_mismatched_frame_metadata(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            directory = Path(folder)
            capture = directory / 'capture'
            write_json(capture / 'protocol.json', dict(cases=[dict(id=0)], dynamic_frames=1,
                dynamic_width=2, dynamic_height=2, static_width=2, static_height=2))
            write_json(capture / 'complete.json', dict(complete=True, frames=2, cases=1, unconverged=0))
            for kind in ('dynamic', 'static'):
                frame = capture / kind / 'c0/f000'
                write_json(frame / 'frame.json', dict(case_id=0, frame=1 if kind == 'static' else 0,
                    stationary=kind == 'static', width=2, height=2, reference_converged=True))
                for name in ASSET_BUFFERS:
                    (frame / f'{name}.f32.gz').touch()

            with self.assertRaisesRegex(ValueError, 'metadata differs'):
                evaluate_independent_assets(capture, directory / 'quality')

    def test_reproduction_uses_explicit_captures_despite_default_cache(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            root = Path(folder)
            configs = root / 'neural_shadow/configs/v14'
            cached_dataset = root / 'neural_shadow/datasets/v14/bootstrap'
            write_json(cached_dataset / 'manifest.json', {})
            query_manifest = root / 'queries.json'
            write_json(query_manifest, {})
            write_json(configs / 'capture_plan.json', dict(captures={}))
            spatial_capture = root / 'custom_spatial'
            temporal_capture = root / 'custom_temporal'
            output = root / 'repro'
            dataset = output / 'bootstrap_dataset'

            def build_dataset(spatial, temporal, config, result, *, root):
                self.assertEqual((spatial, temporal, result), (spatial_capture, temporal_capture, dataset))
                write_json(result / 'manifest.json', {})
                write_json(result / 'registration.json', dict(captures={str(spatial): 'spatial_hash'}))

            with patch.object(pipeline, 'build_bootstrap_dataset', side_effect=build_dataset) as build:
                with patch.object(pipeline, 'train_temporal_bootstrap', side_effect=RuntimeError('stop after input selection')) as train:
                    with self.assertRaisesRegex(RuntimeError, 'stop after input selection'):
                        pipeline.reproduce_from_v3(output, query_manifest=query_manifest,
                            spatial_capture=spatial_capture, temporal_capture=temporal_capture, root=root)
            build.assert_called_once()
            self.assertEqual(train.call_args.args[1], dataset)
            inputs = read_json(output / 'inputs.json')
            self.assertEqual(inputs['bootstrap']['path'], str(dataset))
            self.assertEqual(inputs['bootstrap']['capture_manifests'], {str(spatial_capture): 'spatial_hash'})

    def test_preflight_checks_required_domains_and_selected_bootstrap_input(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            root = Path(folder)
            configs = root / 'neural_shadow/configs/v14'
            manifest_path = root / 'queries.json'
            dataset = root / 'neural_shadow/datasets/v14/bootstrap'
            profiles = {name: dict(output=f'captures/{name}') for name in ('spatial_pairs', 'bootstrap_motion')}
            write_json(configs / 'training.json', dict(query_manifest='queries.json', base_counts={'spatial_anchor': 1}))
            write_json(configs / 'bootstrap_training.json', dict(spatial_frames=1, temporal_frames=1, training_queries=1))
            write_json(configs / 'capture_plan.json', dict(captures=profiles))
            for profile in profiles.values():
                write_json(root / profile['output'] / 'audit.json', dict(passed=True, frames=1, manifest_sha256='stale'))
            write_json(manifest_path, dict(domains={}))
            result = validate_input_manifest(root, full_reproduction=True)
            self.assertFalse(result['passed'])
            self.assertEqual(set(result['domain_errors']), {'spatial_anchor', 'composite_motion'})
            self.assertFalse(result['bootstrap_capture_ready'])

            shard = root / 'query.pt'
            shard.touch()
            entry = dict(queries=1, shards=[dict(path=shard.name, queries=1, sha256=sha256(shard))])
            write_json(manifest_path, dict(domains=dict(spatial_anchor=entry, composite_motion=entry)))
            self.assertFalse(validate_input_manifest(root, full_reproduction=True)['passed'])

            dataset.mkdir(parents=True)
            pool = dataset / 'pool.pt'
            pool.touch()
            write_json(dataset / 'manifest.json', dict(queries=1, sha256=sha256(pool)))
            self.assertTrue(validate_input_manifest(root, full_reproduction=True)['passed'])
            self.assertFalse(validate_input_manifest(root, full_reproduction=True, spatial_capture=root / 'missing')['passed'])
            pool.write_bytes(b'changed')
            self.assertFalse(validate_input_manifest(root, full_reproduction=True)['passed'])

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
