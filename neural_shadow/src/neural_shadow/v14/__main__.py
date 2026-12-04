"""最终模型生命周期的一个明确命令界面。"""
import argparse
import json
from pathlib import Path
from neural_shadow.common.project import find_project_root


def main():
    parser=argparse.ArgumentParser(description='Frozen V3 backbone and final V14 small reproduction')
    parser.add_argument('--root',type=Path)
    commands=parser.add_subparsers(dest='command',required=True)
    check=commands.add_parser('check-inputs');check.add_argument('--full-reproduction',action='store_true');check.add_argument('--skip-hashes',action='store_true')
    commands.add_parser('validate')
    reproduce=commands.add_parser('reproduce');reproduce.add_argument('--output',type=Path,required=True);reproduce.add_argument('--bootstrap-dataset',type=Path);reproduce.add_argument('--query-manifest',type=Path)
    check.add_argument('--bootstrap-dataset',type=Path);check.add_argument('--query-manifest',type=Path)
    prepare=commands.add_parser('prepare-data');prepare.add_argument('--kind',choices=['bootstrap','final'],required=True);prepare.add_argument('--output',type=Path,required=True)
    for command in (prepare,reproduce,check):
        command.add_argument('--spatial-capture',type=Path);command.add_argument('--temporal-capture',type=Path)
    prepare.add_argument('--capture-root',type=Path)
    audit=commands.add_parser('audit-capture');audit.add_argument('--capture',type=Path,required=True);audit.add_argument('--split',choices=['training','validation'],required=True)
    bootstrap=commands.add_parser('train-bootstrap');bootstrap.add_argument('--dataset',type=Path);bootstrap.add_argument('--output',type=Path,required=True)
    train=commands.add_parser('train');train.add_argument('--initial-checkpoint',type=Path);train.add_argument('--query-manifest',type=Path);train.add_argument('--output',type=Path,required=True)
    evaluate=commands.add_parser('evaluate');evaluate.add_argument('--domain',default='composite_motion');evaluate.add_argument('--checkpoint',type=Path);evaluate.add_argument('--output',type=Path,required=True)
    evaluate.add_argument('--capture',type=Path,help='Explicit independent-assets or static capture directory')
    export=commands.add_parser('export');export.add_argument('--checkpoint',type=Path);export.add_argument('--output',type=Path,required=True);export.add_argument('--fixtures',action='store_true')
    package=commands.add_parser('package-unity');package.add_argument('--output',type=Path,required=True)
    capture=commands.add_parser('capture');capture.add_argument('--profile',required=True);capture.add_argument('--output',type=Path,required=True);capture.add_argument('--player',type=Path);capture.add_argument('--limit-cases',type=int)
    args=parser.parse_args();root=find_project_root(args.root);config=root/'neural_shadow/configs/v14'
    if args.command=='check-inputs':
        from .validation import validate_input_manifest
        result=validate_input_manifest(root,hashes=not args.skip_hashes,full_reproduction=args.full_reproduction,
            query_manifest=args.query_manifest,bootstrap_dataset=args.bootstrap_dataset,
            spatial_capture=args.spatial_capture,temporal_capture=args.temporal_capture)
    elif args.command=='validate':
        from .validation import validate_model_identity,validate_source_boundary,validate_input_manifest,validate_environment
        result=dict(model=validate_model_identity(root),sources=validate_source_boundary(root),inputs=validate_input_manifest(root),environment=validate_environment(root))
        result['passed']=all(r['passed'] for r in result.values())
    elif args.command=='reproduce':
        from .pipeline import reproduce_from_v3
        result=reproduce_from_v3(args.output,bootstrap_dataset=args.bootstrap_dataset,query_manifest=args.query_manifest,
            spatial_capture=args.spatial_capture,temporal_capture=args.temporal_capture,root=root)
    elif args.command=='audit-capture':
        from .capture_audit import audit_capture
        result=audit_capture(args.capture,args.split)
    elif args.command=='prepare-data':
        if args.kind=='bootstrap':
            from .bootstrap_data import build_bootstrap_dataset
            result=build_bootstrap_dataset(args.spatial_capture or root/'neural_shadow/datasets/v14/captures/spatial_pairs',args.temporal_capture or root/'neural_shadow/datasets/v14/captures/bootstrap_motion',
                config/'bootstrap_training.json',args.output,root=root)
        else:
            from .query_data import build_all_query_domains
            result=build_all_query_domains(config/'query_recipe.json',args.output,capture_root=args.capture_root,root=root)
    elif args.command=='train-bootstrap':
        from .bootstrap_training import train_temporal_bootstrap
        result=train_temporal_bootstrap(config/'bootstrap_training.json',args.dataset or root/'neural_shadow/datasets/v14/bootstrap',args.output,root=root)
    elif args.command=='train':
        from .training import train_final_fusion
        result=train_final_fusion(config/'training.json',args.output,initial_checkpoint=args.initial_checkpoint,query_manifest=args.query_manifest,root=root)
    elif args.command=='evaluate':
        from .evaluation import evaluate_quality_sequences,evaluate_static_regression
        if args.capture and args.domain not in ('independent_assets','static_native','static_regression'):
            raise ValueError('--capture applies to independent_assets/static_native/static_regression; sequence domains are configured in evaluation.json')
        if args.domain=='independent_assets':
            if args.checkpoint:raise ValueError('Independent asset files contain recorded runtime predictions; recapture for a different model')
            from .independent_evaluation import evaluate_independent_assets
            result=evaluate_independent_assets(args.capture or root/'neural_shadow/datasets/v14/evaluation/independent_assets',args.output)
        elif args.domain=='static_native':
            from .evaluation import evaluate_stationary_sequences
            result=evaluate_stationary_sequences(args.capture or root/'neural_shadow/datasets/v14/evaluation/static_native',args.output,config/'features.json',checkpoint=args.checkpoint,root=root)
        elif args.domain=='static_regression':result=evaluate_static_regression(args.capture or root/'neural_shadow/datasets/v14/evaluation/static_regression',args.output,config/'features.json',checkpoint=args.checkpoint,root=root)
        else:result=evaluate_quality_sequences(config/'evaluation.json',args.output,domain=args.domain,checkpoint=args.checkpoint,root=root)
    elif args.command=='export':
        from .export import export_fusion_weights,build_gpu_parity_cases
        result=export_fusion_weights(args.output/'V14RuntimeWeights.hlsl',checkpoint=args.checkpoint,root=root)
        if args.fixtures:
            result['fixtures']=build_gpu_parity_cases(args.output/'fixtures',config/'features.json',checkpoint=args.checkpoint,
                capture=root/'neural_shadow/datasets/v14/evaluation/composite_motion',root=root)
    elif args.command=='capture':
        from .capture import capture_profile
        result=capture_profile(args.profile,args.output,player=args.player,limit_cases=args.limit_cases,root=root)
    else:
        from .packaging import build_unity_package
        result=build_unity_package(args.output,root=root)
    displayed=result
    if isinstance(result,dict) and isinstance(result.get('sequences'),list):
        displayed={k:v for k,v in result.items() if k!='sequences'}
        displayed['sequences']=len(result['sequences'])
    print(json.dumps(displayed,ensure_ascii=False,default=str))
    if isinstance(result,dict) and result.get('passed') is False:raise SystemExit(1)


if __name__=='__main__':main()
