"""从初始化到最终模型的完整自有重现链条。"""
from pathlib import Path
import torch
from neural_shadow.common.io import read_json,write_json,sha256
from neural_shadow.common.project import find_project_root,resolve_project_path
from .bootstrap_data import build_bootstrap_dataset, select_bootstrap_inputs
from .bootstrap_training import train_temporal_bootstrap
from .training import train_final_fusion
from .evaluation import evaluate_quality_sequences,evaluate_static_regression,evaluate_stationary_sequences
from .export import export_fusion_weights


def compare_checkpoints(candidate, reference):
    """Compare tensor values; serialization bytes are recorded separately."""
    actual = torch.load(candidate, weights_only=True, map_location='cpu')['state']
    expected = torch.load(reference, weights_only=True, map_location='cpu')['state']
    if actual.keys() != expected.keys():
        raise ValueError('Checkpoint tensor contracts differ')
    differences = {name: float((actual[name] - expected[name]).abs().max()) for name in actual}
    return dict(candidate_sha256=sha256(candidate), reference_sha256=sha256(reference),
                parameters=sum(value.numel() for value in actual.values()),
                tensors_equal=all(torch.equal(actual[name], expected[name]) for name in actual),
                maximum_absolute_difference=max(differences.values()), per_tensor=differences)


def compare_sequence_metrics(evaluation):
    sequences = evaluation['sequences']
    metrics = {}
    for region in sequences[0]['regions']:
        metrics[region] = {}
        for kind in ('spatial', 'motion'):
            means = {}
            for method in ('accepted_v14', 'candidate'):
                entries = [row['regions'][region][kind][method] for row in sequences]
                entries = [row for row in entries if row['mean'] is not None]
                support = sum(row['samples'] for row in entries)
                means[method] = (sum(row['mean'] * row['samples'] for row in entries) / support
                                 if support else None)
            a, b = means['accepted_v14'], means['candidate']
            metrics[region][kind] = dict(**means, ratio_to_accepted=b / max(a, 1e-12)
                                         if a is not None and b is not None else None)
    return dict(sequence_count=len(sequences), metrics=metrics,
                quality_gate_passes={method: sum(row['candidates'][method]['passed'] for row in sequences)
                                     for method in ('accepted_v14', 'candidate')},
                aggregation='Frame mean MSE, weighted by supported frames; full region and stop gates in sequence receipts')


def reproduce_from_v3(output,*,bootstrap_dataset=None,query_manifest=None,
                      spatial_capture=None,temporal_capture=None,root=None):
    root = Path(root).resolve() if root is not None else find_project_root()
    output = Path(output).resolve()
    configs = root / 'neural_shadow/configs/v14'
    dataset, captures = select_bootstrap_inputs(
        root, bootstrap_dataset=bootstrap_dataset, spatial_capture=spatial_capture, temporal_capture=temporal_capture)
    query_manifest = resolve_project_path(
        query_manifest if query_manifest is not None else read_json(configs / 'training.json')['query_manifest'], root)
    query_input = dict(path=str(query_manifest), sha256=sha256(query_manifest))
    if dataset is not None and not (dataset / 'manifest.json').is_file():
        raise FileNotFoundError(f'Missing bootstrap dataset manifest: {dataset}')
    output.mkdir(parents=True, exist_ok=False)
    if captures:
        dataset = output / 'bootstrap_dataset'
        build_bootstrap_dataset(captures['spatial_pairs'], captures['bootstrap_motion'],
                                configs / 'bootstrap_training.json', dataset, root=root)
    bootstrap_input = dict(path=str(dataset), manifest_sha256=sha256(dataset / 'manifest.json'))
    registration = dataset / 'registration.json'
    if registration.is_file():
        bootstrap_input['capture_manifests'] = read_json(registration).get('captures', {})
    inputs = dict(bootstrap=bootstrap_input, query_manifest=query_input)
    write_json(output / 'inputs.json', inputs)
    stages={}
    stages['bootstrap']=train_temporal_bootstrap(configs/'bootstrap_training.json',dataset,output/'bootstrap',root=root)
    initial=output/'bootstrap/final.pt'
    stages['final_training']=train_final_fusion(configs/'training.json',output/'training',
        initial_checkpoint=initial,query_manifest=query_manifest,root=root)
    checkpoint=output/'training/final.pt'
    for domain in ('composite_motion','expanded_motion'):
        result=evaluate_quality_sequences(configs/'evaluation.json',output/('evaluation_'+domain),
            domain=domain,checkpoint=checkpoint,root=root)
        stages['evaluation_'+domain]=dict(completed=result['completed'],frames=result['frames'])
        write_json(output/('comparison_'+domain+'.json'),compare_sequence_metrics(result))
    result=evaluate_static_regression(root/'neural_shadow/datasets/v14/evaluation/static_regression',
        output/'evaluation_static_regression',configs/'features.json',checkpoint=checkpoint,root=root)
    stages['evaluation_static_regression']=dict(completed=result['completed'],frames=len(result['rows']))
    result=evaluate_stationary_sequences(root/'neural_shadow/datasets/v14/evaluation/static_native',
        output/'evaluation_static_native',configs/'features.json',checkpoint=checkpoint,root=root)
    stages['evaluation_static_native']=dict(completed=result['completed'],frames=result['frames'])
    stages['export']=export_fusion_weights(output/'export/V14RuntimeWeights.hlsl',checkpoint=checkpoint,root=root)
    comparison=compare_checkpoints(checkpoint,root/'neural_shadow/models/v14_small/selected.pt')
    write_json(output/'checkpoint_comparison.json',comparison)
    result=dict(completed=True,stages=stages,inputs=inputs,initialization='Fresh temporal head trained with frozen V3 features',
        selected_model_changed=False,model_promoted=False,
        unavailable_regressions=['Base dynamic raw capture needs recapture','Original independent-asset numerical buffers were absent'],
        test_pixel_groups=[])
    write_json(output/'receipt.json',result);return result
