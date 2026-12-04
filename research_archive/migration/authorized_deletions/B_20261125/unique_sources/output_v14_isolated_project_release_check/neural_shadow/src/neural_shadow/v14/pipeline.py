"""The complete owned initialization-to-final-model reproduction chain."""
from pathlib import Path
import torch
from neural_shadow.common.io import write_json,sha256
from neural_shadow.common.project import find_project_root
from .bootstrap_data import build_bootstrap_dataset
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
    root=Path(root) if root else find_project_root();output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    configs=root/'neural_shadow/configs/v14'
    dataset=Path(bootstrap_dataset) if bootstrap_dataset else root/'neural_shadow/datasets/v14/bootstrap'
    if not (dataset/'manifest.json').is_file():
        build_bootstrap_dataset(spatial_capture or root/'neural_shadow/datasets/v14/captures/spatial_pairs',
            temporal_capture or root/'neural_shadow/datasets/v14/captures/bootstrap_motion',configs/'bootstrap_training.json',dataset,root=root)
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
    result=dict(completed=True,stages=stages,initialization='Fresh temporal head trained with frozen V3 features',
        selected_model_changed=False,model_promoted=False,
        unavailable_regressions=['Base dynamic raw capture needs recapture','Original independent-asset numerical buffers were absent'],
        test_pixel_groups=[])
    write_json(output/'receipt.json',result);return result
