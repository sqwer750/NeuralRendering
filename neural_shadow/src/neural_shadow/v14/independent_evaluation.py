"""评估已记录的最终模型独立刚性资产；不考虑历史模型导入。"""
import gzip
from pathlib import Path
import numpy as np
from neural_shadow.common.io import read_json,write_json,sha256
from .feature_pipeline import align_previous_surface
METHODS=("v14","v3","pcss32","reference_delta")
REGIONS=("receiver","edge","asset","asset_edge","contact","new_or_invalid")
ASSET_BUFFERS = ('v14', 'v3', 'pcss32', 'teacher', 'teacher_check', 'mask', 'blocker', 'motion', 'geometry')

def load_asset_capture_frame(folder, meta):
    h, w = (meta['height'], meta['width'])
    arrays = {}
    for name in ASSET_BUFFERS:
        with gzip.open(folder / (name + '.f32.gz'), 'rb') as stream:
            values = np.frombuffer(stream.read(), dtype='<f4').reshape((h, w, 4) if name in ('geometry', 'motion') else (h, w))
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite capture: {folder}/{name}')
        arrays[name] = values
    return arrays


def reduce_asset_errors(values, selected, minimum):
    count = int(selected.sum())
    return dict(pixels=count, mse={name: float(np.square(values[..., i][selected], dtype=np.float64).mean()) if count >= minimum else None for i, name in enumerate(METHODS)})


def aggregate_asset_metrics(rows, region, metric):
    valid = [r['regions'][region][metric] for r in rows if r['regions'][region][metric]['mse']['v14'] is not None]
    return dict(frames=len(valid), pixels=sum((v['pixels'] for v in valid)), mse={m: float(np.mean([v['mse'][m] for v in valid])) if valid else None for m in METHODS})


def check_asset_quality_gate(value, kind, config):
    v = value['mse']
    if v['v14'] is None:
        return dict(status='insufficient_pixels', passed=None)
    floor = max(config['absolute_noise_floor'], config['noise_multiplier'] * v['reference_delta'])
    if kind == 'static':
        limit = max(config['static_v3_ratio_max'] * v['v3'], floor)
    elif kind == 'spatial':
        limit = max(config['spatial_pcss32_ratio_max'] * v['pcss32'], floor)
    elif kind == 'motion':
        limit = min(config['motion_v3_ratio_max'] * v['v3'], config['motion_pcss32_ratio_max'] * v['pcss32'])
        if min(v['v3'], v['pcss32']) <= floor:
            limit = max(v['v3'], v['pcss32']) + floor
    else:
        limit = min(v['v3'], v['pcss32']) + floor
    return dict(status='evaluated', passed=bool(v['v14'] <= limit), limit=limit, reference_noise_floor=floor, ratio_v3=v['v14'] / max(v['v3'], 1e-12), ratio_pcss32=v['v14'] / max(v['pcss32'], 1e-12))


def evaluate_independent_assets(capture, output):
    capture, output = Path(capture), Path(output)
    output.mkdir(parents=True,exist_ok=False)
    config = read_json(capture / 'protocol.json')
    complete = read_json(capture / 'complete.json')
    case_ids = [case['id'] for case in config['cases']]
    dynamic_frames = config['dynamic_frames']
    if not case_ids or len(case_ids) != len(set(case_ids)) or dynamic_frames < 1:
        raise ValueError('Invalid independent asset protocol')
    expected = {
        capture / kind / f'c{case_id}' / f'f{frame:03d}': (case_id, kind, frame)
        for case_id in case_ids
        for kind, frames in (('dynamic', range(dynamic_frames)), ('static', [dynamic_frames - 1]))
        for frame in frames
    }
    if not complete['complete'] or complete.get('limited') or complete['frames'] != len(expected) or complete['cases'] != len(case_ids):
        raise ValueError('Incomplete capture')
    missing_frames = [folder for folder in expected if not (folder / 'frame.json').is_file()]
    missing_buffers = [folder / (name + '.f32.gz') for folder in expected if folder.is_dir()
                       for name in ASSET_BUFFERS if not (folder / (name + '.f32.gz')).is_file()]
    if missing_frames or missing_buffers:
        result = dict(passed=False, completed=False, reason='Expected capture frames or numerical buffers unavailable',
                      missing_frames=len(missing_frames), missing_buffers=len(missing_buffers),
                      missing_frame_examples=[str(folder.relative_to(capture)) for folder in missing_frames[:9]],
                      missing_examples=[str(path) for path in missing_buffers[:9]],
                      frozen_conclusions='neural_shadow/models/v14_small/acceptance',
                      scope='Availability check only; no new pixel evaluation')
        write_json(output / 'receipt.json', result)
        return result
    frame_groups = {(case_id, kind): [] for case_id in case_ids for kind in ('dynamic', 'static')}
    unconverged = 0
    for folder, (case_id, kind, frame) in expected.items():
        meta = read_json(folder / 'frame.json')
        if (meta['case_id'] != case_id or meta['frame'] != frame
                or meta['stationary'] is not (kind == 'static')
                or meta['width'] != config[f'{kind}_width'] or meta['height'] != config[f'{kind}_height']):
            raise ValueError(f'Capture frame metadata differs from protocol: {folder}')
        unconverged += not meta['reference_converged']
        frame_groups[case_id, kind].append((folder, meta))
    if unconverged != complete['unconverged']:
        raise ValueError('Reference convergence count differs from completion receipt')
    cases = []
    for case in config['cases']:
        rows = []
        for kind in ('dynamic', 'static'):
            previous = None
            for folder, meta in frame_groups[case['id'], kind]:
                a = load_asset_capture_frame(folder, meta)
                prediction = np.stack([a[m] for m in METHODS[:3]] + [a['teacher']], axis=-1)
                errors = prediction - a['teacher_check'][..., None]
                support = np.zeros(a['mask'].shape, bool)
                temporal = np.zeros_like(errors)
                changes = np.zeros_like(errors)
                if previous is not None:
                    warp, support = align_previous_surface(a['motion'], previous['geometry'], previous['ids'])
                    temporal = errors - warp(previous['errors'])
                    changes = prediction - warp(previous['prediction'])
                    changes[..., 3] = temporal[..., 3]
                receiver = a['mask'] > 0.5
                edge = receiver & (a['teacher_check'] > 0.005) & (a['teacher_check'] < 0.995)
                asset = receiver & (a['motion'][..., 3] > 1)
                masks = dict(receiver=receiver, edge=edge, asset=asset, asset_edge=asset & edge, contact=receiver & (a['teacher_check'] < 0.995) & (a['blocker'] < 0.35), new_or_invalid=receiver & ~support)
                minimum = config['minimum_region_pixels']
                regions = {name: dict(spatial=reduce_asset_errors(errors, mask, minimum), motion=reduce_asset_errors(temporal, mask & support, minimum), stop=reduce_asset_errors(changes, mask & support, minimum)) for name, mask in masks.items()}
                rows.append(dict(kind=kind, frame=meta['frame'], teacher_converged=meta['reference_converged'], teacher_samples=meta['teacher_check_samples'], regions=regions))
                previous = dict(geometry=a['geometry'], ids=a['motion'][..., 3], errors=errors, prediction=prediction)
        results = {}
        selections = dict(spatial=[r for r in rows if r['kind'] == 'dynamic'], motion=[r for r in rows if r['kind'] == 'dynamic' and (4 <= r['frame'] <= 11 or 16 <= r['frame'] <= 23)], stop=[r for r in rows if r['kind'] == 'dynamic' and (12 <= r['frame'] <= 15 or 24 <= r['frame'] <= 27)], static=[r for r in rows if r['kind'] == 'static'])
        for kind, selected in selections.items():
            metric = 'spatial' if kind == 'static' else kind
            results[kind] = {}
            for region in REGIONS:
                value = aggregate_asset_metrics(selected, region, metric)
                value['gate'] = check_asset_quality_gate(value, kind, config)
                value['reference_converged'] = all((r['teacher_converged'] for r in selected))
                if not value['reference_converged']:
                    value['gate']['status'] = 'reference_unconverged'
                    value['gate']['passed'] = None
                results[kind][region] = value
        required = [results[k][r]['gate']['passed'] for k in results for r in REGIONS if r != 'new_or_invalid']
        optional_failures = any((results[k]['new_or_invalid']['gate']['passed'] is False for k in results))
        entry = dict(case=case, passed=all((v is True for v in required)) and (not optional_failures), metrics=results, rows=rows)
        cases.append(entry)
        write_json(output / f"c{case['id']}.json", entry)
        print(case['name'], 'accepted=' + str(entry['passed']), flush=True)
    evidence = {str(p.relative_to(capture)): sha256(p) for p in sorted(capture.rglob('*')) if p.is_file()}
    write_json(output / 'capture_hashes.json', evidence)
    report = dict(scope='Three independent rigid meshes, two lights each. Same native capture for all candidates; no retraining. Mean per-frame regional MSE; the current surface alignment contract defines valid reprojection. Insufficient regions and unconverged references cannot pass.', protocol=config, frames=len(expected), unconverged_frames=unconverged, accepted=all((c['passed'] for c in cases)), cases=[{k: v for k, v in c.items() if k != 'rows'} for c in cases])
    write_json(output / 'quality.json', report)
    return report
