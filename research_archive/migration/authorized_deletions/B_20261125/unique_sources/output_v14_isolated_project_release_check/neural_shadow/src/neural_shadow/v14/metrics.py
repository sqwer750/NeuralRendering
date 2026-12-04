"""Region-wise spatial, motion and shadow-change metrics; original gates are diagnostic."""
import numpy as np
import torch
import torch.nn.functional as F

REGIONS=("receiver","edge","moving","moving_edge","contact","new_or_invalid","fallback_influenced","without_fallback")
GATED=("receiver","edge","moving","moving_edge")

def summarize_values(values):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(values):
        return dict(mean=None, p95=None, maximum=None, samples=0)
    return dict(mean=float(values.mean()), p95=float(np.percentile(values, 95)), maximum=float(values.max()), samples=len(values))


def longest_failure_run(values):
    longest = run = 0
    for value in values:
        run = run + 1 if value else 0
        longest = max(longest, run)
    return longest


def build_evaluation_masks(frame, support, previous_fallback=None, warp=None):
    mask = frame['mask'][:, :, 0] > 0.5
    target = frame['teacher_check'][:, :, 0]
    edge = mask & (target > 0.005) & (target < 0.995)
    moving = mask & (frame['motion'][:, :, 3] > 1)
    contact = mask & (target < 0.995) & (frame['blocker'][:, :, 0] < 0.35)
    fallback = frame['resolve_weights'].sum(-1) < 0.001
    influenced = fallback.copy()
    if previous_fallback is not None:
        influenced |= warp(previous_fallback[:, :, None].astype('float32'))[:, :, 0] > 1e-06
    return dict(receiver=mask, edge=edge, moving=moving, moving_edge=moving & edge, contact=contact, new_or_invalid=mask & ~support, fallback_influenced=mask & influenced, without_fallback=mask & ~influenced)

def measure_region_errors(errors, temporal, regions, support, methods):
    spatial_squared = errors.square()
    motion_squared = temporal.square() if temporal is not None else None
    result = {}
    for name, mask in regions.items():
        count = int(mask.sum())
        valid = int((mask & support).sum()) if temporal is not None else 0

        def reduce(squared, selected, n):
            if not n:
                return dict.fromkeys(methods)
            selected = torch.from_numpy(selected.copy()).to(errors.device)
            return dict(zip(methods, (squared[:, selected].sum(1, dtype=torch.float64) / n).cpu().tolist()))
        result[name] = dict(pixels=count, valid_pixels=valid, spatial=reduce(spatial_squared, mask, count), motion=reduce(motion_squared, mask & support, valid))
    return result


def summarize_sequence_quality(rows, case, methods, calibration):
    regions = {}
    for name in REGIONS:
        entry = {}
        for kind in ('spatial', 'motion'):
            entry[kind] = {m: summarize_values([r['regions'][name][kind][m] for r in rows]) for m in methods}
        reference = entry['motion']['reference_delta']['mean']
        floor = max(1e-08, 3 * reference) if reference is not None else 1e-08
        entry['bad_run_frames_vs_v3'] = {m: longest_failure_run([r['regions'][name]['motion'][m] is not None and r['regions'][name]['motion'][m] > r['regions'][name]['motion']['v3'] + floor for r in rows]) for m in methods if m not in ('reference_delta', 'v3', 'pcss32')}
        entry['mean_pixels'] = float(np.mean([r['regions'][name]['pixels'] for r in rows]))
        entry['mean_valid_pixels'] = float(np.mean([r['regions'][name]['valid_pixels'] for r in rows]))
        regions[name] = entry
    candidates = {}
    for method in methods:
        if method in ('v3', 'pcss32', 'reference_delta'):
            continue
        spatial = {}
        motion = {}
        for name in GATED + ('new_or_invalid',):
            row = regions[name]['spatial']
            candidate = row[method]['mean']
            classic = row['pcss32']['mean']
            ratio = candidate / max(classic, 1e-12) if candidate is not None and classic is not None else None
            spatial[name] = dict(mse=candidate, ratio_pcss32=ratio, passed=ratio is not None and ratio <= 1.03)
        for name in GATED:
            row = regions[name]['motion']
            value = row[method]['mean']
            old = row['v3']['mean']
            classic = row['pcss32']['mean']
            frozen = calibration['regions'][name]
            bound = max(old, classic) + frozen['absolute_floor'] if frozen['near_zero'] else min(0.9 * old, 1.03 * classic)
            motion[name] = dict(mse=value, ratio_v3=value / max(old, 1e-12), ratio_pcss32=value / max(classic, 1e-12), gate_ratio=value / max(bound, 1e-12), absolute_floor=frozen['absolute_floor'], near_zero=frozen['near_zero'], passed=value <= bound)
        cuts = []
        for cut in [r['frame'] for r in rows if r['cut']]:
            window = [r for r in rows if cut <= r['frame'] <= cut + 5]
            cut_ratios = {}
            for name in GATED:
                values = summarize_values([r['regions'][name]['spatial'][method] for r in window])['mean']
                base = summarize_values([r['regions'][name]['spatial']['pcss32'] for r in window])['mean']
                cut_ratios[name] = values / max(base, 1e-12) if values is not None and base is not None else None
            cuts.append(dict(frame=cut, frames=len(window), spatial_ratios_pcss32=cut_ratios, passed=all((v is not None and v <= 1.03 for v in cut_ratios.values()))))
        spatial_passed = all((r['passed'] for r in spatial.values()))
        motion_passed = all((r['passed'] for r in motion.values()))
        candidates[method] = dict(spatial=spatial, motion=motion, cut_windows=cuts, spatial_passed=spatial_passed, motion_passed=motion_passed, cut_windows_passed=all((r['passed'] for r in cuts)), passed=spatial_passed and motion_passed and all((r['passed'] for r in cuts)))
    return dict(id=case['id'], category=case['category'], motion=case['motion'], frames=len(rows), regions=regions, candidates=candidates)

def build_shadow_change_masks(target, previous_target, grid, mask, valid, object_ids, reference_temporal, config):
    empty = torch.zeros_like(mask, dtype=torch.bool)
    if previous_target is None or grid is None or reference_temporal is None:
        return {'shadow_change': empty, 'ground_shadow_change': empty}
    past = F.grid_sample(previous_target[None, None], grid, align_corners=False)[0, 0]
    threshold = (config['shadow_change_noise_sigma'] * reference_temporal.abs()).clamp(min=config['shadow_change_absolute_min'])
    changed = mask & valid & ((target - past).abs() > threshold)
    return {'shadow_change': changed, 'ground_shadow_change': changed & (object_ids == 1)}


def summarize_shadow_change(rows, methods, config):
    result = {}
    for region in ['shadow_change', 'ground_shadow_change']:
        selected = [r['shadow_regions'][region] for r in rows if r['shadow_regions'][region]['valid_pixels'] >= config['shadow_change_min_pixels']]
        stats = {m: summarize_values([r['motion'][m] for r in selected]) for m in methods}
        gates = {}
        v3 = stats['v3']['mean']
        classic = stats['pcss32']['mean']
        noise = stats['reference_delta']['mean']
        bound = None
        if None not in (v3, classic, noise):
            floor = max(1e-08, config['motion_noise_multiplier'] * noise)
            bound = max(v3, classic) + floor if v3 <= floor and classic <= floor else min(config['motion_v3_ratio_max'] * v3, config['motion_pcss32_ratio_max'] * classic)
        for name in methods:
            if name in ['v3', 'pcss32', 'reference_delta']:
                continue
            value = stats[name]['mean']
            available = value is not None and bound is not None
            gates[name] = dict(available=available, mse=value, bound=bound, ratio=value / max(bound, 1e-12) if available else None, passed=bool(available and value <= bound))
        result[region] = dict(valid_frames=len(selected), valid_pixel_observations=sum((r['valid_pixels'] for r in selected)), motion=stats, candidates=gates)
    return result
