"""Stage-specific training-only normalization and final quality-constrained objective."""
import torch
from .query_sampling import QUERY_REGIONS

FIELDS=("x","bases","active","reactive","classic")

def compute_bootstrap_normalizers(pool):
    weights = torch.zeros_like(pool['target'])
    rows = []
    for sid in torch.unique(pool['sequence']).tolist():
        selected = pool['sequence'] == sid
        importance = pool['importance'][selected]
        baseline = (pool['bases'][selected, 0] - pool['target'][selected]).square()
        total = torch.zeros_like(importance)
        stats = []
        for region, coefficient in enumerate((1.0, 1.0, 1.0, 1.0, 0.5)):
            region_weight = importance * pool['regions'][selected, region]
            mass = region_weight.sum()
            if mass <= 0:
                continue
            mse = max(1e-06, float((baseline * region_weight).sum() / mass))
            total += coefficient * region_weight / (mass * mse)
            stats.append(dict(region=QUERY_REGIONS[region], baseline_mse=mse, weight_mass=float(mass)))
        weights[selected] = total * len(total) / 4.5
        rows.append(dict(sequence=sid, regions=stats))
    weights /= weights.mean()
    return (weights, rows)

def compute_bootstrap_weights(pool):
    spatial, rows = compute_bootstrap_normalizers(pool)
    baseline = (pool['bases'][:, 0] - pool['target']).square()
    spatial_scale = float((spatial * baseline).mean().clamp(min=1e-06))
    past_v3 = (pool['previous_bases'][:, :, 0] * pool['previous_weights']).sum(1)
    past_target = (pool['previous_target'] * pool['previous_weights']).sum(1)
    delta = pool['bases'][:, 0] - pool['target'] - (past_v3 - past_target)
    valid = pool['has_temporal'] & pool['valid']
    pseudo = dict(pool, target=torch.zeros_like(delta), bases=delta[:, None], importance=pool['importance'] * valid)
    temporal, temporal_rows = compute_bootstrap_normalizers(pseudo)
    temporal_scale = float((temporal * delta.square()).mean().clamp(min=1e-06))
    hold = spatial * pool['has_temporal']
    hold /= hold.mean()
    hold_scale = float((hold * baseline).mean().clamp(min=1e-06))
    return (dict(spatial=spatial / spatial_scale, temporal=temporal / temporal_scale, hold=hold / hold_scale), dict(spatial=rows, temporal=temporal_rows, spatial_scale=spatial_scale, temporal_scale=temporal_scale, hold_scale=hold_scale, training_only=True))


def compute_bootstrap_loss(model, pool, weights, ix, coefficients):
    p = model(*[pool[k][ix] for k in FIELDS])
    old = model(*[pool['previous_' + k][ix] for k in FIELDS])
    old = (old * pool['previous_weights'][ix]).sum(-1)
    held = model(*[pool['held_' + k][ix] for k in FIELDS])
    reset = model(*[pool['reset_' + k][ix] for k in FIELDS])
    target = pool['target'][ix]
    old_target = (pool['previous_target'][ix] * pool['previous_weights'][ix]).sum(1)
    parts = dict(spatial=((p - target).square() * weights['spatial'][ix]).mean(), temporal=((p - target - (old - old_target)).square() * weights['temporal'][ix]).mean(), stop=(((p - held).square() + (reset - held).square()) * 0.5 * weights['hold'][ix]).mean(), static=(((held - pool['bases'][ix, 0]).square() + (reset - pool['bases'][ix, 0]).square()) * 0.5 * weights['hold'][ix]).mean())
    total = parts['spatial'] + sum((coefficients[k] * parts[k] for k in ('temporal', 'stop', 'static')))
    return (total, parts)

def compute_query_normalizers(pool):
    weights = torch.zeros_like(pool['target'])
    rows = []
    for sid in torch.unique(pool['sequence']).tolist():
        selected = pool['sequence'] == sid
        importance = pool['importance'][selected]
        baseline = (pool['bases'][selected, 0] - pool['target'][selected]).square()
        total = torch.zeros_like(importance)
        stats = []
        for region, coefficient in enumerate((1.0, 1.0, 1.0, 1.0, 0.5, 1.0)):
            region_weight = importance * pool['regions'][selected, region]
            mass = region_weight.sum()
            if mass <= 0:
                continue
            mse = max(1e-06, float((baseline * region_weight).sum() / mass))
            total += coefficient * region_weight / (mass * mse)
            stats.append(dict(region=QUERY_REGIONS[region], baseline_mse=mse, weight_mass=float(mass)))
        weights[selected] = total * len(total) / 5.5
        rows.append(dict(sequence=sid, regions=stats))
    weights /= weights.mean()
    return (weights, rows)

def compute_domain_weights(pools, counts):
    total = sum(counts.values())
    prob = {k: v / total for k, v in counts.items()}
    dynamic = sum((p for k, p in prob.items() if k != 'spatial_anchor'))
    stats = {}
    weights = {}
    spatial_scale = temporal_scale = hold_scale = 0.0
    for key, pool in pools.items():
        sw, rows = compute_query_normalizers(pool)
        base = (pool['bases'][:, 0] - pool['target']).square()
        ss = float((sw * base).mean())
        spatial_scale += prob[key] * ss
        tw = torch.zeros_like(sw)
        ts = 0.0
        if key != 'spatial_anchor':
            past = (pool['previous_bases'][:, :, 0] * pool['previous_weights']).sum(1)
            target = (pool['previous_target'] * pool['previous_weights']).sum(1)
            delta = pool['bases'][:, 0] - pool['target'] - (past - target)
            tw, trows = compute_query_normalizers(dict(pool, target=torch.zeros_like(delta), bases=delta[:, None], importance=pool['importance'] * pool['valid']))
            ts = float((tw * delta.square()).mean())
            temporal_scale += prob[key] / dynamic * ts
            hold_scale += prob[key] / dynamic * ss
        weights[key] = dict(spatial=sw, temporal=tw, hold=sw.clone() if key != 'spatial_anchor' else torch.zeros_like(sw))
        stats[key] = dict(probability=prob[key], spatial_baseline=ss, temporal_baseline=ts, regions=rows)
    spatial_scale = max(1e-06, spatial_scale)
    temporal_scale = max(1e-06, temporal_scale)
    hold_scale = max(1e-06, hold_scale)
    for w in weights.values():
        w['spatial'] /= spatial_scale
        w['temporal'] /= temporal_scale * dynamic
        w['hold'] /= hold_scale * dynamic
        assert all((torch.isfinite(v).all() for v in w.values()))
    return (weights, dict(domains=stats, spatial_scale=spatial_scale, temporal_scale=temporal_scale, hold_scale=hold_scale, dynamic_probability=dynamic))

def compute_static_quality_penalty(held, reset, baseline, target, mode, ratio=1.01):
    if mode != 'quality':
        raise ValueError(mode)
    bound = ratio * (baseline - target).square()
    return 0.5 * ((held - target).square().sub(bound).relu() + (reset - target).square().sub(bound).relu())


def compute_fusion_loss(model, pool, weights, mode, coefficients, ratio=1.01):
    p = model(*[pool[k] for k in FIELDS])
    old = model(*[pool['previous_' + k] for k in FIELDS])
    old = (old * pool['previous_weights']).sum(-1)
    held = model(*[pool['held_' + k] for k in FIELDS])
    reset = model(*[pool['reset_' + k] for k in FIELDS])
    target = pool['target']
    past = (pool['previous_target'] * pool['previous_weights']).sum(-1)
    parts = dict(spatial=((p - target).square() * weights['spatial']).mean(), temporal=((p - target - (old - past)).square() * weights['temporal']).mean(), stop=(0.5 * ((p - held).square() + (reset - held).square()) * weights['hold']).mean(), static=(compute_static_quality_penalty(held, reset, pool['bases'][:, 0], target, mode, ratio) * weights['hold']).mean())
    return (parts['spatial'] + sum((coefficients[k] * parts[k] for k in ('temporal', 'stop', 'static'))), parts)


def compute_extra_weights(pool, base_normalizers):
    sw, _ = compute_query_normalizers(pool)
    past = (pool['previous_bases'][:, :, 0] * pool['previous_weights']).sum(-1)
    target = (pool['previous_target'] * pool['previous_weights']).sum(-1)
    delta = pool['bases'][:, 0] - pool['target'] - (past - target)
    tw, _ = compute_query_normalizers(dict(pool, target=torch.zeros_like(delta), bases=delta[:, None], importance=pool['importance'] * pool['valid']))
    return dict(spatial=sw / base_normalizers['spatial_scale'], temporal=tw / base_normalizers['temporal_scale'], hold=sw / base_normalizers['hold_scale'])
