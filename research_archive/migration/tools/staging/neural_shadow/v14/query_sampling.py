"""Exact overlapping-region proposals for bootstrap and final training."""
import numpy as np
import torch
from .feature_pipeline import bilinear_footprint

QUERY_REGIONS=("receiver","edge","moving","moving_edge","contact","new_or_invalid")
def sample_bootstrap_regions(regions, quotas, rng):
    """Importance correct a mixture of overlapping region-uniform proposals."""
    n = len(regions)
    if not n or sum(quotas.values()) <= 0 or 'receiver' not in quotas or (quotas['receiver'] <= 0):
        raise ValueError('Uniform receiver quota is required')
    probabilities = np.zeros(n, dtype=np.float64)
    choices = []
    fallbacks = {}
    total = sum(quotas.values())
    for name, count in quotas.items():
        if name not in BOOTSTRAP_REGIONS or count < 0:
            raise ValueError('Invalid query quota')
        mask = regions[:, BOOTSTRAP_REGIONS.index(name)].copy()
        if not mask.any():
            mask = regions[:, 0].copy()
            fallbacks[name] = count
        eligible = np.flatnonzero(mask)
        if not len(eligible):
            raise ValueError('No receiver query')
        probabilities[eligible] += count / total / len(eligible)
        choices.extend(rng.choice(eligible, count, replace=True).tolist())
    selected = np.asarray(choices, dtype=np.int64)
    rng.shuffle(selected)
    importance = (1.0 / n / probabilities[selected]).astype('float32')
    return (selected, importance, fallbacks)

BOOTSTRAP_REGIONS=QUERY_REGIONS[:5]

def take_query_fields(packet, y, x):
    return dict(x=packet['x'][:, y, x].T, bases=packet['bases'][:, y, x].T, active=packet['active'][y, x], reactive=packet['reactive'][y, x], classic=packet['classic'][y, x])


def sample_bootstrap_queries(frame, packet, rng, count, previous=None, previous_target=None):
    mask = frame['mask'][:, :, 0] > 0.5
    y, x = np.where(mask)
    target = frame['teacher_check'][:, :, 0]
    edge = (target[y, x] > 0.005) & (target[y, x] < 0.995)
    moving = frame['motion'][y, x, 3] > 1
    contact = (target[y, x] < 0.995) & (frame['blocker'][y, x, 0] < 0.35)
    regions = np.stack((np.ones(len(y), bool), edge, moving, moving & edge, contact), -1)
    ids, importance, _ = sample_bootstrap_regions(regions, {k: count // 4 for k in ('receiver', 'edge', 'moving_edge', 'contact')}, rng)
    y, x = (y[ids], x[ids])
    device = packet['x'].device
    ty = torch.from_numpy(y).to(device)
    tx = torch.from_numpy(x).to(device)
    result = take_query_fields(packet, ty, tx)
    valid = packet['valid'][ty, tx]
    result.update(target=torch.from_numpy(target[y, x].copy()).to(device), importance=torch.from_numpy(importance).to(device), regions=torch.cat((torch.from_numpy(regions[ids]).to(device), (~valid)[:, None]), -1), valid=valid, sequence=torch.full((count,), frame['meta']['scene']['id'], device=device, dtype=torch.int32), frame=torch.full((count,), frame['meta']['frame'], device=device, dtype=torch.int16))
    if previous is not None:
        uv = torch.from_numpy(frame['motion'][y, x, :2].copy()).to(device)
        h, w = mask.shape
        coords, weights = bilinear_footprint(uv, h, w)
        py, px = (coords[:, :, 0].flatten(), coords[:, :, 1].flatten())
        prior = take_query_fields(previous, py, px)
        result.update({'previous_' + k: v.reshape(count, 4, *v.shape[1:]) for k, v in prior.items()})
        result['previous_target'] = previous_target[py, px].reshape(count, 4)
        result['previous_weights'] = weights
    else:
        for k, v in take_query_fields(packet, ty, tx).items():
            result['previous_' + k] = v[:, None].expand(-1, 4, *v.shape[1:]).clone()
        result['previous_target'] = result['target'][:, None].expand(-1, 4).clone()
        result['previous_weights'] = torch.full((count, 4), 0.25, device=device)
    return {k: v.detach().cpu() for k, v in result.items()}

def sample_held_queries(frame, packet, held, rng, count, prefix='held_'):
    y, x = np.where(frame['mask'][:, :, 0] > 0.5)
    t = frame['teacher_check'][:, :, 0]
    edge = (t[y, x] > 0.005) & (t[y, x] < 0.995)
    moving = frame['motion'][y, x, 3] > 1
    contact = (t[y, x] < 0.995) & (frame['blocker'][y, x, 0] < 0.35)
    regions = np.stack((np.ones(len(y), bool), edge, moving, edge & moving, contact), -1)
    choice, _, _ = sample_bootstrap_regions(regions, {k: count // 4 for k in ('receiver', 'edge', 'moving_edge', 'contact')}, rng)
    y = torch.from_numpy(y[choice]).cuda()
    x = torch.from_numpy(x[choice]).cuda()
    return {prefix + k: v.detach().cpu() for k, v in take_query_fields(held, y, x).items()}

def sample_regions(regions, quotas, rng):
    n = len(regions)
    if not n or quotas.get('receiver', 0) <= 0:
        raise ValueError('A nonempty receiver proposal is required')
    probability = np.zeros(n, dtype=np.float64)
    choices, empty = ([], {})
    total = sum(quotas.values())
    for name, count in quotas.items():
        if name not in QUERY_REGIONS or count < 0:
            raise ValueError('Invalid quota')
        mask = regions[:, QUERY_REGIONS.index(name)]
        if not mask.any():
            mask = regions[:, 0]
            empty[name] = count
        eligible = np.flatnonzero(mask)
        probability[eligible] += count / total / len(eligible)
        choices.extend(rng.choice(eligible, count, replace=True).tolist())
    selected = np.asarray(choices, dtype=np.int64)
    rng.shuffle(selected)
    importance = (1.0 / n / probability[selected]).astype('float32')
    return (selected, importance, empty)


def sample_training_queries(frame, packet, rng, quotas, previous=None, previous_target=None, held=None, reset=None):
    y, x = np.where(frame['mask'][:, :, 0] > 0.5)
    target = frame['teacher_check'][:, :, 0]
    edge = (target[y, x] > 0.005) & (target[y, x] < 0.995)
    moving = frame['motion'][y, x, 3] > 1
    contact = (target[y, x] < 0.995) & (frame['blocker'][y, x, 0] < 0.35)
    valid = packet['valid'].cpu().numpy()[y, x]
    regions = np.stack((np.ones(len(y), bool), edge, moving, moving & edge, contact, ~valid), -1)
    choice, importance, empty = sample_regions(regions, quotas, rng)
    population = len(y)
    spatial_mass = regions.mean(0).astype('float32')
    motion_mass = (regions & valid[:, None]).mean(0).astype('float32')
    y, x = (y[choice], x[choice])
    count, device = (len(choice), packet['x'].device)
    ty, tx = (torch.from_numpy(y).to(device), torch.from_numpy(x).to(device))
    result = take_query_fields(packet, ty, tx)
    result.update(target=torch.from_numpy(target[y, x].copy()).to(device), importance=torch.from_numpy(importance).to(device), regions=torch.from_numpy(regions[choice]).to(device), valid=packet['valid'][ty, tx], spatial_mass=torch.from_numpy(spatial_mass).to(device)[None].expand(count, -1), motion_mass=torch.from_numpy(motion_mass).to(device)[None].expand(count, -1), sequence=torch.full((count,), frame['meta']['scene']['id'], device=device, dtype=torch.int32), frame=torch.full((count,), frame['meta']['frame'], device=device, dtype=torch.int16))
    if previous is not None:
        uv = torch.from_numpy(frame['motion'][y, x, :2].copy()).to(device)
        h, w = packet['active'].shape
        coords, weights = bilinear_footprint(uv, h, w)
        py, px = (coords[:, :, 0].flatten(), coords[:, :, 1].flatten())
        prior = take_query_fields(previous, py, px)
        result.update({'previous_' + k: v.reshape(count, 4, *v.shape[1:]) for k, v in prior.items()})
        result['previous_target'] = previous_target[py, px].reshape(count, 4)
        result['previous_weights'] = weights
    else:
        for k, v in take_query_fields(packet, ty, tx).items():
            result['previous_' + k] = v[:, None].expand(-1, 4, *v.shape[1:]).clone()
        result['previous_target'] = result['target'][:, None].expand(-1, 4).clone()
        result['previous_weights'] = torch.full((count, 4), 0.25, device=device)
    for prefix, replay in (('held_', held), ('reset_', reset)):
        if replay is not None:
            result.update({prefix + k: v for k, v in take_query_fields(replay, ty, tx).items()})
    coverage = dict(sequence=frame['meta']['scene']['id'], frame=frame['meta']['frame'], receiver_pixels=population, population_counts=(spatial_mass * population).round().astype('int64').tolist(), query_counts=regions[choice].sum(0).tolist(), empty_strata=empty)
    return ({k: v.detach().cpu() for k, v in result.items()}, coverage, (ty, tx))

def draw_training_indices(pools, counts, extra, nextra, generators):
    base = {d: torch.randint(len(pools[d]['target']), (n,), generator=generators[1] if d == 'hard_motion' else generators[0]) for d, n in counts.items()}
    more = torch.randint(len(extra['target']), (nextra,), generator=generators[2])
    return (base, more)
