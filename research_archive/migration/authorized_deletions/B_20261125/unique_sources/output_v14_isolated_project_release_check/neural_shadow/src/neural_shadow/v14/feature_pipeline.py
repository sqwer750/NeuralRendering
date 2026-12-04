"""Current spatial and two-frame features; bootstrap and final contracts are explicit."""
import numpy as np
import torch
import torch.nn.functional as F
from .capture_data import array_to_tensor

def surface_id_extrema(ids):
    a, b, c, d = (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:])
    return (np.minimum(np.minimum(a, b), np.minimum(c, d)), np.maximum(np.maximum(a, b), np.maximum(c, d)))

def align_previous_surface(motion, previous_geometry, previous_ids, cut=False):
    """motion stores top-left previous UV, previous surface depth, signed stable object ID."""
    grid = torch.from_numpy((motion[:, :, :2] * 2 - 1).copy())[None]

    def warp(a, mode='bilinear'):
        t = torch.from_numpy(np.array(a.transpose(2, 0, 1), copy=True, order='C'))[None]
        return F.grid_sample(t, grid, mode=mode, padding_mode='zeros', align_corners=False)[0].permute(1, 2, 0).numpy()
    depth = warp(previous_geometry[:, :, 3:4])[:, :, 0]
    oldid = warp(previous_ids[:, :, None])[:, :, 0]
    lo, hi = surface_id_extrema(previous_ids)
    h, w = previous_ids.shape
    x = np.floor(motion[:, :, 0] * w - 0.5).astype('int32')
    y = np.floor(motion[:, :, 1] * h - 0.5).astype('int32')
    inside = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
    xx = np.clip(x, 0, w - 2)
    yy = np.clip(y, 0, h - 2)
    minimum = lo[yy, xx]
    maximum = hi[yy, xx]
    support = inside & (motion[:, :, 3] > 0) & (motion[:, :, 2] > 0) & (minimum == motion[:, :, 3]) & (maximum == motion[:, :, 3])
    support &= np.abs(depth - motion[:, :, 2]) < np.maximum(0.03, 0.005 * motion[:, :, 2])
    if cut:
        support[:] = False
    return (warp, support)

def shift_neighborhood(value, y, x):
    h, w = value.shape[-2:]
    padding = max(abs(y), abs(x))
    p = F.pad(value[None], (padding,) * 4, mode='replicate')[0]
    return p[..., padding + y:padding + y + h, padding + x:padding + x + w]


def filter_native_shadow(raw, depth, normal, mask, radius):
    total = raw * 2
    mass = torch.full_like(raw, 2)
    minimum = raw.clone()
    maximum = raw.clone()
    tolerance = torch.maximum(torch.full_like(depth, 0.03), depth * 0.005)
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        packed = shift_neighborhood(torch.cat((raw[None], depth[None], normal, mask.float()[None])), dy * radius, dx * radius)
        accepted = (packed[5] > 0.5) & mask & ((packed[1] - depth).abs() < tolerance) & ((packed[2:5] * normal).sum(0) > 0.9)
        total += packed[0] * accepted
        mass += accepted
        minimum = torch.minimum(minimum, torch.where(accepted, packed[0], raw))
        maximum = torch.maximum(maximum, torch.where(accepted, packed[0], raw))
    return (total / mass, maximum - minimum)


def prepare_native_inputs(frame, device='cuda'):
    ns = array_to_tensor(frame['native_spatial'], device)
    mask = array_to_tensor(frame['mask'], device)[0] > 0.5
    geometry = array_to_tensor(frame['geometry'], device)
    normal = F.normalize(geometry[:3], dim=0)
    raw = ns[0]
    depth = geometry[3]
    f1, r1 = filter_native_shadow(raw, depth, normal, mask, 1)
    f2, r2 = filter_native_shadow(raw, depth, normal, mask, 2)
    v3 = array_to_tensor(frame['v3'], device)[0]
    classic = array_to_tensor(frame['pcss32'], device)[0]
    coverage = array_to_tensor(frame['resolve_weights'], device).sum(0)
    return dict(spatial=torch.stack((v3, raw, f1, f2, r1, r2, coverage, (depth / 100).clamp(0, 1))), normal=normal, mask=mask, classic=classic, geometry=frame['geometry'], ids=frame['motion'][:, :, 3], motion=frame['motion'], fallback=coverage < 0.001)


def build_spatial_anchor_features(current, previous=None, reset=False, config=None):
    cfg = config or dict(normal_cosine_min=0.95, static_flow_threshold_pixels=0.02, static_raw_change_threshold=0.002)
    s = current['spatial']
    h, w = s.shape[-2:]
    device = s.device
    reset = reset or previous is None or previous['spatial'].shape != s.shape
    metric_support = np.zeros((h, w), bool)
    runtime_support = torch.zeros((h, w), dtype=torch.bool, device=device)
    old = torch.stack((s[0], s[2], s[3]))
    old_raw = s[1]
    cosine = torch.ones_like(s[0])
    flow = torch.zeros_like(s[0])
    grid = None
    influenced = current['fallback'].clone()
    active = False
    if not reset:
        _, metric_support = align_previous_surface(current['motion'], previous['geometry'], previous['ids'], False)
        metric_support &= current['mask'].cpu().numpy()
        grid = torch.from_numpy((current['motion'][:, :, :2] * 2 - 1).copy()).to(device)[None]
        packed = torch.cat((previous['spatial'][[0, 2, 3, 1]], previous['normal'], previous['fallback'].float()[None]))
        warped = F.grid_sample(packed[None], grid, align_corners=False)[0]
        old, old_raw = (warped[:3], warped[3])
        cosine = (current['normal'] * F.normalize(warped[4:7], dim=0)).sum(0)
        runtime_support = torch.from_numpy(metric_support).to(device) & (cosine > cfg['normal_cosine_min'])
        influenced |= warped[7] > 1e-06
        y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
        uv = torch.from_numpy(current['motion'][:, :, :2].copy()).to(device)
        flow = torch.sqrt((uv[:, :, 0] * w - (x + 0.5)).square() + (uv[:, :, 1] * h - (y + 0.5)).square())
        mask = current['mask']
        active = bool((flow[mask] > cfg['static_flow_threshold_pixels']).any() or ((s[1] - previous['spatial'][1]).abs()[mask] > cfg['static_raw_change_threshold']).any())
    temporal = torch.stack((old[0], old[1], old[2], s[0] - old[0], s[2] - old[1], s[1] - old_raw, (flow / 32).clamp(0, 1), cosine))
    bases = torch.cat((s[:4], old, (old[0] + s[2] - old[1]).clamp(0, 1)[None]))
    active_mask = current['mask'] & active
    reactive = active_mask & (~runtime_support | influenced)
    return dict(x=torch.cat((s, temporal)), bases=bases, active=active_mask, reactive=reactive, classic=current['classic'], valid=torch.from_numpy(metric_support).to(device), grid=grid, reset=reset, stationary=not active and (not reset))


def bilinear_footprint(uv, h, w):
    grid = uv * 2 - 1
    pos = (grid + 1) * torch.tensor([w, h], device=uv.device) / 2 - 0.5
    base = pos.floor()
    fraction = pos - base
    points = []
    weights = []
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x = (base[:, 0].long() + dx).clamp(0, w - 1)
        y = (base[:, 1].long() + dy).clamp(0, h - 1)
        points.append(torch.stack((y, x), -1))
        weights.append((fraction[:, 0] if dx else 1 - fraction[:, 0]) * (fraction[:, 1] if dy else 1 - fraction[:, 1]))
    return (torch.stack(points, 1), torch.stack(weights, 1))

def build_bootstrap_features(current, previous=None, reset=False, config=None):
    p = build_spatial_anchor_features(current, previous, reset, config)
    influenced = current['fallback'].clone()
    if previous is not None and p['grid'] is not None:
        influenced |= F.grid_sample(previous['fallback'].float()[None, None], p['grid'], align_corners=False)[0, 0] > 1e-06
    support = p['valid'] & (p['x'][15] > (config or {}).get('normal_cosine_min', 0.95))
    p['active'] = current['mask']
    p['reactive'] = current['mask'] & (~support | influenced)
    return p


def make_held_inputs(current):
    """Freeze actual current geometry/inputs, replace only correspondence by identity."""
    import numpy as np
    held = dict(current)
    h, w = current['mask'].shape
    y, x = np.mgrid[:h, :w]
    motion = current['motion'].copy()
    motion[:, :, 0] = (x + 0.5) / w
    motion[:, :, 1] = (y + 0.5) / h
    motion[:, :, 2] = current['geometry'][:, :, 3]
    motion[:, :, 3] = current['ids']
    held['motion'] = motion
    return held

def build_fusion_features(current, previous=None, reset=False, config=None):
    packet = build_bootstrap_features(current, previous, reset, config)
    available = torch.full_like(packet['classic'], float(not packet['reset']))
    packet['x'] = torch.cat((packet['x'], available[None]))
    return packet


def predict_shadow_frame(model, packet, chunk=262144):
    shape = packet['active'].shape
    x = packet['x'].permute(1, 2, 0).reshape(-1, 17)
    b = packet['bases'].permute(1, 2, 0).reshape(-1, 8)
    fields = [x, b, packet['active'].reshape(-1), packet['reactive'].reshape(-1), packet['classic'].reshape(-1)]
    return torch.cat([model(*[v[i:i + chunk] for v in fields]) for i in range(0, len(x), chunk)]).reshape(shape)
