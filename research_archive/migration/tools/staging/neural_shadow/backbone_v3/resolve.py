"""Geometry-aware native reconstruction used by the frozen backbone."""
import numpy as np
import torch
import torch.nn.functional as F

def decode_normal(s):
    xy = s[2:4]
    z = 1 - xy.abs().sum(0, keepdim=True)
    return F.normalize(torch.cat((torch.where(z < 0, (1 - xy.flip(0).abs()) * torch.where(xy >= 0, 1.0, -1.0), xy), z)), dim=0)


def resolve_native_shadow(prediction, spatial, auxiliary, native_spatial, native_auxiliary, gpu_weights=None):
    _, h, w = native_spatial.shape
    _, ih, iw = spatial.shape
    device = prediction.device
    invx = float(np.float32(np.float32(1) + np.float32(1 / w)) - np.float32(1))
    invy = float(np.float32(np.float32(1) + np.float32(1 / h)) - np.float32(1))
    x = (torch.arange(w, device=device) + 0.5) * invx * iw - 0.5
    raw_y = (h - (torch.arange(h, device=device) + 0.5)) * invy
    uv_y = 1 - (1 - raw_y)
    y = ih - 0.5 - uv_y * ih
    py, px = torch.meshgrid(y, x, indexing='ij')
    bx, by = (px.floor(), py.floor())
    fx, fy = (px - bx, py - by)
    normal = decode_normal(native_spatial)
    low_normal = decode_normal(spatial)
    total = torch.zeros((h, w), device=device)
    weights = torch.zeros_like(total)
    depth = native_spatial[1] * 100
    for y in range(2):
        for x in range(2):
            ix = (bx + x).clamp(0, iw - 1).long()
            iy = (by + y).clamp(0, ih - 1).long()
            accept = (auxiliary[3, iy, ix] > 0.5) & ((spatial[1, iy, ix] * 100 - depth).abs() < torch.maximum(torch.full_like(depth, 0.03), depth * 0.005)) & ((low_normal[:, iy, ix] * normal).sum(0) > 0.9)
            weight = (fx if x else 1 - fx) * (fy if y else 1 - fy) * accept if gpu_weights is None else gpu_weights[(1 - y) * 2 + x]
            total += weight * prediction[0, iy, ix]
            weights += weight
    return torch.where(weights < 0.001, native_spatial[0], total / weights.clamp(min=1e-06)).clamp(0, 1)[None]
