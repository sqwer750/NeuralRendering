"""Deterministic test sequences covering reset, motion and invalid history."""
import numpy as np

def make_synthetic_sequence(w, h):
    y, x = np.mgrid[:h, :w].astype('float32')
    result = []
    for index in range(5):
        moving = index in (1, 2)
        shift = min(index, 2) * 0.75
        raw = (0.5 + 0.5 * np.sin((x - shift) * 0.23) * np.cos(y * 0.09)).astype('float32')
        mask = ((x > 1) & (y > 1) & (x < w - 2) & (y < h - 2)).astype('float32')
        depth = (4 + x * 0.002).astype('float32')
        geometry = np.stack((np.zeros_like(x), np.zeros_like(x), np.ones_like(x), depth), -1)
        motion = np.stack(((x + 0.5 - (0.75 if moving else 0)) / w, (y + 0.5) / h, depth - (0.0015 if moving else 0), mask * 2), -1)
        if index == 2:
            motion[4:9, 4:9, 3] = 3
        coverage = np.full((h, w, 4), 0.25, dtype='float32')
        coverage[8:12, 8:12] = 0
        result.append(dict(native_spatial=np.stack((raw, depth / 100, x * 0, y * 0), -1), geometry=geometry, motion=motion.astype('float32'), mask=mask[..., None], resolve_weights=coverage, v3=np.clip(raw * 0.9 + 0.04, 0, 1)[..., None], pcss32=np.clip(raw * 0.8 + 0.1, 0, 1)[..., None]))
    return result
