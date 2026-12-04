"""Explicit development/training capture access; sealed test pixels stay closed."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from neural_shadow.common.io import read_json
from neural_shadow.common.float_buffers import read_array,has_buffer

RUNTIME_BUFFERS=("native_spatial","geometry","motion","mask","resolve_weights","v3","pcss32")
LABELS=("teacher_check","teacher","blocker")

def read_capture_records(root, split, require_complete=True):
    root = Path(root)
    if split not in {'training', 'validation', 'regression'}:
        raise ValueError('Development APIs cannot open sealed test pixels')
    if require_complete and (not (root / 'complete.json').is_file()):
        raise ValueError('Capture is incomplete')
    records = []
    for p in sorted(root.glob('g*/f*/capture.json')):
        r = read_json(p)
        if r['scene']['split'] != split:
            raise ValueError('Mixed or unexpected capture split')
        records.append(dict(r, directory=p.parent))
    if not records:
        raise ValueError('No permitted frame metadata')
    return records


def load_capture_frame(record, names=None):
    c = record['scene']
    h, w = (c['height'], c['width'])
    d = record['directory']
    result = dict(meta=record)
    layout = {'low_spatial': (h // 2, w // 2, 4), 'low_auxiliary': (h // 2, w // 2, 4), 'native_spatial': (h, w, 4), 'resolve_weights': (h, w, 4), 'motion': (h, w, 4), 'geometry': (h, w, 4)}
    for name in names or ['low_spatial', 'low_auxiliary', 'native_spatial', 'resolve_weights', 'motion', 'geometry', 'mask', 'blocker', 'teacher', 'teacher_check', 'v3', 'pcss32']:
        shape = layout.get(name, (h, w, 1))
        a = read_array(d, name).reshape(shape)
        if not np.isfinite(a).all():
            raise ValueError('Nonfinite ' + str(d / name))
        result[name] = a
    light = record['light_view_direction']
    result['light'] = np.array([light[k] for k in ['x', 'y', 'z']] + [np.deg2rad(c['radius'])], dtype='float32')
    return result


def array_to_tensor(array, device='cpu'):
    return torch.from_numpy(np.array(array.transpose(2, 0, 1), copy=True, order='C')).to(device)

def iter_capture_frames(records):
    with ThreadPoolExecutor(max_workers=2) as executor:
        iterator = iter(records)
        pending = []
        for _ in range(2):
            r = next(iterator, None)
            if r is not None:
                pending.append((r, executor.submit(load_capture_frame, r, RUNTIME_BUFFERS + LABELS)))
        while pending:
            record, future = pending.pop(0)
            frame = future.result()
            next_record = next(iterator, None)
            if next_record is not None:
                pending.append((next_record, executor.submit(load_capture_frame, next_record, RUNTIME_BUFFERS + LABELS)))
            yield (record, frame)


def make_identity_frame(frame):
    result = dict(frame)
    ns = frame['native_spatial']
    h, w = ns.shape[:2]
    xy = ns[:, :, 2:4].copy()
    z = 1 - np.abs(xy).sum(-1, keepdims=True)
    folded = (1 - np.abs(xy[:, :, ::-1])) * np.where(xy >= 0, 1.0, -1.0)
    normal = np.concatenate((np.where(z < 0, folded, xy), z), -1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    result['geometry'] = np.concatenate((normal, ns[:, :, 1:2] * 100), -1).astype('float32')
    y, x = np.mgrid[:h, :w]
    mask = frame['mask'][:, :, 0] > 0.5
    result['motion'] = np.stack(((x + 0.5) / w, (y + 0.5) / h, ns[:, :, 1] * 100, mask), -1).astype('float32')
    return result

def iter_static_frames(root):
    for meta in sorted(Path(root).glob('g*/capture.json')):
        r = read_json(meta)
        c = r['scene']
        h, w = (c['height'], c['width'])
        d = meta.parent
        if c['split'] != 'validation':
            raise ValueError('Unexpected old static regression split')
        frame = {'meta': dict(r, directory=d), 'light': np.array(read_json(d / 'light.json')['light'], dtype='float32')}
        for name, ch in [('low_spatial', 4), ('low_auxiliary', 4), ('native_spatial', 4), ('resolve_weights', 4), ('mask', 1), ('teacher', 1), ('v3', 1), ('pcss32', 1)]:
            shape = (h // 2, w // 2, ch) if name.startswith('low_') else (h, w, ch)
            frame[name] = read_array(d, name).reshape(shape)
        frame['teacher_check'] = frame['teacher']
        yield frame
