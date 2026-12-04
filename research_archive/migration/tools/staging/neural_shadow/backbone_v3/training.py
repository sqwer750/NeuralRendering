"""V3 training and held-out evaluation, independent of earlier model code."""
import argparse
import copy
import gzip
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from .model import V3SpatialBackbone
from neural_shadow.common.randomness import seed_everything,state_dict_sha256
from neural_shadow.common.project import find_project_root

CONFIGS = {'data': dict(width=4, dilation=1, cosine=False, edge=0.0), 'cosine': dict(width=4, dilation=1, cosine=True, edge=0.0), 'edge': dict(width=4, dilation=1, cosine=False, edge=2.0), 'receptive': dict(width=4, dilation=2, cosine=False, edge=0.0), 'blocker': dict(width=4, dilation=1, cosine=False, edge=0.0, blocker=True), 'combined': dict(width=4, dilation=1, cosine=True, edge=2.0, blocker=True)}

def read_v3_records(root, allowed):
    if not allowed or not set(allowed) <= {'training', 'validation', 'test', 'diagnostic'}:
        raise ValueError('Explicit known access splits required')
    result = []
    for p in sorted((root / 'metadata').glob('g*/f*/capture.json')):
        m = json.loads(p.read_text(encoding='utf-8'))
        if m['split'] in allowed:
            result.append(dict(m, directory=root / 'frames' / f"g{m['group']:03d}" / f"f{m['frame']}"))
    return result


def load_v3_frame(m):
    h, w = (m['height'], m['width'])
    d = m['directory']

    def load(name, c):
        with gzip.open(d / (name + '.f32.gz'), 'rb') as f:
            a = np.frombuffer(f.read(), dtype='<f4').reshape(h, w, c)
        if not np.isfinite(a).all():
            raise ValueError(f'Nonfinite {d}/{name}')
        return torch.from_numpy(a.transpose(2, 0, 1).copy())
    s, a, t, p = (load('spatial', 4), load('auxiliary', 4), load('teacher', 1), load('pcss32', 1))
    original_aux = a.clone()
    a[:1] = load('blocker_raw', 1)
    return dict(spatial=s, aux=a, aux_v2=original_aux, target=t, pcss32=p, mask=(a[3:4] > 0.5).float(), light=torch.tensor([m['light_view_direction'][k] for k in ('x', 'y', 'z')] + [np.deg2rad(m['radius_degrees'])], dtype=torch.float32), meta=m)


def validate_v3_dataset(root, protocol):
    cfg = json.loads(protocol.read_text(encoding='utf-8'))
    complete = json.loads((root / 'complete.json').read_text(encoding='utf-8'))
    if complete['frames'] != 1920 or complete['groups'] != 240 or (root / 'failure.txt').exists():
        raise ValueError('Incomplete capture receipt')
    manifest = root / 'manifest.json'
    frozen = protocol.parent / 'capture_manifest.json'
    if manifest.read_bytes() != frozen.read_bytes():
        raise ValueError('Capture differs from preregistered manifest')
    cases = json.loads(manifest.read_text(encoding='utf-8'))['cases']
    if [c['group'] for c in cases] != list(range(240)):
        raise ValueError('Wrong group population')
    for c in cases:
        split = 'training' if c['group'] < 144 else 'validation' if c['group'] < 192 else 'test'
        if c['split'] != split or c['frames'] != 8 or c['category'] not in cfg['test_categories']:
            raise ValueError('Split protocol mismatch')
    expected = {(c['group'], f): c for c in cases for f in range(c['frames'])}
    metadata = read_v3_records(root, {'training', 'validation', 'test'})
    if {(r['group'], r['frame']) for r in metadata} != set(expected) or len(metadata) != 1920:
        raise ValueError('Incomplete v3 dataset')
    for r in metadata:
        c = expected[r['group'], r['frame']]
        if r['split'] != c['split'] or r['seed'] != c['seed'] or r['category'] != c['category'] or ((r['width'], r['height']) != (960, 540)):
            raise ValueError('Metadata contract mismatch')
        for name in ('spatial', 'auxiliary', 'blocker_raw', 'pcss32', 'teacher'):
            if not (r['directory'] / (name + '.f32.gz')).is_file():
                raise ValueError('Missing required frame buffer')
    seeds = [c['seed'] for c in cases]
    if len(seeds) != len(set(seeds)):
        raise ValueError('Group seed leakage')
    paths = set()
    total_bytes = 0
    for line in (root / 'files.jsonl').read_text(encoding='utf-8').splitlines():
        item = json.loads(line)
        p = (root / item['path']).resolve()
        if not p.is_relative_to(root.resolve()) or item['path'] in paths:
            raise ValueError('Invalid or duplicate evidence path')
        paths.add(item['path'])
        raw = p.read_bytes()
        total_bytes += len(raw)
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('Changed capture bytes')
    return dict(frames=len(metadata), groups=len(cases), files=len(paths), compressed_bytes=total_bytes, checked='metadata and compressed byte hashes; test pixels not decoded', protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())


def evaluate_v3_model(model, metadata, device):
    result = []
    model.eval()
    with torch.no_grad():
        for m in metadata:
            f = load_v3_frame(m)
            s, a, l = [f[k][None].to(device) for k in ('spatial', 'aux', 'light')]
            p = model(s, a, l)[0].cpu()
            mask = f['mask'].bool()
            target = f['target']
            result.append(dict(group=m['group'], frame=m['frame'], category=m['category'], mse=float(((p - target)[mask] ** 2).mean()), pcss32_mse=float(((f['pcss32'] - target)[mask] ** 2).mean())))
    categories = {c: float(np.mean([r['mse'] for r in result if r['category'] == c])) for c in sorted({r['category'] for r in result})}
    return dict(macro_mse=float(np.mean(list(categories.values()))), category_mse=categories, frames=result)


def build_v3_patch_pool(metadata, seed):
    rng = np.random.default_rng(seed)
    pool = []
    digest = hashlib.sha256()
    for i, m in enumerate(metadata):
        f = load_v3_frame(m)
        support = f['mask'][0].numpy() > 0.5
        t = f['target'][0].numpy()
        edge = support & (t > 0.005) & (t < 0.995)
        patches = []
        for area in (support, edge if edge.any() else support):
            ys, xs = np.where(area)
            if len(ys) < 100:
                raise ValueError('Insufficient support')
            for _ in range(4):
                k = rng.integers(len(ys))
                y = int(np.clip(ys[k] - 32, 0, t.shape[0] - 64))
                x = int(np.clip(xs[k] - 32, 0, t.shape[1] - 64))
                patch = tuple((f[key][:, y:y + 64, x:x + 64].clone() for key in ('spatial', 'aux', 'target', 'mask'))) + (f['light'],)
                for tensor in patch:
                    digest.update(tensor.numpy().tobytes())
                patches.append(patch)
        pool.append(patches)
        if i % 128 == 0:
            print(json.dumps(dict(event='v3_pool', frames=i + 1)), flush=True)
    return (pool, digest.hexdigest())


def train_v3_backbone(data, output, protocol, epochs=60, resume=False):
    if resume and (not output.is_dir() or (output / 'training_receipt.json').exists()):
        raise ValueError('Only an interrupted, unfinished study can resume')
    output.mkdir(parents=True, exist_ok=resume)
    torch.set_num_threads(4)
    device = torch.device('cuda')
    source = Path(__file__)
    if resume:
        for config_path in (protocol, protocol.parent / 'training.json'):
            if (output / config_path.name).read_bytes() != config_path.read_bytes():
                raise ValueError('Resume configuration changed')
        saved = output / 'resume_source.py'
        if saved.exists() and saved.read_bytes() != source.read_bytes():
            raise ValueError('Resume implementation changed')
        saved.write_bytes(source.read_bytes())
    else:
        (output / 'training_source.py').write_bytes(source.read_bytes())
        for config_path in (protocol, protocol.parent / 'training.json'):
            (output / config_path.name).write_bytes(config_path.read_bytes())
    integrity = validate_v3_dataset(data, protocol)
    (output / 'data_integrity.json').write_text(json.dumps(integrity, indent=2), encoding='utf-8')
    cfg = json.loads(protocol.read_text(encoding='utf-8'))
    training = read_v3_records(data, {'training'})
    validation = read_v3_records(data, {'validation'})
    if len(training) != 1152 or len(validation) != 384:
        raise ValueError('Wrong development split')
    shortlist = [m for m in validation if m['frame'] in (0, 7)]
    patches, pool_hash = build_v3_patch_pool(training, cfg['seeds'][0])
    reports = []
    if resume and json.loads((output / 'development_access.json').read_text(encoding='utf-8'))['patch_pool_sha256'] != pool_hash:
        raise ValueError('Resumed patch pool differs')
    (output / 'development_access.json').write_text(json.dumps(dict(pixel_groups=sorted({m['group'] for m in training + validation}), test_pixel_groups=[], patch_pool_sha256=pool_hash), indent=2), encoding='utf-8')
    cached = [load_v3_frame(m) for m in shortlist]

    def score(model):
        values = []
        model.eval()
        with torch.no_grad():
            for f in cached:
                s, a, l = [f[k][None].to(device) for k in ('spatial', 'aux', 'light')]
                p = model(s, a, l)[0].cpu()
                mask = f['mask'].bool()
                values.append(float(((p - f['target'])[mask] ** 2).mean()))
        return float(np.mean(values))

    def run(name, seed):
        config = CONFIGS[name]
        folder = output / f'{name}_seed{seed}'
        if resume and (folder / 'report.json').exists():
            old = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
            if old['config'] != config or old['seed'] != seed or old['name'] != name or (len(old['history']) != epochs) or (hashlib.sha256((folder / 'best.pt').read_bytes()).hexdigest() != old['checkpoint_sha256']):
                raise ValueError('Completed run changed')
            reports.append(old)
            print(json.dumps(dict(event='v3_reused', run=old['run'], checkpoint_sha256=old['checkpoint_sha256'])), flush=True)
            return
        if folder.exists():
            if not resume or list(folder.iterdir()):
                raise ValueError('Partial run contains unexpected evidence; preserve it before retry')
            (output / (folder.name + '_interruption.json')).write_text(json.dumps(dict(reason='User interrupted the prior turn; no completed checkpoint existed', action='restart same logical trial with unchanged seed and hyperparameters', seed=seed, name=name), indent=2), encoding='utf-8')
        folder.mkdir(exist_ok=resume)
        seed_everything(seed, deterministic=True)
        rng = np.random.default_rng(seed)
        model = V3SpatialBackbone(config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        initial = state_dict_sha256(model)
        best = score(model)
        best_epoch = 0
        state = copy.deepcopy(model.state_dict())
        history = []
        start = time.monotonic()
        for epoch in range(1, epochs + 1):
            selected = [points[int(rng.integers(4)) + offset] for points in patches for offset in (0, 4)]
            order = rng.permutation(len(selected))
            model.train()
            losses = []
            for index in range(0, len(order), 8):
                s, a, t, m, l = [torch.stack(x).to(device) for x in zip(*(selected[k] for k in order[index:index + 8]))]
                optimizer.zero_grad(set_to_none=True)
                p = model(s, a, l)
                p, t, m = (p[:, :, 5:-5, 5:-5], t[:, :, 5:-5, 5:-5], m[:, :, 5:-5, 5:-5])
                weight = m * (1 + config['edge'] * ((t > 0.005) & (t < 0.995)))
                loss = ((p - t) ** 2 * weight).sum() / weight.sum().clamp(min=1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            value = score(model)
            if value < best:
                best, best_epoch, state = (value, epoch, copy.deepcopy(model.state_dict()))
            history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation_mse=value))
            if epoch % 5 == 0:
                print(json.dumps(dict(event='v3_train', candidate=name, seed=seed, epoch=epoch, best=best, seconds=time.monotonic() - start)), flush=True)
        model.load_state_dict(state)
        full = evaluate_v3_model(model, validation, device)
        torch.save(dict(state=model.cpu().state_dict(), config=config, epoch=best_epoch), folder / 'best.pt')
        receipt = dict(name=name, run=folder.name, config=config, seed=seed, epoch=best_epoch, parameters=sum((p.numel() for p in model.parameters())), initial_state_sha256=initial, checkpoint_sha256=hashlib.sha256((folder / 'best.pt').read_bytes()).hexdigest(), validation=full, history=history, seconds=time.monotonic() - start)
        (folder / 'report.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
        reports.append(receipt)
    for name in CONFIGS:
        run(name, cfg['seeds'][0])
    finalists = [r['name'] for r in sorted(reports, key=lambda r: r['validation']['macro_mse'])[:2]]
    for seed in cfg['seeds'][1:]:
        for name in finalists:
            run(name, seed)
    winner = min(finalists, key=lambda n: np.mean([r['validation']['macro_mse'] for r in reports if r['name'] == n]))
    selected = min([r for r in reports if r['name'] == winner], key=lambda r: r['validation']['macro_mse'])
    receipt = dict(scope='validation-only freeze; test remains unopened', candidate=selected['run'], winner=winner, runs=reports, protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(), manifest_sha256=hashlib.sha256((data / 'manifest.json').read_bytes()).hexdigest(), test_pixel_groups=[], resumed=resume, resume_source_sha256=hashlib.sha256((output / 'resume_source.py').read_bytes()).hexdigest() if resume else None, training_source_sha256=hashlib.sha256((output / 'training_source.py').read_bytes()).hexdigest(), training_config_sha256=hashlib.sha256((output / 'training.json').read_bytes()).hexdigest())
    (output / 'training_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(dict(candidate=selected['run'], validation=selected['validation']['macro_mse'])), flush=True)
