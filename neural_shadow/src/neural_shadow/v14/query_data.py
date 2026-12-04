"""当前查询所有权以及来自审计捕获的序列原子构建。"""
import json
from pathlib import Path
import numpy as np
import torch
from neural_shadow.common.io import read_json, write_json, sha256
from neural_shadow.common.project import resolve_project_path
from neural_shadow.common.provenance import current_source_hashes
from .capture_data import read_capture_records, iter_capture_frames
from .feature_pipeline import prepare_native_inputs, build_fusion_features, make_held_inputs
from .query_sampling import sample_training_queries


DEFAULT_MANIFEST = 'neural_shadow/datasets/v14/queries/manifest.json'
SUPPLEMENTAL_DOMAIN = 'composite_motion'


def query_domain_entry(manifest, domain):
    entry = manifest['domains'].get(domain)
    if not entry or not entry['shards']:
        raise ValueError(f'Missing query shards for {domain}')
    if manifest.get('test_pixel_groups') or entry.get('test_pixel_groups'):
        raise ValueError('Training input contains sealed pixels')
    if (any(row['queries'] <= 0 for row in entry['shards'])
            or sum(row['queries'] for row in entry['shards']) != entry['queries']):
        raise ValueError(f'Invalid query population for {domain}')
    return entry


def load_query_domain(domain, manifest=DEFAULT_MANIFEST, *, root=None):
    manifest = resolve_project_path(manifest, root)
    entry = query_domain_entry(read_json(manifest), domain)
    parts = []
    for row in entry['shards']:
        path = resolve_project_path(row['path'], root)
        if sha256(path) != row['sha256']:
            raise ValueError('Query shard identity changed: '+str(path))
        part = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
        if len(part['target']) != row['queries']:
            raise ValueError('Query shard population changed')
        parts.append(part)
    data = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
    if len(data['target']) != entry['queries']:
        raise ValueError('Incomplete query domain')
    return data


def build_query_shards(capture_root, output, config, *, domain, seed, root=None,
                       sampling='consecutive', shared_rng=None, seed_mode='per_sequence'):
    """Build a consecutive domain; spatial anchors use their explicit paired recipe."""
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    capture_root, output = Path(capture_root), Path(output)
    if not read_json(capture_root/'audit.json')['passed']:raise ValueError('Capture audit failed')
    records = read_capture_records(capture_root, 'training')
    cfg = read_json(config)
    output.mkdir(parents=True, exist_ok=True)
    registration = dict(config_sha256=sha256(config), capture_manifest_sha256=sha256(capture_root/'manifest.json'),
                        sources=current_source_hashes(root), domain=domain, seed=seed,
                        sampling=sampling,seed_mode=seed_mode,test_pixel_groups=[])
    registration_path = output/'registration.json'
    if registration_path.exists() and read_json(registration_path) != registration:
        raise ValueError('Query construction lineage changed')
    write_json(registration_path, registration)
    shards = []
    global_rng = shared_rng if shared_rng is not None else np.random.default_rng(seed)
    for sid in sorted({r['scene']['id'] for r in records}):
        group = [r for r in records if r['scene']['id'] == sid]
        source_hashes = {p.relative_to(capture_root).as_posix(): sha256(p)
                         for r in group for p in sorted(r['directory'].iterdir()) if p.is_file()}
        lineage = dict(registration_sha256=sha256(registration_path), inputs=source_hashes)
        commit = output/f'g{sid}.json'
        path = output/f'g{sid}.pt'
        rng = np.random.default_rng(np.random.SeedSequence([seed, sid])) if seed_mode=='per_sequence' else global_rng
        rng_start = rng.bit_generator.state
        if commit.exists():
            saved = read_json(commit)
            if saved['lineage'] != lineage or sha256(path) != saved['sha256'] or saved['rng_start']!=rng_start:
                raise ValueError('Committed query shard changed')
            rng.bit_generator.state=saved['rng_end']
            shards.append(saved)
            continue
        previous = oldpacket = oldtarget = last = None
        parts = []; chain = 0
        with torch.no_grad():
            for ordinal,(record, frame) in enumerate(iter_capture_frames(group)):
                reset = last is None or record['frame'] != last['frame']+1 or record['cut']
                if reset:
                    previous = oldpacket = oldtarget = None; chain = 0
                current = prepare_native_inputs(frame)
                packet = build_fusion_features(current, previous, reset, cfg)
                chain += 1
                if (chain >= 3 if sampling=='consecutive' else ordinal%2==1):
                    paired=sampling=='consecutive'
                    held = build_fusion_features(make_held_inputs(current), current, False, cfg) if paired else packet
                    initial = build_fusion_features(current, None, True, cfg) if paired else packet
                    query, _, _ = sample_training_queries(frame, packet, rng, cfg['region_quotas'],
                                                          oldpacket if paired else None, oldtarget, held, initial)
                    query['has_temporal'] = torch.full((len(query['target']),),paired,dtype=torch.bool)
                    if not paired:query['valid'].zero_()
                    parts.append(query)
                previous, oldpacket, last = current, packet, record
                oldtarget = torch.from_numpy(frame['teacher_check'][:,:,0].copy()).cuda()
        if not parts:
            raise ValueError('A training sequence needs consecutive triples')
        pool = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        torch.save(pool, path.with_suffix('.pt.tmp'))
        path.with_suffix('.pt.tmp').replace(path)
        entry = dict(path=str(path), queries=len(pool['target']), sha256=sha256(path), lineage=lineage,
                     rng_start=rng_start,rng_end=rng.bit_generator.state)
        write_json(commit, entry); shards.append(entry)
        print(json.dumps(dict(domain=domain, sequence=sid, queries=entry['queries'])), flush=True)
    result = dict(queries=sum(r['queries'] for r in shards), shards=shards, test_pixel_groups=[])
    write_json(output/'domain.json', result)
    return result


def build_all_query_domains(recipe, output, *, capture_root=None, root=None):
    cfg=read_json(recipe);output=Path(output);domains={};streams={}
    for spec in cfg['domains']:
        stream_key=spec.get('shared_stream')
        stream=streams.setdefault(stream_key,np.random.default_rng(spec['seed'])) if stream_key else None
        capture=Path(capture_root)/Path(spec['capture']).name if capture_root else resolve_project_path(spec['capture'],root)
        entry=build_query_shards(capture,output/spec['name'],recipe,
            domain=spec['name'],seed=spec['seed'],root=root,sampling=spec.get('sampling','consecutive'),
            shared_rng=stream,seed_mode=spec['seed_mode'])
        for shard in entry['shards']:
            shard['path']=str(Path(shard['path']).resolve().relative_to(resolve_project_path('.',root))).replace('\\','/')
        domains[spec['name']]=entry
    manifest=dict(schema=1,domains=domains,test_pixel_groups=[])
    write_json(output/'manifest.json',manifest)
    return manifest
