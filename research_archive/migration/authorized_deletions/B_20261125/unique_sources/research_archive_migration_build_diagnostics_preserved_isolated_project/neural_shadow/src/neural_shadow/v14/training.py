"""Only the accepted composite/quality/small recipe; each run has independent evidence."""
from pathlib import Path
import time
import json
import torch
from neural_shadow.common.io import read_json, write_json, sha256
from neural_shadow.common.project import resolve_project_path
from neural_shadow.common.provenance import current_source_hashes,snapshot_run_sources,current_environment
from neural_shadow.common.randomness import seed_everything
from .fusion_model import V14FusionHead
from .query_data import load_query_domain
from .query_sampling import draw_training_indices
from .losses import compute_domain_weights, compute_extra_weights, compute_fusion_loss
from .checkpoints import save_training_state, restore_training_state


def train_final_fusion(config, output, *, initial_checkpoint=None, query_manifest=None, root=None):
    cfg = read_json(config)
    if query_manifest is not None:cfg['query_manifest']=str(query_manifest)
    output = Path(output)
    initial = resolve_project_path(initial_checkpoint or cfg['initial_checkpoint'], root)
    if not initial.is_file():
        raise FileNotFoundError('Train the temporal bootstrap first: '+str(initial))
    output.mkdir(parents=True, exist_ok=True)
    registration = dict(stage='final_fusion', config_sha256=sha256(config),
                        initial_checkpoint_sha256=sha256(initial),
                        query_manifest_sha256=sha256(resolve_project_path(cfg['query_manifest'], root)),
                        sources=current_source_hashes(root), test_pixel_groups=[])
    regpath = output/'registration.json'
    if regpath.exists() and read_json(regpath) != registration:
        raise ValueError('Training implementation, recipe or inputs changed; use a new output')
    write_json(regpath, registration)
    snapshot_run_sources(output,root)
    write_json(output/'environment.json',current_environment(root))
    if (output/'receipt.json').exists():
        receipt = read_json(output/'receipt.json')
        if receipt['checkpoint']['sha256'] != sha256(output/'final.pt'):
            raise ValueError('Completed checkpoint changed')
        return receipt
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pools = {domain: load_query_domain(domain, cfg['query_manifest'], root=root) for domain in cfg['base_counts']}
    extra = load_query_domain('composite_motion', cfg['query_manifest'], root=root)
    weights, normalizers = compute_domain_weights(pools, cfg['base_counts'])
    extra_weights = compute_extra_weights(extra, normalizers)
    write_json(output/'normalizers.json', normalizers)
    seed_everything(cfg['seed'], deterministic=True)
    model = V14FusionHead(cfg['maximum_residual']).cuda()
    missing = model.load_state_dict(torch.load(initial, weights_only=True, map_location='cpu')['state'], strict=False)
    if missing.unexpected_keys or set(missing.missing_keys) != {'spatial_head.0.weight','spatial_head.0.bias','spatial_head.2.weight','spatial_head.2.bias'}:
        raise ValueError('Initialization must contain exactly the temporal bootstrap tensors')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg['updates'], eta_min=cfg['minimum_learning_rate'])
    generators = [torch.Generator().manual_seed(cfg['seed']+offset) for offset in (0,130000,140000)]
    step = 0; history = []
    if (output/'resume.pt').exists():
        saved = restore_training_state(output/'resume.pt', model=model, optimizer=optimizer,
            scheduler=scheduler, generators=generators, registration_sha256=sha256(regpath), stage='final_fusion')
        step, history = saved['step'], saved['history']
    start = time.monotonic(); accumulated = []
    for step in range(step+1, cfg['updates']+1):
        chosen, additional = draw_training_indices(pools, cfg['base_counts'], extra, cfg['extra_queries'], generators)
        batch = {k: torch.cat([pools[d][k][chosen[d]] for d in chosen]).cuda() for k in next(iter(pools.values()))}
        batch_weights = {k: torch.cat([weights[d][k][chosen[d]] for d in chosen]).cuda() for k in weights[next(iter(weights))]}
        additional_batch = {k: v[additional].cuda() for k,v in extra.items()}
        additional_weights = {k: v[additional].cuda() for k,v in extra_weights.items()}
        base, parts = compute_fusion_loss(model,batch,batch_weights,'quality',cfg['loss_weights'],cfg['static_quality_ratio'])
        more, _ = compute_fusion_loss(model,additional_batch,additional_weights,'quality',cfg['loss_weights'],cfg['static_quality_ratio'])
        loss = base+cfg['extra_loss_weight']*more
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        optimizer.zero_grad(set_to_none=True); loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
        if not torch.isfinite(norm):
            raise ValueError('Nonfinite training gradient')
        optimizer.step(); scheduler.step(); accumulated.append(float(loss.detach()))
        if step % cfg['checkpoints_every'] == 0 or step == cfg['updates']:
            row = dict(step=step, loss=sum(accumulated)/len(accumulated), seconds=time.monotonic()-start)
            history.append(row); accumulated=[]
            save_training_state(output/'resume.pt', model=model,optimizer=optimizer,scheduler=scheduler,
                generators=generators,step=step,registration_sha256=sha256(regpath),history=history,stage='final_fusion')
            write_json(output/'progress.json',dict(history=history))
            print(json.dumps(row),flush=True)
    torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    seed=cfg['seed'],step=cfg['updates'],size='small',maximum_residual=cfg['maximum_residual']),output/'final.pt')
    receipt = dict(completed=True,stage='final_fusion',updates=cfg['updates'],seed=cfg['seed'],
                   trainable_parameters=sum(p.numel() for p in model.parameters()),
                   checkpoint=dict(path=str(output/'final.pt'),sha256=sha256(output/'final.pt')),
                   registration_sha256=sha256(regpath),test_pixel_groups=[],model_promoted=False)
    write_json(output/'receipt.json',receipt)
    return receipt
