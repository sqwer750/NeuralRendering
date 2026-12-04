"""Rebuild the temporal initialization head from frozen-V3-derived queries."""
from pathlib import Path
import json
import torch
from neural_shadow.common.io import read_json, write_json, sha256
from neural_shadow.common.provenance import current_source_hashes,snapshot_run_sources,current_environment
from neural_shadow.common.randomness import seed_everything
from .bootstrap_model import TemporalBootstrapHead
from .losses import compute_bootstrap_weights,compute_bootstrap_loss
from .checkpoints import save_training_state,restore_training_state


def train_temporal_bootstrap(config, dataset, output, *, root=None):
    cfg = read_json(config); dataset = Path(dataset); output = Path(output)
    manifest = read_json(dataset/'manifest.json')
    if manifest.get('test_pixel_groups') or manifest['queries'] != cfg['training_queries']:
        raise ValueError('Bootstrap training population differs from the registered recipe')
    if sha256(dataset/'pool.pt') != manifest['sha256']:
        raise ValueError('Bootstrap query identity changed')
    pool = torch.load(dataset/'pool.pt',weights_only=True,map_location='cpu',mmap=True)
    if pool['x'].shape[-1] != 16 or len(pool['target']) != cfg['training_queries']:
        raise ValueError('Bootstrap requires its 16-feature contract')
    output.mkdir(parents=True,exist_ok=True)
    registration = dict(stage='temporal_bootstrap',config_sha256=sha256(config),
        inputs_sha256=sha256(dataset/'manifest.json'),sources=current_source_hashes(root),test_pixel_groups=[])
    regpath=output/'registration.json'
    if regpath.exists() and read_json(regpath)!=registration:
        raise ValueError('Bootstrap recipe or implementation changed')
    write_json(regpath,registration)
    snapshot_run_sources(output,root)
    write_json(output/'environment.json',current_environment(root))
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    weights,normalizers=compute_bootstrap_weights(pool)
    write_json(output/'normalizers.json',normalizers)
    seed_everything(cfg['seed'],deterministic=True)
    model=TemporalBootstrapHead().cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['epochs'],eta_min=cfg['minimum_learning_rate'])
    pool={k:v.cuda() for k,v in pool.items()};weights={k:v.cuda() for k,v in weights.items()}
    start=0;history=[]
    if (output/'resume.pt').exists():
        saved=restore_training_state(output/'resume.pt',model=model,optimizer=optimizer,scheduler=scheduler,
            generators=[],registration_sha256=sha256(regpath),stage='temporal_bootstrap')
        start,history=saved['step'],saved['history']
    for epoch in range(start+1,cfg['epochs']+1):
        generator=torch.Generator(device='cuda').manual_seed(cfg['seed']+epoch)
        order=torch.randperm(len(pool['target']),device='cuda',generator=generator);losses=[]
        for selected in order.split(cfg['batch_size']):
            loss,_=compute_bootstrap_loss(model,pool,weights,selected,cfg['loss_weights'])
            if not torch.isfinite(loss):raise ValueError('Nonfinite bootstrap loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
            if not torch.isfinite(norm):raise ValueError('Nonfinite bootstrap gradient')
            optimizer.step();losses.append(float(loss.detach()))
        scheduler.step();row=dict(epoch=epoch,loss=sum(losses)/len(losses));history.append(row)
        save_training_state(output/'resume.pt',model=model,optimizer=optimizer,scheduler=scheduler,
            generators=[],step=epoch,registration_sha256=sha256(regpath),history=history,stage='temporal_bootstrap')
        print(json.dumps(row),flush=True)
    torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},epoch=cfg['epochs'],seed=cfg['seed']),output/'final.pt')
    receipt=dict(completed=True,epochs=cfg['epochs'],trainable_parameters=441,
        checkpoint=dict(path=str(output/'final.pt'),sha256=sha256(output/'final.pt')),
        registration_sha256=sha256(regpath),test_pixel_groups=[],model_promoted=False)
    write_json(output/'receipt.json',receipt)
    return receipt
