"""Training state is tied to current code, inputs, recipe and all random streams."""
import os
from pathlib import Path
import torch


def save_training_state(path, *, model, optimizer, scheduler, generators, step,
                        registration_sha256, history, stage):
    path = Path(path)
    state = dict(state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                 optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 generators=[g.get_state() for g in generators], step=step,
                 registration_sha256=registration_sha256, history=history, stage=stage,
                 cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def restore_training_state(path, *, model, optimizer, scheduler, generators,
                           registration_sha256, stage):
    saved = torch.load(path, weights_only=True, map_location='cpu')
    if saved['registration_sha256'] != registration_sha256 or saved['stage'] != stage:
        raise ValueError('Training state belongs to different code, inputs or recipe')
    if len(saved['generators']) != len(generators):
        raise ValueError('Training state is missing paired random streams')
    model.load_state_dict(saved['state'])
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    for generator, state in zip(generators, saved['generators']):
        generator.set_state(state)
    torch.set_rng_state(saved['cpu_rng'])
    torch.cuda.set_rng_state_all(saved['cuda_rng'])
    return saved
