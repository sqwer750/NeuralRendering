"""Load the selected head without importing training or historical experiments."""
import torch
from .fusion_model import V14FusionHead
from .feature_pipeline import prepare_native_inputs, build_fusion_features, predict_shadow_frame
from neural_shadow.common.io import read_json, sha256
from neural_shadow.common.project import resolve_project_path


def load_selected_model(checkpoint=None, *, device='cpu', root=None):
    manifest = read_json(resolve_project_path('neural_shadow/models/v14_small/manifest.json', root))
    path = resolve_project_path(checkpoint or manifest['checkpoint']['path'], root)
    if checkpoint is None and sha256(path) != manifest['checkpoint']['sha256']:
        raise ValueError('Selected V14 checkpoint identity changed')
    saved = torch.load(path, weights_only=True, map_location='cpu')
    model = V14FusionHead(saved.get('maximum_residual', 0.1))
    model.load_state_dict(saved['state'], strict=True)
    return model.to(device).eval()


def predict_sequence(model, frames, config, resets=(), *, device='cuda'):
    previous = None
    for index, frame in enumerate(frames):
        current = prepare_native_inputs(frame, device)
        packet = build_fusion_features(current, previous, index in resets, config)
        with torch.no_grad():
            yield predict_shadow_frame(model, packet), packet
        previous = current
