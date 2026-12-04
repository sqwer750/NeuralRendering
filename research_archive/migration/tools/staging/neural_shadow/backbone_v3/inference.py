"""Load frozen V3 and reproduce its capture precision explicitly."""
import types
import numpy as np
import torch
import torch.nn.functional as F
from .model import V3SpatialBackbone
from .resolve import resolve_native_shadow
from neural_shadow.v14.capture_data import array_to_tensor
from neural_shadow.common.project import resolve_project_path

BASELINE=resolve_project_path("neural_shadow/models/v3_backbone/selected.pt")

def load_v3_backbone(path=BASELINE, device='cpu', half_hidden=False):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if config['width'] != 4 or config['dilation'] != 2 or config['cosine'] or config.get('blocker', False):
        raise ValueError('Frozen v3 architecture/input contract changed')
    model = V3SpatialBackbone(config)
    model.load_state_dict(checkpoint['state'])
    model.to(device)
    if half_hidden:

        def forward_compute(self, spatial, aux, light):
            distance = (aux[:, :1] / 4).clamp(0, 1)
            features = torch.cat((spatial, distance, aux[:, 1:3], torch.zeros_like(aux[:, 3:4])), 1)
            entry = self.body[0]
            collapsed = entry.weight[:, 8:12].sum(dim=(2, 3))
            hidden = F.conv2d(F.pad(features, (self.radius,) * 4, mode='replicate'), entry.weight[:, :8], None)
            hidden = hidden + (entry.bias[None] + F.linear(light, collapsed))[:, :, None, None]
            hidden = self.body[1](hidden)
            hidden = self.body[2](hidden)
            hidden = self.body[3](hidden)
            return (spatial[:, :1] + self.body[4](hidden)).clamp(0, 1)
        model.forward = types.MethodType(forward_compute, model)

        def store_half(module, args, output):
            rounded = output.to(torch.float16)
            down = torch.nextafter(rounded, torch.zeros_like(rounded))
            stored = torch.where(rounded.float() > output, down, rounded).float()
            return output + (stored - output).detach()
        for k in [1, 3]:
            model.body[k].register_forward_hook(store_half)
    return model


def predict_v3_native(model, frame, device='cuda'):
    s = array_to_tensor(frame['low_spatial'], device)
    a = array_to_tensor(frame['low_auxiliary'], device)
    l = torch.from_numpy(frame['light']).to(device)
    low = model(s[None], a[None], l[None])[0]
    ns = array_to_tensor(frame['native_spatial'], device)
    na = torch.zeros_like(ns)
    na[3] = array_to_tensor(frame['mask'], device)[0]
    weights = array_to_tensor(frame['resolve_weights'], device)
    return resolve_native_shadow(low, s, a, ns, na, weights)[0]
