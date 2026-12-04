"""V3 spatial feature backbone; tensor names preserve checkpoint compatibility."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class V3SpatialBackbone(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        w = config['width']
        d = config['dilation']
        self.radius = 2 + d
        self.body = nn.Sequential(nn.Conv2d(12, w, 3), nn.ReLU(), nn.Conv2d(w, w, 3, dilation=d), nn.ReLU(), nn.Conv2d(w, 1, 3))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, spatial, aux, light):
        condition = light[:, :, None, None].expand(-1, -1, spatial.shape[2], spatial.shape[3])
        guide = torch.zeros_like(aux[:, 3:4])
        if self.config['cosine']:
            xy = spatial[:, 2:4]
            z = 1 - xy.abs().sum(1, keepdim=True)
            folded = (1 - xy.flip(1).abs()) * torch.where(xy >= 0, 1.0, -1.0)
            normal = F.normalize(torch.cat((torch.where(z < 0, folded, xy), z), 1), dim=1)
            guide = (normal * condition[:, :3]).sum(1, keepdim=True)
        distance = torch.log1p(aux[:, :1].clamp(min=0)) / float(np.log(17)) if self.config.get('blocker', False) else (aux[:, :1] / 4).clamp(0, 1)
        features = torch.cat((spatial, distance, aux[:, 1:3], guide, condition), 1)
        return torch.clamp(spatial[:, :1] + self.body(F.pad(features, (self.radius,) * 4, mode='replicate')), 0, 1)
