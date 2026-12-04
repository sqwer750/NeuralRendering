"""The 441-parameter temporal initialization head, trained with frozen V3 features."""
import torch
from torch import nn

class TemporalBootstrapHead(nn.Module):

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(17, 16), nn.ReLU(), nn.Linear(16, 9))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        with torch.no_grad():
            self.layers[-1].bias[0] = 4

    def forward(self, x, bases, active, reactive, classic):
        x = x.clone()
        history_ok = ~reactive
        x[..., 8:11] = torch.where(history_ok[..., None], x[..., 8:11], bases[..., [0, 2, 3]])
        x[..., 11:14] = torch.where(history_ok[..., None], x[..., 11:14], 0.0)
        x[..., 15] = torch.where(history_ok, x[..., 15], 1.0)
        logits = self.layers(torch.cat((x, reactive[..., None].float()), -1))
        allowed = torch.cat((torch.ones_like(bases[..., :4], dtype=torch.bool), history_ok[..., None].expand(*history_ok.shape, 4), reactive[..., None]), -1)
        weights = logits.masked_fill(~allowed, -10000.0).softmax(-1)
        prediction = (weights * torch.cat((bases, classic[..., None]), -1)).sum(-1).clamp(0, 1)
        return torch.where(active, prediction, bases[..., 0])
