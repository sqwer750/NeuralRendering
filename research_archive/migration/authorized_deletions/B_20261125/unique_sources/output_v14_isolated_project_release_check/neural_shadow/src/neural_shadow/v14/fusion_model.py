"""Accepted 602-parameter small head: temporal mixture plus bounded spatial residual.

The V3 CNN is an independent frozen feature producer, not part of these 602 parameters.
"""
import torch
from torch import nn
from .bootstrap_model import TemporalBootstrapHead

class V14FusionHead(TemporalBootstrapHead):
    def __init__(self, maximum_residual=0.1):
        super().__init__()
        self.maximum_residual = maximum_residual
        self.spatial_head = nn.Sequential(nn.Linear(8,16), nn.ReLU(), nn.Linear(16,1))
        nn.init.zeros_(self.spatial_head[-1].weight)
        nn.init.zeros_(self.spatial_head[-1].bias)

    def correction(self, features):
        return self.maximum_residual*self.spatial_head(features[...,:8]).squeeze(-1).tanh()

    def forward(self, x, bases, active, reactive, classic):
        learned = super().forward(x[...,:16], bases, active, reactive, classic)
        learned = (learned+self.correction(x)).clamp(0,1)
        local = active & reactive & (x[...,16] > 0.5)
        result = torch.where(local, 0.75*classic+0.25*learned, learned)
        return torch.where(active, result, bases[...,0])
