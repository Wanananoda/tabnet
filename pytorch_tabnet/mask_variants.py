import math

import torch
from torch import nn
from torch.nn import functional as F

from .tab_model import TabNetClassifier


class LearnableAlpha(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor(math.log(math.expm1(0.5))))

    def forward(self, scores):
        return project(scores, self.raw)


def project(scores, raw):
    from entmax import entmax_bisect

    alpha = (1.0 + F.softplus(raw)).clamp_min(1.01)
    return entmax_bisect(scores, alpha=alpha, dim=-1, n_iter=25)


class InstanceAlphaAttention(nn.Module):
    def __init__(self, original, use_mlp):
        super().__init__()
        self.fc = original.fc
        self.bn = original.bn
        width = self.fc.in_features
        if use_mlp:
            self.alpha_net = nn.Sequential(nn.Linear(width, 16), nn.ReLU(), nn.Linear(16, 1))
            nn.init.xavier_uniform_(self.alpha_net[0].weight)
            nn.init.zeros_(self.alpha_net[0].bias)
            last = self.alpha_net[-1]
        else:
            self.alpha_net = last = nn.Linear(width, 1)
        nn.init.zeros_(last.weight)
        nn.init.constant_(last.bias, math.log(math.expm1(0.5)))

    def forward(self, priors, processed_feat):
        scores = self.bn(self.fc(processed_feat)) * priors
        return project(scores, self.alpha_net(processed_feat))


class MaskTabNetClassifier(TabNetClassifier):
    def _set_network(self):
        kind = self.mask_type
        if kind in ("sparsemax", "entmax"):
            super()._set_network()
            return

        kinds = {
            "softmax", "learnable_global_alpha", "per_step_alpha",
            "instance_linear_alpha", "instance_mlp_alpha",
        }
        if kind not in kinds:
            raise ValueError(f"Unknown mask: {kind}")

        # The upstream builder only knows its built-in masks.
        self.mask_type = "sparsemax"
        try:
            super()._set_network()
        finally:
            self.mask_type = kind

        steps = self.network.tabnet.encoder.att_transformers
        shared = LearnableAlpha().to(self.device) if kind == "learnable_global_alpha" else None
        # The new CPU parameters must not advance the upstream training RNG.
        with torch.random.fork_rng(devices=[]):
            for i, attention in enumerate(steps):
                if kind == "softmax":
                    attention.selector = nn.Softmax(dim=-1)
                elif kind == "learnable_global_alpha":
                    attention.selector = shared
                elif kind == "per_step_alpha":
                    attention.selector = LearnableAlpha().to(self.device)
                else:
                    steps[i] = InstanceAlphaAttention(
                        attention, use_mlp=(kind == "instance_mlp_alpha")
                    ).to(self.device)
