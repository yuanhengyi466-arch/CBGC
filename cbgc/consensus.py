from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CBGCConfig:
    """Inference-time CBGC arbitration parameters."""

    base_weight: float = 0.5
    bias: float = 0.0
    repair_scale: float = 0.0


def _primary_logits(outputs: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    return outputs["mask"] if isinstance(outputs, dict) else outputs


def _foreground_prob(logits: torch.Tensor, num_classes: int) -> torch.Tensor:
    if num_classes == 1:
        return torch.sigmoid(logits)
    return 1.0 - torch.softmax(logits, dim=1)[:, 0:1]


def _gradient_map(prob: torch.Tensor) -> torch.Tensor:
    gx = torch.abs(prob[:, :, :, 1:] - prob[:, :, :, :-1])
    gy = torch.abs(prob[:, :, 1:, :] - prob[:, :, :-1, :])
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    return torch.clamp(gx + gy, 0.0, 1.0)


class CounterfactualBoundaryGeometryConsensus(nn.Module):
    """Inference module that combines an AFBT mask expert and an SDF expert."""

    def __init__(self, afbt_expert: nn.Module, sdf_expert: nn.Module, num_classes: int = 1, config: CBGCConfig | None = None):
        super().__init__()
        self.afbt_expert = afbt_expert
        self.sdf_expert = sdf_expert
        self.num_classes = num_classes
        self.config = config or CBGCConfig()

    def consensus_logits(self, afbt_logits: torch.Tensor, sdf_logits: torch.Tensor) -> torch.Tensor:
        pa = _foreground_prob(afbt_logits, self.num_classes)
        ps = _foreground_prob(sdf_logits, self.num_classes)
        entropy = -(pa * torch.log(pa + 1e-6) + (1.0 - pa) * torch.log(1.0 - pa + 1e-6)) / 0.69314718056
        boundary = _gradient_map(pa)
        disagreement = torch.abs(pa - ps)
        sdf_conf_advantage = torch.abs(ps - 0.5) - torch.abs(pa - 0.5)

        band_logit = 5.0 * (entropy - 0.45) + 7.0 * (boundary - 0.06) + 3.0 * sdf_conf_advantage
        band = torch.sigmoid(band_logit) * torch.clamp(1.0 - 1.8 * torch.clamp(disagreement - 0.25, min=0.0), 0.0, 1.0)

        cfg = self.config
        logits = (1.0 - cfg.base_weight) * afbt_logits + cfg.base_weight * sdf_logits
        logits = logits + cfg.bias
        logits = logits + cfg.repair_scale * band * (sdf_logits - afbt_logits)
        return logits

    def forward(self, x: torch.Tensor, return_experts: bool = False):
        afbt_outputs = self.afbt_expert(x)
        sdf_outputs = self.sdf_expert(x)
        afbt_logits = _primary_logits(afbt_outputs)
        sdf_logits = _primary_logits(sdf_outputs)
        logits = self.consensus_logits(afbt_logits, sdf_logits)
        if return_experts:
            return {
                "mask": logits,
                "afbt": afbt_outputs,
                "sdf": sdf_outputs,
            }
        return logits
