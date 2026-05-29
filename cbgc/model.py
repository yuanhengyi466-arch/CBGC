from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class AFBTWrapper(nn.Module):
    """Adaptive frequency-boundary-topology mask expert.

    The wrapper can be placed around any segmentation backbone that returns
    logits with shape ``[B, C, H, W]``. Its forward pass returns a dictionary;
    the refined segmentation logits are stored under ``"mask"``.
    """

    def __init__(self, base: nn.Module, num_classes: int):
        super().__init__()
        self.base = base
        self.num_classes = num_classes

        haar = torch.tensor(
            [
                [[0.5, 0.5], [0.5, 0.5]],
                [[-0.5, -0.5], [0.5, 0.5]],
                [[-0.5, 0.5], [-0.5, 0.5]],
                [[0.5, -0.5], [-0.5, 0.5]],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("haar", haar[:, None])

        self.gate = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(24, 24, kernel_size=3, padding=1, groups=3),
            nn.Conv2d(24, 3, kernel_size=1),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(11, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32),
            nn.Conv2d(32, 16, kernel_size=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(16, self.num_classes + 1, kernel_size=1),
        )

    def haar_bands(self, gray: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bands = F.conv2d(gray, self.haar, stride=2)
        bands = F.interpolate(bands, size=gray.shape[-2:], mode="bilinear", align_corners=False)
        low = bands[:, 0:1]
        high = torch.sqrt(torch.clamp((bands[:, 1:] ** 2).sum(dim=1, keepdim=True), min=1e-8))
        high = high / (high.amax(dim=(2, 3), keepdim=True) + 1e-6)
        return low, high

    @staticmethod
    def gradient_map(prob: torch.Tensor) -> torch.Tensor:
        gx = torch.abs(prob[:, :, :, 1:] - prob[:, :, :, :-1])
        gy = torch.abs(prob[:, :, 1:, :] - prob[:, :, :-1, :])
        gx = F.pad(gx, (0, 1, 0, 0))
        gy = F.pad(gy, (0, 0, 0, 1))
        return torch.clamp(gx + gy, 0.0, 1.0)

    def foreground_prob(self, logits: torch.Tensor) -> torch.Tensor:
        if self.num_classes == 1:
            return torch.sigmoid(logits)
        return 1.0 - torch.softmax(logits, dim=1)[:, 0:1]

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        coarse = self.base(x)
        prob = self.foreground_prob(coarse)
        gray = x[:, :1]
        low, high = self.haar_bands(gray)

        entropy = -(prob * torch.log(prob + 1e-6) + (1.0 - prob) * torch.log(1.0 - prob + 1e-6))
        entropy = entropy / 0.69314718056
        grad = self.gradient_map(prob)
        local_mean = F.avg_pool2d(gray, kernel_size=15, stride=1, padding=7)
        ambiguity = torch.exp(-8.0 * torch.abs(gray - local_mean))

        gate_logits = self.gate(torch.cat([gray, prob, entropy, low, high, grad], dim=1))
        gates = torch.softmax(gate_logits, dim=1)
        low_gate, high_gate, uncertain_gate = gates[:, 0:1], gates[:, 1:2], gates[:, 2:3]
        freq_context = low_gate * low + high_gate * high

        refine_in = torch.cat(
            [gray, prob, low, high, entropy, grad, ambiguity, freq_context, low_gate, high_gate, uncertain_gate],
            dim=1,
        )
        refine_out = self.refine(refine_in)
        delta = refine_out[:, : self.num_classes]
        boundary = refine_out[:, self.num_classes : self.num_classes + 1]
        focus = torch.clamp(0.35 + 0.85 * uncertain_gate + 0.65 * high_gate + 0.45 * grad, 0.0, 2.0)

        return {
            "mask": coarse + delta * focus,
            "boundary": boundary,
            "coarse": coarse,
            "gates": gates,
            "gate_logits": gate_logits,
            "high": high,
            "entropy": entropy,
        }


class AFBTSDFWrapper(AFBTWrapper):
    """SDF geometry expert using the same AFBT evidence stream."""

    def __init__(self, base: nn.Module, num_classes: int):
        super().__init__(base, num_classes)
        self.refine = nn.Sequential(
            nn.Conv2d(12, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32),
            nn.Conv2d(32, 16, kernel_size=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(16, self.num_classes + 2, kernel_size=1),
        )

    @staticmethod
    def sdf_to_logit(sdf: torch.Tensor) -> torch.Tensor:
        return torch.clamp(sdf * 8.0, -8.0, 8.0)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        coarse = self.base(x)
        prob = self.foreground_prob(coarse)
        gray = x[:, :1]
        low, high = self.haar_bands(gray)

        entropy = -(prob * torch.log(prob + 1e-6) + (1.0 - prob) * torch.log(1.0 - prob + 1e-6))
        entropy = entropy / 0.69314718056
        grad = self.gradient_map(prob)
        local_mean = F.avg_pool2d(gray, kernel_size=15, stride=1, padding=7)
        ambiguity = torch.exp(-8.0 * torch.abs(gray - local_mean))

        gate_logits = self.gate(torch.cat([gray, prob, entropy, low, high, grad], dim=1))
        gates = torch.softmax(gate_logits, dim=1)
        low_gate, high_gate, uncertain_gate = gates[:, 0:1], gates[:, 1:2], gates[:, 2:3]
        freq_context = low_gate * low + high_gate * high
        coarse_sdf = torch.tanh((prob - 0.5) * 4.0)

        refine_in = torch.cat(
            [
                gray,
                prob,
                low,
                high,
                entropy,
                grad,
                ambiguity,
                freq_context,
                low_gate,
                high_gate,
                uncertain_gate,
                coarse_sdf,
            ],
            dim=1,
        )
        refine_out = self.refine(refine_in)
        sdf_delta = refine_out[:, :1]
        boundary = refine_out[:, 1:2]
        mask_delta = refine_out[:, 2:]
        sdf = torch.tanh(coarse_sdf + 0.6 * sdf_delta)
        focus = torch.clamp(0.30 + 0.75 * uncertain_gate + 0.55 * high_gate + 0.35 * grad, 0.0, 1.8)

        mask = coarse + focus * mask_delta
        if self.num_classes == 1:
            mask = mask + 0.35 * self.sdf_to_logit(sdf)
        else:
            geom = 0.18 * self.sdf_to_logit(sdf)
            mask = mask.clone()
            mask[:, 0:1] = mask[:, 0:1] - geom
            mask[:, 1:] = mask[:, 1:] + geom / max(self.num_classes - 1, 1)

        return {
            "mask": mask,
            "boundary": boundary,
            "coarse": coarse,
            "gates": gates,
            "gate_logits": gate_logits,
            "high": high,
            "entropy": entropy,
            "sdf": sdf,
        }


def _make_unetpp_backbone(
    num_classes: int,
    encoder_name: str = "efficientnet-b0",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
) -> nn.Module:
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "segmentation-models-pytorch is required for the default Unet++ backbone. "
            "Install it or pass a custom backbone to AFBTWrapper/AFBTSDFWrapper."
        ) from exc

    return smp.UnetPlusPlus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
        activation=None,
    )


def create_expert(
    num_classes: int = 1,
    expert: Literal["afbt", "sdf", "baseline"] = "afbt",
    encoder_name: str = "efficientnet-b0",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
) -> nn.Module:
    """Create a default Unet++-based expert.

    For custom backbones, instantiate ``AFBTWrapper(backbone, num_classes)`` or
    ``AFBTSDFWrapper(backbone, num_classes)`` directly.
    """

    base = _make_unetpp_backbone(num_classes, encoder_name, encoder_weights, in_channels)
    if expert == "afbt":
        return AFBTWrapper(base, num_classes)
    if expert == "sdf":
        return AFBTSDFWrapper(base, num_classes)
    if expert == "baseline":
        return base
    raise ValueError(f"Unknown expert: {expert}")


def create_cbgc_models(
    num_classes: int = 1,
    encoder_name: str = "efficientnet-b0",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
) -> tuple[nn.Module, nn.Module]:
    """Create the AFBT mask expert and SDF geometry expert."""

    return (
        create_expert(num_classes, "afbt", encoder_name, encoder_weights, in_channels),
        create_expert(num_classes, "sdf", encoder_name, encoder_weights, in_channels),
    )
