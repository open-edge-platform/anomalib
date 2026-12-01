# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""UniADet multi-scale decoupled classification and segmentation head (paper Eq. 8)."""

import torch
from torch import nn
from torch.nn import functional

from .backbones import HierarchicalFeatures

TEMPERATURE = 0.07


def _anomaly_probability(tokens: torch.Tensor, prototypes: nn.Linear) -> torch.Tensor:
    weights = functional.normalize(prototypes.weight, dim=-1)
    logits = functional.normalize(tokens.to(dtype=weights.dtype), dim=-1) @ weights.T / TEMPERATURE
    return logits.softmax(dim=-1)[..., 1]


class MSDCSHead(nn.Module):
    """Separate normal/anomaly prototypes for image and patch tokens at every selected block.

    Tokens are scored by cosine similarity with the prototypes, divided by a 0.07 temperature. Parameter
    names match the authors' checkpoints, so their ``msdcs`` state dict loads directly.

    Args:
        feature_dim (int): Token dimension.
        num_layers (int): Number of selected transformer blocks.
    """

    def __init__(self, feature_dim: int, num_layers: int) -> None:
        super().__init__()
        self.class_prompts = nn.ModuleList(nn.Linear(feature_dim, 2, bias=False) for _ in range(num_layers))
        self.patch_prompts = nn.ModuleList(nn.Linear(feature_dim, 2, bias=False) for _ in range(num_layers))

    def forward(self, features: HierarchicalFeatures, grid_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Average anomaly probabilities over all selected blocks.

        Args:
            features (HierarchicalFeatures): Image and patch tokens.
            grid_size (int): Number of patches along each spatial dimension.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Image probabilities ``(B,)`` and patch
            probability maps ``(B, 1, G, G)``.
        """
        image_scores = torch.stack([
            _anomaly_probability(image, prototypes)
            for image, prototypes in zip(features.image_tokens, self.class_prompts, strict=True)
        ]).mean(dim=0)
        patch_scores = torch.stack([
            _anomaly_probability(patches, prototypes)
            for patches, prototypes in zip(features.patch_tokens, self.patch_prompts, strict=True)
        ]).mean(dim=0)
        return image_scores, patch_scores.reshape(-1, 1, grid_size, grid_size)
