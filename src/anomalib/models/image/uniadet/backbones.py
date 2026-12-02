# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Frozen timm vision encoders for UniADet."""

from typing import NamedTuple

import timm
import torch
from torch import nn
from torch.nn import functional


class BackboneSpec(NamedTuple):
    """Encoder name, input resolution, patch size, feature dimension, and one-based head blocks."""

    name: str
    image_size: int
    patch_size: int
    feature_dim: int
    layers: tuple[int, ...] = (12, 15, 18, 21, 24)


BACKBONES = {
    "clip": BackboneSpec("vit_large_patch14_clip_quickgelu_336.openai", 518, 14, 768),
    "dinov2": BackboneSpec("vit_large_patch14_reg4_dinov2.lvd142m", 518, 14, 1024),
    "dinov3": BackboneSpec("vit_large_patch16_dinov3.lvd1689m", 512, 16, 1024),
}


class HierarchicalFeatures(NamedTuple):
    """Image and patch tokens, ordered by increasing transformer block index."""

    image_tokens: list[torch.Tensor]
    patch_tokens: list[torch.Tensor]


class UniADetBackbone(nn.Module):
    """Extract frozen hierarchical features from a pretrained vision transformer.

    Features follow the authors' released detector: CLIP intermediates are normalized and
    projected into its 768-dimensional embedding space, while DINO intermediates stay raw.
    Register tokens are excluded from the patch grid. The spatial resolution is fixed;
    batch size is dynamic.

    Args:
        backbone (str): One of ``"clip"``, ``"dinov2"`` or ``"dinov3"``. Defaults to ``"dinov2"``.
        pretrained (bool): Download pretrained encoder weights. Defaults to ``True``.

    Raises:
        ValueError: If the backbone is unknown.
    """

    def __init__(self, backbone: str = "dinov2", pretrained: bool = True) -> None:
        super().__init__()
        if backbone not in BACKBONES:
            msg = f"Unknown UniADet backbone {backbone!r}; choose from {tuple(BACKBONES)}."
            raise ValueError(msg)
        spec = BACKBONES[backbone]
        self.image_size = spec.image_size
        self.feature_dim = spec.feature_dim
        self.grid_size = spec.image_size // spec.patch_size
        self.indices = [layer - 1 for layer in spec.layers]
        self.is_clip = backbone == "clip"
        self.encoder = timm.create_model(
            spec.name,
            pretrained=pretrained,
            img_size=336 if self.is_clip else self.image_size,
            dynamic_img_size=False,
            global_pool="token",
        )
        if self.is_clip:
            self._resize_clip_positions()
        elif backbone == "dinov3":
            # The released checkpoints store these periods rounded to bfloat16.
            self.encoder.rope.periods.copy_(self.encoder.rope.periods.bfloat16().float())
            self.encoder.rope.pos_embed_cached = None
        self.encoder.requires_grad_(requires_grad=False)
        self.encoder.eval()

    def _resize_clip_positions(self) -> None:
        """Interpolate CLIP's native position grid as the released detector does, including its 0.1 offset."""
        positions = self.encoder.pos_embed.detach()
        old_grid = self.encoder.patch_embed.grid_size[0]
        self.encoder.patch_embed.set_input_size(img_size=self.image_size)
        if old_grid != self.grid_size:
            patches = positions[:, 1:].reshape(1, old_grid, old_grid, -1).permute(0, 3, 1, 2)
            patches = functional.interpolate(
                patches,
                scale_factor=(self.grid_size + 0.1) / old_grid,
                mode="bicubic",
                align_corners=False,
                antialias=False,
            )
            patches = patches.flatten(2).transpose(1, 2)
            self.encoder.pos_embed = nn.Parameter(torch.cat((positions[:, :1], patches), dim=1), requires_grad=False)

    def train(self, mode: bool = True) -> "UniADetBackbone":
        """Keep the frozen encoder in evaluation mode.

        Args:
            mode (bool): Requested training mode (ignored).

        Returns:
            UniADetBackbone: This encoder in evaluation mode.
        """
        del mode
        super().train(mode=False)
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> HierarchicalFeatures:
        """Extract class tokens and patch tokens from the selected blocks.

        Args:
            images (torch.Tensor): Normalized images of shape ``(B, 3, H, W)``.

        Returns:
            HierarchicalFeatures: Image tokens ``(B, D)`` and patch tokens ``(B, N, D)`` per block.
        """
        intermediates = self.encoder.forward_intermediates(
            images.to(dtype=self.encoder.patch_embed.proj.weight.dtype),
            indices=self.indices,
            return_prefix_tokens=True,
            norm=self.is_clip,
            output_fmt="NLC",
            intermediates_only=True,
        )
        image_tokens, patch_tokens = [], []
        for patches, prefixes in intermediates:
            if self.is_clip:
                image_tokens.append(self.encoder.head(prefixes[:, 0]))
                patch_tokens.append(self.encoder.head(patches))
            else:
                image_tokens.append(prefixes[:, 0])
                patch_tokens.append(patches)
        return HierarchicalFeatures(image_tokens, patch_tokens)
