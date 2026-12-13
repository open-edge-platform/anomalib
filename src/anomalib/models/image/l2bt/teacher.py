# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Teacher feature extractor used by L2BT."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import functional

from anomalib.models.components.feature_extractors import TimmFeatureExtractor

if TYPE_CHECKING:
    from collections.abc import Sequence

_BACKBONE_DEPTHS = {
    "tiny": 12,
    "small": 12,
    "small_plus": 12,
    "base": 12,
    "large": 24,
    "giant": 40,
    "huge_plus": 32,
}


def _validate_encoder_name(encoder_name: str) -> None:
    """Reject backbone families outside the DINO models supported by L2BT."""
    if "dinov2" not in encoder_name and "dinov3" not in encoder_name:
        msg = f"L2BT supports DINOv2 and DINOv3 timm encoders, got {encoder_name!r}"
        raise ValueError(msg)


def _default_layers(encoder_name: str) -> tuple[int, int]:
    """Choose L2BT's middle and final transformer blocks for a supported DINO encoder."""
    _validate_encoder_name(encoder_name)

    depth = next(
        (depth for size, depth in _BACKBONE_DEPTHS.items() if f"_{size}_" in f"_{encoder_name}_"),
        None,
    )
    if depth is None:
        msg = f"Could not determine transformer depth for DINO encoder {encoder_name!r}"
        raise ValueError(msg)

    last_layer = depth - 1
    middle_layer = round(last_layer * 7 / 11)
    return middle_layer, last_layer


class FeatureExtractor(torch.nn.Module):
    """Frozen DINOv2 or DINOv3 teacher used to extract patch-level features."""

    def __init__(
        self,
        layers: Sequence[int] | None = None,
        encoder_name: str = "vit_base_patch14_reg4_dinov2",
    ) -> None:
        """Initialize the teacher feature extractor.

        Args:
            layers: Indices of exactly two transformer layers to extract. If
                ``None``, defaults to a middle and final layer based on the encoder depth.
                Must have length 2 because ``forward`` unpacks the result
                into ``(middle_patch, last_patch)``.
            encoder_name: Timm DINOv2 or DINOv3 backbone name.

        Raises:
            ValueError: If the encoder is unsupported or ``layers`` does not contain exactly 2 indices.
        """
        super().__init__()

        _validate_encoder_name(encoder_name)
        layers = _default_layers(encoder_name) if layers is None else layers
        if len(layers) != 2:
            msg = f"FeatureExtractor requires exactly 2 layer indices (middle, last), got {len(layers)}: {list(layers)}"
            raise ValueError(msg)

        self.layers = list(layers)
        # Patch tokens (prefix tokens removed) from the selected blocks, with the backbone's
        # final norm applied.
        self.fe = TimmFeatureExtractor(
            backbone=encoder_name,
            layers=[f"blocks.{i}" for i in self.layers],
            pre_trained=True,
            requires_grad=False,
            output_fmt="NLC",
            return_class_token=False,
            norm=True,
            dynamic_img_size=True,
        )

        self.patch_size = self.fe.patch_size
        self.embed_dim = self.fe.out_dims[0]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return intermediate patch features from the selected transformer layers.

        Args:
            x: Input image batch.

        Returns:
            Tuple containing the selected intermediate feature tensors.
        """
        height, width = x.shape[-2:]
        pad_height = (-height) % self.patch_size
        pad_width = (-width) % self.patch_size
        if pad_height or pad_width:
            x = functional.pad(x, (0, pad_width, 0, pad_height), mode="replicate")

        features = self.fe(x)
        return features[f"blocks.{self.layers[0]}"], features[f"blocks.{self.layers[1]}"]
