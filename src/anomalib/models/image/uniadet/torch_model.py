# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for UniADet zero- and few-shot anomaly detection."""

try:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    _HAS_HF_HUB = True
except ImportError:
    _HAS_HF_HUB = False

import torch
from torch import nn
from torch.nn import functional

from anomalib.data import InferenceBatch
from anomalib.models.components import DynamicBufferMixin
from anomalib.models.components.filters import GaussianBlur2d

from .backbones import BACKBONES, HierarchicalFeatures, UniADetBackbone
from .head import MSDCSHead

HEAD_REPO = "csgaobb/UniADet"
HEAD_REVISION = "88de3178cff5ab6f895f53d5934dac9f3f80b3b8"
HEAD_BACKBONE_NAMES = {"clip": "ViT-L-14@336px", "dinov2": "ViT-L-14-DINOv2Reg", "dinov3": "ViT-L-16-DINOv3"}
AUXILIARY_DATASETS = ("mvtec", "visa")


class UniADetModel(DynamicBufferMixin, nn.Module):
    """Frozen encoder, the authors' pretrained head and optional normal-patch memory.

    Scores follow the authors' released detector. Few-shot memory holds normal patches of
    one target category and is part of the state dict, so exported models need no reference images.

    Args:
        backbone (str): ``"clip"``, ``"dinov2"`` or ``"dinov3"``. Defaults to ``"dinov2"``.
        auxiliary_dataset (str): Dataset the authors trained the head on, ``"mvtec"`` or ``"visa"``.
            Defaults to ``"visa"``.
        pretrained (bool): Download encoder weights and the authors' head. Defaults to ``True``.

    Raises:
        ValueError: If the backbone or auxiliary dataset is unknown.
    """

    def __init__(self, backbone: str = "dinov2", auxiliary_dataset: str = "visa", pretrained: bool = True) -> None:
        super().__init__()
        if auxiliary_dataset not in AUXILIARY_DATASETS:
            msg = f"Unknown auxiliary dataset {auxiliary_dataset!r}; choose from {AUXILIARY_DATASETS}."
            raise ValueError(msg)
        self.backbone = UniADetBackbone(backbone, pretrained)
        num_layers = len(BACKBONES[backbone].layers)
        self.head = MSDCSHead(self.backbone.feature_dim, num_layers)
        self.head.requires_grad_(requires_grad=False)
        self.blur = GaussianBlur2d(sigma=4.0)
        self.memory_bank: torch.Tensor
        self.head_loaded: torch.Tensor
        self.register_buffer("memory_bank", torch.empty(num_layers, 0, self.backbone.feature_dim))
        self.register_buffer("head_loaded", torch.zeros((), dtype=torch.bool))
        if pretrained:
            self._load_pretrained_head(backbone, auxiliary_dataset)

    def _load_pretrained_head(self, backbone: str, auxiliary_dataset: str) -> None:
        if not _HAS_HF_HUB:
            msg = "UniADet requires 'huggingface_hub'. Install it using: pip install anomalib[huggingface]"
            raise ImportError(msg)
        name = f"{HEAD_BACKBONE_NAMES[backbone]}_imagesize{self.backbone.image_size}"
        filename = f"train_on_{auxiliary_dataset}_zs_{name}_1015/epoch_15.pth"
        try:
            path = hf_hub_download(repo_id=HEAD_REPO, filename=filename, revision=HEAD_REVISION)
        except GatedRepoError as error:
            msg = f"Request access at https://huggingface.co/{HEAD_REPO}, then authenticate with `hf auth login`."
            raise PermissionError(msg) from error
        self.head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["msdcs"])
        self.head_loaded.fill_(value=True)

    @torch.no_grad()
    def set_reference_images(self, images: torch.Tensor) -> None:
        """Replace the few-shot memory with patches of normal reference images.

        Args:
            images (torch.Tensor): Preprocessed normal images ``(K, 3, H, W)``.

        Raises:
            ValueError: If no reference images are provided.
        """
        if images.ndim != 4 or images.shape[0] == 0:
            msg = "At least one reference image is required in a (K, 3, H, W) tensor."
            raise ValueError(msg)
        features = self.backbone(images)
        # Lightning hooks may run in inference mode, but checkpoint restoration later writes into this buffer.
        with torch.inference_mode(mode=False):
            self.memory_bank = torch.stack([
                functional.normalize(patches.flatten(0, 1), dim=-1) for patches in features.patch_tokens
            ])

    def _reference_distances(self, features: HierarchicalFeatures) -> torch.Tensor:
        distances = [
            1 - (functional.normalize(patches, dim=-1) @ memory.T).amax(dim=-1)
            for patches, memory in zip(features.patch_tokens, self.memory_bank, strict=True)
        ]
        grid_size = self.backbone.grid_size
        return torch.stack(distances).mean(dim=0).reshape(-1, 1, grid_size, grid_size)

    def forward(self, images: torch.Tensor) -> InferenceBatch:
        """Predict image scores and anomaly maps.

        Args:
            images (torch.Tensor): Normalized images ``(B, 3, H, W)`` at the encoder resolution.

        Returns:
            InferenceBatch: Image scores ``(B,)`` and anomaly maps ``(B, 1, H, W)``.

        Raises:
            RuntimeError: If no head has been loaded.
        """
        if not torch.compiler.is_compiling() and not self.head_loaded:
            msg = "UniADet needs the authors' head. Use pretrained=True or load a UniADet checkpoint."
            raise RuntimeError(msg)
        features = self.backbone(images)
        image_scores, patch_scores = self.head(features, self.backbone.grid_size)
        is_few_shot = self.memory_bank.shape[1] > 0

        # Sigmoid calibrations, fusion weights and 256-pixel score pooling follow the released detector.
        size = (self.backbone.image_size,) * 2
        anomaly_map = functional.interpolate(patch_scores, size=size, mode="bilinear", align_corners=False)
        anomaly_map = torch.sigmoid(15 * (anomaly_map - 0.4))
        if is_few_shot:
            distances = functional.interpolate(
                self._reference_distances(features),
                size=size,
                mode="bilinear",
                align_corners=False,
            )
            anomaly_map = 0.2 * anomaly_map + 0.8 * torch.sigmoid(15 * (self.blur(distances) - 0.3))
        anomaly_map = self.blur(anomaly_map)
        score_map = functional.interpolate(anomaly_map, size=(256, 256), mode="bilinear", align_corners=False)
        peak_weight = 0.5 if is_few_shot else 0.1
        pred_score = (1 - peak_weight) * image_scores + peak_weight * score_map.flatten(1).amax(dim=1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)
