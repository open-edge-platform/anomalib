# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the L2BT torch model."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from anomalib.models.image.l2bt import teacher as l2bt_teacher
from anomalib.models.image.l2bt import torch_model as l2bt_torch_model
from anomalib.models.image.l2bt.anomaly_map import L2BTAnomalyMapGenerator
from anomalib.models.image.l2bt.lightning_model import L2BT
from anomalib.models.image.l2bt.teacher import FeatureExtractor, _default_layers
from anomalib.models.image.l2bt.torch_model import L2BTModel


class DummyTeacher(nn.Module):
    """Mock teacher to avoid loading the heavy backbone."""

    def __init__(self, layers: list[int] | tuple[int, int] | None, encoder_name: str) -> None:
        """Initialize the dummy teacher."""
        super().__init__()
        self.layers = list(layers) if layers is not None else list(_default_layers(encoder_name))
        self.encoder_name = encoder_name
        self.embed_dim = 64
        self.patch_size = 14

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mock teacher features."""
        batch_size = x.shape[0]
        n_patches = ((x.shape[-2] + self.patch_size - 1) // self.patch_size) * (
            (x.shape[-1] + self.patch_size - 1) // self.patch_size
        )
        middle_patch = torch.randn(batch_size, n_patches, self.embed_dim, device=x.device, dtype=x.dtype)
        last_patch = torch.randn(batch_size, n_patches, self.embed_dim, device=x.device, dtype=x.dtype)
        return middle_patch, last_patch


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> L2BTModel:
    """Create an L2BT model with a lightweight dummy teacher."""
    monkeypatch.setattr(l2bt_torch_model, "FeatureExtractor", DummyTeacher)
    return L2BTModel()


def test_training_forward(model: L2BTModel) -> None:
    """Check that training forward returns the expected loss keys."""
    model.train()
    images = torch.randn(2, 3, 224, 224)

    output = model(images)

    assert isinstance(output, dict)
    assert "loss" in output
    assert "loss_middle" in output
    assert "loss_last" in output


def test_inference_forward(model: L2BTModel) -> None:
    """Check that inference forward returns anomaly outputs."""
    model.eval()
    images = torch.randn(2, 3, 224, 224)

    output = model(images)

    assert hasattr(output, "anomaly_map")
    assert hasattr(output, "pred_score")


def test_anomaly_map_shape(model: L2BTModel) -> None:
    """Check that anomaly map and score have the expected shapes."""
    model.eval()
    images = torch.randn(1, 3, 224, 224)

    output = model(images)

    assert output.anomaly_map.shape == (1, 1, 224, 224)
    assert output.pred_score.shape == (1,)


def test_inference_supports_resolution_not_divisible_by_patch_size(model: L2BTModel) -> None:
    """Return original-size maps when the image needs patch-grid padding."""
    model.eval()
    output = model(torch.randn(1, 3, 1036, 1036))

    assert output.anomaly_map.shape == (1, 1, 1036, 1036)


def test_anomaly_map_aligns_with_patch_padded_input() -> None:
    """Crop the padded patch grid instead of squeezing it onto the unpadded image."""
    generator = L2BTAnomalyMapGenerator(patch_size=14, blur_repeats_l=0, blur_repeats_u=0)
    features = [torch.randn(1, 4, 8) for _ in range(4)]

    padded_map, _ = generator(*features, output_size=(28, 28))
    cropped_map, _ = generator(*features, output_size=(20, 22))

    torch.testing.assert_close(cropped_map, padded_map[..., :20, :22])


def test_invalid_input_shape(model: L2BTModel) -> None:
    """Check that invalid input shape raises a ValueError."""
    model.eval()
    images = torch.randn(3, 224, 224)

    with pytest.raises(ValueError, match=r"Expected images with shape \(B,C,H,W\)"):
        model(images)


@pytest.mark.parametrize(
    ("encoder_name", "expected_layers"),
    [
        ("vit_small_patch14_reg4_dinov2", (7, 11)),
        ("vit_large_patch16_dinov3", (15, 23)),
        ("vit_giant_patch14_reg4_dinov2", (25, 39)),
        ("vit_huge_plus_patch16_dinov3", (20, 31)),
    ],
)
def test_default_layers(encoder_name: str, expected_layers: tuple[int, int]) -> None:
    """Choose equivalent middle and final blocks for DINO encoders of different depths."""
    assert _default_layers(encoder_name) == expected_layers


def test_default_layers_rejects_non_dino_encoder() -> None:
    """Reject backbone names outside the supported DINO families."""
    with pytest.raises(ValueError, match="supports DINOv2 and DINOv3"):
        _default_layers("vit_base_patch16_clip")


def test_feature_extractor_rejects_non_dino_encoder_with_explicit_layers() -> None:
    """Reject unsupported backbones even when callers provide custom layers."""
    with pytest.raises(ValueError, match="supports DINOv2 and DINOv3"):
        FeatureExtractor(layers=(7, 11), encoder_name="vit_base_patch16_clip")


def test_encoder_name_is_passed_to_teacher(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass the selected backbone name through to the frozen teacher."""
    captured: dict[str, str] = {}

    class CapturingTeacher(DummyTeacher):
        def __init__(
            self,
            layers: list[int] | tuple[int, int] | None,
            encoder_name: str,
        ) -> None:
            captured["encoder_name"] = encoder_name
            super().__init__(layers, encoder_name)

    monkeypatch.setattr(l2bt_torch_model, "FeatureExtractor", CapturingTeacher)
    L2BTModel(encoder_name="vit_small_patch16_dinov3")

    assert captured["encoder_name"] == "vit_small_patch16_dinov3"


def test_encoder_name_selects_backbone_default_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a depth-aware default layer pair when callers omit ``layers``."""
    monkeypatch.setattr(l2bt_torch_model, "FeatureExtractor", DummyTeacher)

    model = L2BTModel(encoder_name="vit_large_patch16_dinov3")

    assert model.layers == [15, 23]


def test_image_size_configures_pre_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the benchmark resolution configurable through the L2BT constructor."""
    monkeypatch.setattr(l2bt_torch_model, "FeatureExtractor", DummyTeacher)

    model = L2BT(
        image_size=(512, 512),
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )

    assert model.pre_processor.transform.transforms[1].size == [512, 512]


@pytest.mark.parametrize(
    ("encoder_name", "input_size", "padded_size", "patch_size"),
    [
        ("vit_small_patch14_dinov2", 512, 518, 14),
        ("vit_small_patch16_dinov3", 1036, 1040, 16),
    ],
)
def test_teacher_pads_input_to_patch_multiple(
    monkeypatch: pytest.MonkeyPatch,
    encoder_name: str,
    input_size: int,
    padded_size: int,
    patch_size: int,
) -> None:
    """Pad resolutions that are not divisible by the selected ViT patch size."""

    class TrackingExtractor(nn.Module):
        def __init__(self, backbone: str, layers: list[str], **kwargs: object) -> None:
            super().__init__()
            del backbone
            del kwargs
            self.layers = layers
            self.patch_size = patch_size
            self.out_dims = [8]
            self.input_size: torch.Size | None = None

        def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
            self.input_size = images.shape[-2:]
            num_patches = (images.shape[-2] // patch_size) * (images.shape[-1] // patch_size)
            return {layer: images.new_zeros((images.shape[0], num_patches, 8)) for layer in self.layers}

    monkeypatch.setattr(l2bt_teacher, "TimmFeatureExtractor", TrackingExtractor)
    extractor = FeatureExtractor(layers=(7, 11), encoder_name=encoder_name)

    middle, last = extractor(torch.randn(1, 3, input_size, input_size))

    assert extractor.fe.input_size == (padded_size, padded_size)
    assert middle.shape == last.shape == (1, (padded_size // patch_size) ** 2, 8)
