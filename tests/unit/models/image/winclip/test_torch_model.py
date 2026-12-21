# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the WinCLIP torch model."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import open_clip
import pytest
import torch

from anomalib.models import WinClip
from anomalib.models.image.winclip.torch_model import WinClipModel


@pytest.mark.parametrize(("k_shot", "scales"), [(0, (2,)), (2, (2, 3))])
def test_export_reload_in_fresh_process(
    k_shot: int,
    scales: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify an exported WinCLIP predicts without running its constructor at load time."""
    torch.manual_seed(0)
    clip = open_clip.CLIP(
        embed_dim=32,
        vision_cfg={"layers": 1, "width": 64, "patch_size": 8, "image_size": 32},
        text_cfg={"layers": 1, "width": 64, "heads": 1},
    )
    monkeypatch.setattr(open_clip, "create_model_and_transforms", lambda *_args: (clip, None, None))
    monkeypatch.setattr(WinClipModel, "_load_pretrained_weights", lambda _model: None)
    model = WinClip(k_shot=k_shot, scales=scales, pre_processor=False, post_processor=False, visualizer=False).eval()
    references = torch.rand(k_shot, 3, 32, 32) if k_shot else None
    model.model.setup("bottle", references)
    image = torch.rand(1, 3, 32, 32)
    expected = model(image)
    exported = model.to_torch(tmp_path)
    inputs = tmp_path / "reference.pt"
    torch.save((image, expected.pred_score, expected.anomaly_map), inputs)

    subprocess.run(  # noqa: S603 - fixed script, locally generated artifact
        [
            sys.executable,
            "-c",
            """
import sys
import torch
from anomalib.deploy import TorchInferencer

model_path, reference_path = sys.argv[1:]
inferencer = TorchInferencer(model_path, device="cpu")
image, score, anomaly_map = torch.load(reference_path, weights_only=True)
predictions = inferencer.predict(image)
torch.testing.assert_close(predictions.pred_score, score)
torch.testing.assert_close(predictions.anomaly_map, anomaly_map)
""",
            str(exported),
            str(inputs),
        ],
        env={**os.environ, "TRUST_REMOTE_CODE": "1"},
        check=True,
        timeout=90,
    )


class TestSetupWinClipModel:
    """Test the WinCLIP torch model."""

    @staticmethod
    def test_zero_shot_from_init() -> None:
        """Test WinCLIP initialization from init method in zero-shot mode."""
        model = WinClipModel(class_name="item")
        assert model.k_shot == 0
        assert getattr(model, "text_embeddings", None) is not None

    @staticmethod
    def test_zero_shot_from_setup() -> None:
        """Test WinCLIP initialization from setup method in zero-shot mode."""
        model = WinClipModel()
        model.setup(class_name="item")
        assert model.k_shot == 0
        assert getattr(model, "text_embeddings", None) is not None

    @staticmethod
    @pytest.mark.parametrize("apply_transform", [True, False])
    def test_few_shot_from_init(apply_transform: bool) -> None:
        """Test WinCLIP initialization from init in few-shot mode."""
        ref_images = torch.rand(2, 3, 240, 240)
        model = WinClipModel(class_name="item", reference_images=ref_images, apply_transform=apply_transform)
        assert model.k_shot == 2
        assert getattr(model, "text_embeddings", None) is not None
        assert getattr(model, "visual_embeddings", None) is not None

    @staticmethod
    @pytest.mark.parametrize("apply_transform", [True, False])
    def test_few_shot_from_setup(apply_transform: bool) -> None:
        """Test WinCLIP initialization from setup method in few-shot mode."""
        ref_images = torch.rand(2, 3, 240, 240)
        model = WinClipModel(apply_transform=apply_transform)
        model.setup(class_name="item", reference_images=ref_images)
        assert model.k_shot == 2
        assert getattr(model, "text_embeddings", None) is not None
        assert getattr(model, "visual_embeddings", None) is not None

    @staticmethod
    def test_raises_error_when_not_initialized() -> None:
        """Test if an error is raised when trying to access un-initialized attributes."""
        model = WinClipModel()
        with pytest.raises(RuntimeError):
            _ = model.text_embeddings
        with pytest.raises(RuntimeError):
            _ = model.visual_embeddings
        with pytest.raises(RuntimeError):
            _ = model.patch_embeddings

    @staticmethod
    def test_rejects_checkpoint_with_wrong_hash(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Test that a checkpoint whose hash does not match the pinned one is never unpickled."""
        checkpoint = tmp_path / "checkpoint.pt"
        checkpoint.write_bytes(b"not the pinned checkpoint")
        monkeypatch.setattr(open_clip, "download_pretrained", lambda *_args, **_kwargs: str(checkpoint))
        load = MagicMock()
        monkeypatch.setattr(torch, "load", load)
        with pytest.raises(ValueError, match="does not match the required hash"):
            WinClipModel()
        load.assert_not_called()
