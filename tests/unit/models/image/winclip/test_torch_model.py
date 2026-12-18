# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the WinCLIP torch model."""

from pathlib import Path
from unittest.mock import MagicMock

import open_clip
import pytest
import torch

from anomalib.models.image.winclip.torch_model import WinClipModel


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
