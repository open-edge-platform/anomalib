# Copyright (C) 2023-2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for AI-VAD video anomaly detection model."""

import pytest
import torch

from anomalib.models.video.ai_vad import AiVad
from anomalib.models.video.ai_vad.clip import clip
from anomalib.models.video.ai_vad.density import GroupedKNNEstimator


class TestAiVadFeatureExtractor:
    """Test if the different feature extractors of the AiVad model can handle edge case without bbox detections."""

    @staticmethod
    def test_velocity_extractor() -> None:
        """Test velocity extractor submodule."""
        pl_module = AiVad()
        velocity_feature_extractor = pl_module.model.feature_extractor.velocity_extractor

        flow_data = torch.zeros(4, 2, 256, 256)
        boxes = torch.empty(0, 5)

        velocity_features = velocity_feature_extractor(flow_data, boxes)

        # features should be empty because there are no boxes
        assert velocity_features.numel() == 0

    @staticmethod
    def test_deep_feature_extractor() -> None:
        """Test deep feature extractor submodule."""
        pl_module = AiVad()
        deep_feature_extractor = pl_module.model.feature_extractor.deep_extractor

        batch_size = 4
        rgb_data = torch.zeros(batch_size, 3, 256, 256)
        boxes = torch.empty(0, 5)

        deep_features = deep_feature_extractor(rgb_data, boxes, batch_size)

        # features should be empty because there are no boxes
        assert deep_features.numel() == 0

    @staticmethod
    def test_pose_feature_extractor() -> None:
        """Test pose feature extractor submodule."""
        pl_module = AiVad()
        pose_feature_extractor = pl_module.model.feature_extractor.pose_extractor

        batch_size = 4
        rgb_data = torch.zeros(batch_size, 3, 256, 256)
        boxes = [torch.empty(0, 4)] * batch_size

        pose_features = pose_feature_extractor(rgb_data, boxes)

        # features should be empty because there are no boxes
        assert torch.vstack(pose_features).numel() == 0


class TestGroupedKNNEstimator:
    """Test the grouped KNN density estimator of the AiVad model."""

    @staticmethod
    def test_normalization_statistics_cover_all_groups() -> None:
        """Test that the max statistic is the largest distance over all groups, not only the last one."""
        estimator = GroupedKNNEstimator(n_neighbors=1)
        # The group with the largest leave-one-group-out distance (9) is visited first.
        estimator.update(torch.tensor([[10.0, 0.0]]), group="video_c")
        estimator.update(torch.tensor([[0.0, 0.0]]), group="video_a")
        estimator.update(torch.tensor([[1.0, 0.0]]), group="video_b")
        estimator.fit()

        assert estimator.min == pytest.approx(1.0)
        assert estimator.max == pytest.approx(9.0)

        # distance of 4 to the nearest memory bank entry -> (4 - 1) / (9 - 1)
        scores = estimator.predict(torch.tensor([[5.0, 0.0]]))
        torch.testing.assert_close(scores, torch.tensor([0.375]))


def test_clip_loads_pinned_safetensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that ViT-B/16 is fetched from the pinned safetensors file and download errors propagate."""
    calls = []

    def fake_download(*args, **kwargs) -> str:
        calls.append((args, kwargs))
        msg = "offline"
        raise OSError(msg)

    monkeypatch.setattr(clip, "hf_hub_download", fake_download)
    with pytest.raises(OSError, match="offline"):
        clip.load("ViT-B/16", download_root="clip-cache")
    assert calls == [
        (
            ("timm/vit_base_patch16_clip_224.openai", "open_clip_model.safetensors"),
            {"revision": "977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d", "cache_dir": "clip-cache"},
        ),
    ]
