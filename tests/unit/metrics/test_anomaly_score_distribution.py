# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for AnomalyScoreDistribution metric."""

import matplotlib.pyplot as plt
import pytest
import torch

from anomalib.metrics import AnomalyScoreDistribution


def test_reset_clears_accumulated_scores() -> None:
    """Test that reset() clears accumulated anomaly scores before subsequent compute()."""
    dist = AnomalyScoreDistribution()

    scores1 = torch.tensor([0.1, 0.2, 0.15])
    dist.update(anomaly_scores=scores1)
    image_mean1, image_std1, _, _ = dist.compute()
    assert torch.allclose(image_mean1, torch.log(scores1).mean())
    assert torch.allclose(image_std1, torch.log(scores1).std())

    dist.reset()
    assert dist.anomaly_scores == []
    assert dist.anomaly_maps == []
    assert dist.labels == []
    assert dist.image_mean.numel() == 0
    assert dist.image_std.numel() == 0
    assert dist.pixel_mean.numel() == 0
    assert dist.pixel_std.numel() == 0

    scores2 = torch.tensor([0.5, 0.6, 0.7])
    dist.update(anomaly_scores=scores2)
    image_mean2, image_std2, _, _ = dist.compute()
    assert torch.allclose(image_mean2, torch.log(scores2).mean())
    assert torch.allclose(image_std2, torch.log(scores2).std())


def test_reset_clears_anomaly_maps() -> None:
    """Test that reset() clears accumulated anomaly maps and pixel statistics."""
    dist = AnomalyScoreDistribution()

    scores1 = torch.tensor([0.1, 0.2])
    maps1 = torch.tensor([[[0.1, 0.2]], [[0.15, 0.25]]])
    dist.update(anomaly_scores=scores1, anomaly_maps=maps1)
    _, _, pixel_mean1, pixel_std1 = dist.compute()
    assert torch.allclose(pixel_mean1, torch.log(maps1).mean(dim=0).squeeze())
    assert torch.allclose(pixel_std1, torch.log(maps1).std(dim=0).squeeze())

    dist.reset()

    scores2 = torch.tensor([0.5, 0.6])
    maps2 = torch.tensor([[[0.5, 0.6]], [[0.7, 0.8]]])
    dist.update(anomaly_scores=scores2, anomaly_maps=maps2)
    _, _, pixel_mean2, pixel_std2 = dist.compute()
    assert torch.allclose(pixel_mean2, torch.log(maps2).mean(dim=0).squeeze())
    assert torch.allclose(pixel_std2, torch.log(maps2).std(dim=0).squeeze())

    # After another reset without new anomaly_maps, pixel stats stay empty.
    dist.reset()
    dist.update(anomaly_scores=scores2)
    _, _, pixel_mean3, pixel_std3 = dist.compute()
    assert pixel_mean3.numel() == 0
    assert pixel_std3.numel() == 0


def test_reset_clears_labels_for_plot() -> None:
    """Test that reset() clears accumulated scores and labels used by plot()."""
    dist = AnomalyScoreDistribution()

    dist.update(anomaly_scores=torch.tensor([0.1, 0.9]), labels=torch.tensor([0, 1]))
    fig, title = dist.plot()
    assert title == "Score Histogram"
    plt.close(fig)

    dist.reset()
    with pytest.raises(ValueError, match="No anomaly scores available"):
        dist.plot()

    dist.update(anomaly_scores=torch.tensor([0.2, 0.8]))
    with pytest.raises(ValueError, match="No labels available"):
        dist.plot()

    dist.update(labels=torch.tensor([0, 1]))
    fig2, _ = dist.plot()
    plt.close(fig2)
