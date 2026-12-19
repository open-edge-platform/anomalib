# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the AnomalyScoreDistribution metric."""

import pytest
import torch

from anomalib.metrics import AnomalyScoreDistribution


def test_reset_clears_accumulated_scores() -> None:
    """After reset(), compute() should only use data added after the reset."""
    metric = AnomalyScoreDistribution()
    metric.update(anomaly_scores=torch.tensor([0.1, 0.2, 0.15]))
    metric.compute()

    metric.reset()
    scores = torch.tensor([0.5, 0.6, 0.7])
    metric.update(anomaly_scores=scores)
    image_mean, _, _, _ = metric.compute()

    expected = torch.log(scores).mean()
    assert torch.isclose(image_mean, expected), "Mean should only reflect scores added after reset()."


def test_reset_clears_maps_and_labels() -> None:
    """After reset(), earlier anomaly maps and labels should no longer be used."""
    metric = AnomalyScoreDistribution()
    metric.update(
        anomaly_scores=torch.tensor([0.1, 0.2]),
        anomaly_maps=torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
        labels=torch.tensor([0, 1]),
    )

    metric.reset()
    metric.update(anomaly_scores=torch.tensor([0.5, 0.6]))
    _, _, pixel_mean, pixel_std = metric.compute()

    assert pixel_mean.numel() == 0, "Pixel mean should be empty when no maps were added after reset()."
    assert pixel_std.numel() == 0, "Pixel std should be empty when no maps were added after reset()."
    with pytest.raises(ValueError, match="No labels available"):
        metric.plot()
