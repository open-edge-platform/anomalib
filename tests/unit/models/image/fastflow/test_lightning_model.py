# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the FastFlow Lightning model."""

import torch

from anomalib.data import ImageBatch
from anomalib.models import Fastflow


def test_metrics_without_masks() -> None:
    """Test that the default metrics work when the dataset has no masks."""
    batch = ImageBatch(
        image=torch.rand(2, 3, 8, 8),
        gt_label=torch.tensor([0, 1]),
        anomaly_map=torch.rand(2, 8, 8),
        pred_score=torch.rand(2),
        pred_label=torch.tensor([0, 1]),
        pred_mask=torch.zeros(2, 8, 8),
    )

    evaluator = Fastflow.configure_evaluator()

    for metric in [*evaluator.val_metrics, *evaluator.test_metrics]:
        metric.update(batch)
