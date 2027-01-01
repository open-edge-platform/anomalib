# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the U-Flow loss."""

import torch

from anomalib.models.image.uflow.loss import UFlowLoss


def test_loss_is_independent_of_batch_size() -> None:
    """Repeating the same image in a batch should not change the loss."""
    hidden_variables = [torch.randn(1, 8, 16, 16), torch.randn(1, 16, 8, 8)]
    jacobians = torch.tensor([5.0])
    loss = UFlowLoss()

    single = loss(hidden_variables, jacobians)
    batch = loss([z.repeat(4, 1, 1, 1) for z in hidden_variables], jacobians.repeat(4))

    torch.testing.assert_close(batch, single)


def test_loss_matches_mean_of_per_image_losses() -> None:
    """The loss of a batch of different images is the mean of their individual losses."""
    hidden_variables = [torch.randn(3, 8, 16, 16), torch.randn(3, 16, 8, 8)]
    jacobians = torch.tensor([5.0, -2.0, 10.0])
    loss = UFlowLoss()

    per_image = torch.stack([loss([z[i : i + 1] for z in hidden_variables], jacobians[i : i + 1]) for i in range(3)])

    torch.testing.assert_close(loss(hidden_variables, jacobians), per_image.mean())
