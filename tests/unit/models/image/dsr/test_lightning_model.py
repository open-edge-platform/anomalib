# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the DSR Lightning model."""

import pytest
from pytest_mock import MockerFixture
from torch.optim.lr_scheduler import StepLR

from anomalib.models.image import Dsr


@pytest.mark.parametrize(("max_epochs", "step_size"), [(1, 1), (2, 1), (10, 5)])
def test_configure_optimizers_uses_positive_scheduler_interval(
    mocker: MockerFixture,
    max_epochs: int,
    step_size: int,
) -> None:
    """Keep short runs from creating a zero-interval scheduler."""
    model = Dsr(pre_processor=False, post_processor=False, evaluator=False, visualizer=False)
    trainer = mocker.Mock(max_epochs=max_epochs, max_steps=-1)
    trainer.datamodule.train_dataloader.return_value = [None]
    model.trainer = trainer

    reconstruction, _ = model.configure_optimizers()

    scheduler = reconstruction["lr_scheduler"]
    assert isinstance(scheduler, StepLR)
    assert scheduler.step_size == step_size
