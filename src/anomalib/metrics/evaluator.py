# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Evaluator module for LightningModule.

The Evaluator module computes and logs metrics during validation and test steps.
Each ``AnomalibModule`` should have an Evaluator module as a submodule to compute
and log metrics. An Evaluator module can be passed to the ``AnomalibModule`` as a
parameter during initialization. When no Evaluator module is provided, the
``AnomalibModule`` will use a default Evaluator module that logs a default set of
metrics.

Args:
    val_metrics (Sequence[AnomalibMetric] | AnomalibMetric | None, optional):
        Validation metrics. Defaults to ``None``.
    test_metrics (Sequence[AnomalibMetric] | AnomalibMetric | None, optional):
        Test metrics. Defaults to ``None``.
    compute_on_cpu (bool, optional): Whether to offload list-based metric state to CPU on a single device.
        Defaults to ``True``.

Example:
    >>> import torch
    >>> from anomalib.data import ImageBatch
    >>> from anomalib.metrics import AUROC, Evaluator, F1Score
    >>>
    >>> # Initialize metrics with fields to use from batch
    >>> f1_score = F1Score(fields=["pred_label", "gt_label"])
    >>> auroc = AUROC(fields=["pred_score", "gt_label"])
    >>>
    >>> # Create evaluator with test metrics
    >>> evaluator = Evaluator(test_metrics=[f1_score, auroc])
    >>>
    >>> # Update the metrics with a batch. Lightning calls this hook during ``Engine.test``.
    >>> batch = ImageBatch(
    ...     image=torch.rand(4, 3, 256, 256),
    ...     pred_label=torch.tensor([0, 0, 1, 1]),
    ...     gt_label=torch.tensor([0, 0, 1, 1]),
    ...     pred_score=torch.tensor([0.1, 0.2, 0.8, 0.9]),
    ... )
    >>> evaluator.on_test_batch_end(None, None, None, batch, 0)
    >>>
    >>> # Compute the metric values. Lightning logs these in ``on_test_epoch_end``.
    >>> {metric.name: metric.compute().item() for metric in evaluator.test_metrics}
    {'F1Score': 1.0, 'AUROC': 1.0}

Note:
    TorchMetrics offloads only list-based state after each metric update. With
    multiple devices, the evaluator skips enabling offload and leaves its
    ``compute_on_cpu`` setting unchanged.
"""

import logging
from collections.abc import Sequence
from typing import Any

from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import nn
from torch.nn import ModuleList
from torchmetrics import Metric

from anomalib.metrics import AnomalibMetric

logger = logging.getLogger(__name__)


class Evaluator(nn.Module, Callback):
    """Evaluator module for LightningModule.

    The Evaluator module is a PyTorch module that computes and logs metrics during
    validation and test steps. Each AnomalibModule should have an Evaluator module as
    a submodule to compute and log metrics during validation and test steps. An Evaluation
    module can be passed to the AnomalibModule as a parameter during initialization. When
    no Evaluator module is provided, the AnomalibModule will use a default Evaluator module
    that logs a default set of metrics.

    Args:
        val_metrics (AnomalibMetric | Sequence[AnomalibMetric] | None): Validation metrics.
            Defaults to ``None`` (no validation metrics).
        test_metrics (AnomalibMetric | Sequence[AnomalibMetric] | None): Test metrics.
            Defaults to ``None`` (no test metrics).
        compute_on_cpu (bool): Whether to offload list-based metric state to CPU on a single device.
            Defaults to ``True``.

    Examples:
        >>> from anomalib.metrics import Evaluator, F1Score
        >>>
        >>> f1_score = F1Score(fields=["pred_label", "gt_label"])
        >>>
        >>> evaluator = Evaluator(test_metrics=[f1_score])
    """

    def __init__(
        self,
        val_metrics: AnomalibMetric | Sequence[AnomalibMetric] | None = None,
        test_metrics: AnomalibMetric | Sequence[AnomalibMetric] | None = None,
        compute_on_cpu: bool = True,
    ) -> None:
        super().__init__()
        self.val_metrics = ModuleList(self.validate_metrics(val_metrics))
        self.test_metrics = ModuleList(self.validate_metrics(test_metrics))
        self.compute_on_cpu = compute_on_cpu

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Enable list-state offload for metrics if ``compute_on_cpu`` is true and the trainer uses one device."""
        del pl_module, stage  # Unused arguments.
        if trainer.num_devices > 1:
            if self.compute_on_cpu:
                logger.warning("Number of devices is greater than 1, setting compute_on_cpu to False.")
        elif self.compute_on_cpu:
            self.metrics_to_cpu(self.val_metrics)
            self.metrics_to_cpu(self.test_metrics)

    @staticmethod
    def validate_metrics(metrics: AnomalibMetric | Sequence[AnomalibMetric] | None) -> Sequence[AnomalibMetric]:
        """Validate metrics."""
        if metrics is None:
            return []
        if isinstance(metrics, AnomalibMetric):
            return [metrics]
        if not isinstance(metrics, Sequence):
            msg = f"metrics must be an AnomalibMetric or a list of AnomalibMetrics, got {type(metrics)}"
            raise TypeError(msg)
        return metrics

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT | None,
        batch: Any,  # noqa: ANN401
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Update validation metrics with the batch output."""
        del trainer, outputs, batch_idx, dataloader_idx, pl_module  # Unused arguments.
        for metric in self.val_metrics:
            metric.update(batch)

    def on_validation_epoch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        """Compute and log validation metrics."""
        del pl_module  # Unused argument.
        for metric in self.val_metrics:
            self.log(metric.name, metric)
            # In barebones mode, logging is disabled. We manually update trainer metrics
            # to ensure they're available in both callback_metrics and the validate() return value
            if trainer.barebones:
                metric_value = metric.compute()
                trainer.callback_metrics[metric.name] = metric_value
                trainer.logged_metrics[metric.name] = metric_value

    def on_test_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT | None,
        batch: Any,  # noqa: ANN401
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Update test metrics with the batch output."""
        del trainer, outputs, batch_idx, dataloader_idx, pl_module  # Unused arguments.
        for metric in self.test_metrics:
            metric.update(batch)

    def on_test_epoch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        """Compute and log test metrics."""
        del pl_module  # Unused argument.
        for metric in self.test_metrics:
            self.log(metric.name, metric)
            # In barebones mode, logging is disabled. We manually update trainer metrics
            # to ensure they're available in both callback_metrics and the return value of the trainer.test() method
            if trainer.barebones:
                metric_value = metric.compute()
                trainer.callback_metrics[metric.name] = metric_value
                trainer.logged_metrics[metric.name] = metric_value

    def metrics_to_cpu(self, metrics: Metric | list[Metric] | ModuleList) -> None:
        """Set the compute_on_cpu attribute of the metrics to True."""
        if isinstance(metrics, Metric):
            metrics.compute_on_cpu = True
        elif isinstance(metrics, (list | ModuleList)):
            for metric in metrics:
                self.metrics_to_cpu(metric)
        else:
            msg = f"metrics must be a Metric or a list of metrics, got {type(metrics)}"
            raise TypeError(msg)
