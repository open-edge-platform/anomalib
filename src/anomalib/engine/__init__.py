# Copyright (C) 2024-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Engine module for training and evaluating anomaly detection models.

This module provides functionality for training and evaluating anomaly detection
models. The main component is the :class:`Engine` class which handles:

- Model training and validation
- Metrics computation and logging
- Checkpointing and model export
- Distributed training support

Example:
    Create and use an engine:

    >>> from anomalib.data import MVTecAD
    >>> from anomalib.engine import Engine
    >>> from anomalib.models import Padim
    >>> engine = Engine(model=Padim())  # doctest: +SKIP
    >>> results = engine.train(datamodule=MVTecAD())  # doctest: +SKIP

    The engine can also be used with a custom configuration:

    >>> engine, model, datamodule = Engine.from_config(config_path="config.yaml") # doctest: +SKIP


"""

from .accelerator import XPUAccelerator
from .engine import Engine
from .strategy import SingleXPUStrategy

__all__ = ["Engine", "SingleXPUStrategy", "XPUAccelerator"]
