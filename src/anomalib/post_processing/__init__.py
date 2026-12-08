# Copyright (C) 2024-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Post-processing module for anomaly detection results.

This module provides post-processing functionality for anomaly detection outputs:

- :class:`PostProcessor` for one-class anomaly detection results

The post-processors handle:
    - Normalizing anomaly scores
    - Thresholding and anomaly classification
    - Mask generation and refinement
    - Result aggregation and formatting

Example:
    >>> import torch
    >>> from anomalib.data import InferenceBatch
    >>> from anomalib.post_processing import PostProcessor
    >>> post_processor = PostProcessor(image_sensitivity=0.5, pixel_sensitivity=0.5)
    >>> raw_predictions = InferenceBatch(anomaly_map=torch.rand(1, 1, 32, 32))
    >>> predictions = post_processor(raw_predictions)
"""

from .mebin_post_processor import MEBinPostProcessor
from .post_processor import PostProcessor

__all__ = ["PostProcessor", "MEBinPostProcessor"]
