# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch modules for the Reverse Distillation model implementation.

This module contains the bottleneck components used in the Reverse Distillation
model architecture. The decoder network lives in
:mod:`anomalib.models.components.backbone`, which shares it with other models.

The components work together to learn a compact representation of normal images
through distillation and reconstruction:

- Bottleneck layer: Compresses features into a lower dimensional space

Example:
    >>> from anomalib.models.image.reverse_distillation.components import (
    ...     OCBE,
    ...     get_bottleneck_layer,
    ... )
    >>> from anomalib.models.components.backbone import get_decoder
    >>> bottleneck = get_bottleneck_layer()
    >>> decoder = get_decoder()

See Also:
    - :func:`anomalib.models.image.reverse_distillation.components.bottleneck`:
        Bottleneck layer implementation
"""

from .bottleneck import OCBE, get_bottleneck_layer

__all__ = ["OCBE", "get_bottleneck_layer"]
