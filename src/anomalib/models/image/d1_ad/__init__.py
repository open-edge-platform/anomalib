# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""D1Ad: zero-/few-shot anomaly detection with Liquid AI d1 decision models.

d1 answers "does this picture show a defect?" in one forward pass and its P(yes) is the anomaly score.

Example:
    >>> from anomalib.models.image import D1Ad
    >>> model = D1Ad(k_shot=2)

See Also:
    - :class:`D1Ad`: Lightning model
    - :class:`.client.D1Client`: Loads d1 and asks the question
"""

from .lightning_model import D1Ad

__all__ = ["D1Ad"]
