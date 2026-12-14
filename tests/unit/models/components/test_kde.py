# Copyright (C) 2022-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for Gaussian kernel density estimation."""

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from anomalib.models.components.stats import GaussianKDE


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("bank_size", [1023, 1024, 1025, 2051])
def test_kde_large_bank_matches_per_sample_reference(dtype: torch.dtype, batch_size: int, bank_size: int) -> None:
    """Bank chunks preserve the original per-sample density calculation."""
    generator = torch.Generator().manual_seed(42)
    kde = GaussianKDE()
    kde.dataset = torch.randn(bank_size, 16, generator=generator, dtype=dtype)
    kde.bw_transform = torch.eye(16, dtype=dtype)
    kde.norm = torch.tensor(0.7, dtype=dtype)
    features = torch.randn(batch_size, 16, generator=generator, dtype=dtype)
    expected = torch.stack(
        [(torch.exp(-((kde.dataset - feature) ** 2).sum(dim=1) / 2) * kde.norm).mean() for feature in features],
    ).to(torch.get_default_dtype())

    torch.testing.assert_close(kde(features), expected, rtol=1e-6, atol=1e-8)


def test_kde_inference_bounds_intermediate_memory() -> None:
    """Large banks do not allocate a full batch-by-bank-by-feature intermediate."""
    kde = GaussianKDE()
    kde.dataset = torch.randn(4097, 16)
    kde.bw_transform = torch.eye(16)
    kde.norm = torch.tensor(1.0)
    features = torch.randn(8, 16)
    full_intermediate_bytes = features.shape[0] * kde.dataset.numel() * features.element_size()

    with torch.inference_mode(), profile(activities=[ProfilerActivity.CPU], profile_memory=True) as profiler:
        kde(features)

    peak_operation_bytes = max(event.cpu_memory_usage for event in profiler.events() if event.name == "aten::sub")
    assert peak_operation_bytes < full_intermediate_bytes // 2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_kde_low_precision_does_not_overflow_reduction(dtype: torch.dtype) -> None:
    """Finite low-precision kernel values must not overflow during accumulation."""
    kde = GaussianKDE()
    kde.dataset = torch.zeros(2051, 2, dtype=dtype)
    kde.bw_transform = torch.eye(2, dtype=dtype)
    kde.norm = torch.tensor(100.0, dtype=dtype)

    torch.testing.assert_close(kde(torch.zeros(3, 2, dtype=dtype)), torch.full((3,), 100.0))
