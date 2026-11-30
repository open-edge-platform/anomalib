# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the UniNet Lightning model."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torchvision

from anomalib.models import UniNet


@pytest.mark.parametrize("device", ["cpu", "cuda", "xpu"])
def test_openvino_export_keeps_dynamic_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    """Run a UniNet model exported on each device on single images and larger batches."""
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnx")
    ov = pytest.importorskip("openvino")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("XPU is unavailable")
    # Build randomly initialized teachers instead of downloading pretrained weights.
    monkeypatch.setattr(torchvision.models, "get_model_weights", lambda _: SimpleNamespace(DEFAULT=None))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = UniNet(
            student_backbone="resnet50",
            teacher_backbone="resnet50",
            pre_processor=False,
            post_processor=False,
            evaluator=False,
            visualizer=False,
        ).eval()
        images = torch.rand(3, 3, 64, 64)

    path = model.to(device).to_openvino(tmp_path, input_size=(64, 64))
    model = model.cpu()
    core = ov.Core()
    graph = core.read_model(str(path))
    assert graph.input().partial_shape[0].is_dynamic
    compiled = core.compile_model(graph, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    with torch.inference_mode():
        for batch_size in (1, 2, 3):
            batch = images[:batch_size]
            actual = compiled(batch.numpy())
            expected = model(batch)
            for name in ("pred_score", "anomaly_map"):
                torch.testing.assert_close(
                    torch.from_numpy(actual[name]),
                    getattr(expected, name),
                    rtol=1e-4,
                    atol=1e-5,
                )
