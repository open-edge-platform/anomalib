# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the GLASS Lightning model."""

from pathlib import Path

import pytest
import torch

from anomalib.models import Glass


def test_openvino_export_keeps_dynamic_batch(tmp_path: Path) -> None:
    """Run an exported GLASS model on single images and larger batches."""
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnx")
    ov = pytest.importorskip("openvino")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Glass(
            input_shape=(32, 32),
            backbone="resnet18",
            layers=["layer2", "layer3"],
            pretrain_embed_dim=64,
            target_embed_dim=64,
            discriminator_hidden=32,
            pre_trained=False,
            pre_processor=False,
            post_processor=False,
            evaluator=False,
            visualizer=False,
        ).eval()
        images = torch.rand(3, 3, 32, 32)

    path = model.to_openvino(tmp_path, input_size=(32, 32))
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
