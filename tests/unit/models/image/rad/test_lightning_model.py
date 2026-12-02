# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the RAD Lightning model."""

from pathlib import Path

import pytest
import torch

from anomalib.models import Rad


@pytest.mark.parametrize("use_positional_bank", [True, False], ids=["positional", "global"])
def test_openvino_export_keeps_dynamic_batch(tmp_path: Path, use_positional_bank: bool) -> None:
    """Run an exported RAD model on single images and larger batches."""
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnx")
    ov = pytest.importorskip("openvino")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        # Retrieve every training image so near-tied similarities of the untrained backbone
        # cannot select different neighbors in PyTorch and OpenVINO.
        model = Rad(
            backbone="vit_small_patch16_dinov3",
            pre_trained=False,
            layers=[3, 11],
            k_image=2,
            use_positional_bank=use_positional_bank,
            pre_processor=False,
            post_processor=False,
            evaluator=False,
            visualizer=False,
        )
        model.model.train()
        model.model(torch.rand(2, 3, 64, 64))
        model.fit()
        model.eval()
        images = torch.rand(3, 3, 64, 64)

    path = model.to_openvino(tmp_path, input_size=(64, 64))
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
