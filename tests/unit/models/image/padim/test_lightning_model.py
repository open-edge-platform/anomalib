# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""the tests for the padim model."""

from pathlib import Path

import pytest
import torch

from anomalib.models import Padim


def test_batch_sizes(tmp_path: Path) -> None:
    """To check if padim works with 1,2 & 3 images."""
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnx")
    ov = pytest.importorskip("openvino")

    torch.manual_seed(0)
    model = Padim(
        backbone="resnet18",
        pre_trained=False,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )

    model.model.train()
    with torch.no_grad():
        for _ in range(3):
            model.model(torch.rand(4, 3, 64, 64))
    model.model.fit()
    model.eval()

    path = model.to_openvino(tmp_path, input_size=(64, 64))
    core = ov.Core()
    ov_model = core.read_model(str(path))

    assert ov_model.input().partial_shape[0].is_dynamic
    compiled = core.compile_model(ov_model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    images = torch.rand(3, 3, 64, 64)

    with torch.inference_mode():
        for batch_size in [1, 2, 3]:
            batch = images[:batch_size]
            ov_output = compiled(batch.numpy())
            torch_output = model(batch)
            torch.testing.assert_close(
                torch.from_numpy(ov_output["pred_score"]),
                torch_output.pred_score,
                rtol=1e-4,
                atol=1e-5,
            )
            torch.testing.assert_close(
                torch.from_numpy(ov_output["anomaly_map"]),
                torch_output.anomaly_map,
                rtol=1e-4,
                atol=1e-5,
            )
