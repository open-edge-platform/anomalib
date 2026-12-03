# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the UniNet Lightning model."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torchvision
from torch.nn import functional as F  # noqa: N812

from anomalib.models import UniNet
from anomalib.models.image.uninet.torch_model import _scale_by_power_of_two


def _random_uninet(monkeypatch: pytest.MonkeyPatch, scale: float = 1.0) -> tuple[UniNet, torch.Tensor]:
    """Build a randomly initialized UniNet and three 64x64 input images."""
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
        images = torch.rand(3, 3, 64, 64) * scale
    return model, images


@pytest.mark.parametrize("magnitude", [0.0, 1e-3, 1.0, 300.0, 3000.0])
def test_power_of_two_scaling_preserves_cosine_similarity(magnitude: float) -> None:
    """Scaling keeps cosine similarity bit-identical and large feature magnitudes below 2."""
    generator = torch.Generator().manual_seed(0)
    first = torch.rand(2, 64, 4, 4, generator=generator) * magnitude
    second = torch.rand(2, 64, 4, 4, generator=generator) * magnitude
    first[0, :, 0, 0] = 0

    scaled_first, scaled_second = _scale_by_power_of_two(first), _scale_by_power_of_two(second)

    assert torch.equal(F.cosine_similarity(scaled_first, scaled_second), F.cosine_similarity(first, second))
    assert scaled_first.abs().amax() < 2
    assert scaled_second.abs().amax() < 2
    assert torch.equal(scaled_first[0, :, 0, 0], first[0, :, 0, 0])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_power_of_two_scaling_preserves_direction_at_dtype_limit(dtype: torch.dtype) -> None:
    """Keep finite vectors at the largest representable magnitude from collapsing to zero."""
    peak = torch.finfo(dtype).max
    features = torch.tensor([peak, -peak / 2, peak / 4], dtype=dtype).reshape(1, 3, 1, 1)

    scaled = _scale_by_power_of_two(features).flatten()

    assert 1 <= scaled[0] < 2
    torch.testing.assert_close(scaled / scaled[0], torch.tensor([1, -0.5, 0.25], dtype=dtype), rtol=0, atol=0)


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
    model, images = _random_uninet(monkeypatch)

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


def test_openvino_intel_gpu_default_precision_handles_large_features(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Match Torch on Intel GPU default precision when features exceed the f16 squaring range."""
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnx")
    ov = pytest.importorskip("openvino")
    core = ov.Core()
    devices = [
        device
        for device in core.available_devices
        if device.startswith("GPU") and "Intel" in core.get_property(device, "FULL_DEVICE_NAME")
    ]
    if not devices:
        pytest.skip("OpenVINO Intel GPU is unavailable")
    # Scaled inputs push teacher features above 256, where squaring overflows f16.
    model, images = _random_uninet(monkeypatch, scale=10.0)

    path = model.to_openvino(tmp_path, input_size=(64, 64))
    compiled = core.compile_model(core.read_model(str(path)), devices[0])
    with torch.inference_mode():
        for batch_size in (1, 3):
            batch = images[:batch_size]
            actual = compiled(batch.numpy())
            expected = model(batch)
            for name in ("pred_score", "anomaly_map"):
                torch.testing.assert_close(
                    torch.from_numpy(actual[name]),
                    getattr(expected, name),
                    rtol=0,
                    atol=0.05,
                )
