# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Verify PyTorch, ONNX, and OpenVINO exports for L2BT DINO backbones."""

from __future__ import annotations

import argparse
import csv
import gc
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import openvino as ov
import torch

from anomalib.deploy import CompressionType
from anomalib.models.image.l2bt.lightning_model import L2BT

DEFAULT_BACKBONES = [
    "vit_small_patch14_reg4_dinov2",
    "vit_base_patch14_reg4_dinov2",
    "vit_large_patch14_reg4_dinov2",
    "vit_small_patch16_dinov3",
    "vit_base_patch16_dinov3",
    "vit_large_patch16_dinov3",
]
DEFAULT_RESOLUTIONS = [224, 512, 768, 1036]


def _check_openvino_parity(
    model: L2BT,
    model_path: Path,
    images: torch.Tensor,
    tolerance: float,
) -> tuple[float, float]:
    """Check PyTorch parity and return max deviation plus median CPU latency."""
    compiled_model = ov.Core().compile_model(str(model_path), "CPU")
    with torch.inference_mode():
        expected = model(images)
    input_array = images.cpu().numpy()
    actual = compiled_model([input_array])
    errors = []
    for output in compiled_model.outputs:
        output_name = output.any_name
        expected_value = expected._asdict()[output_name]
        if expected_value is None:
            msg = f"OpenVINO produced unexpected output {output_name!r}"
            raise ValueError(msg)
        actual_value = actual[output]
        expected_array = expected_value.detach().cpu().numpy()
        errors.append(float(np.max(np.abs(actual_value - expected_array))))
        if not np.allclose(actual_value, expected_array, rtol=tolerance, atol=tolerance):
            msg = f"OpenVINO output {output_name!r} differs from PyTorch by {errors[-1]:.6g}"
            raise AssertionError(msg)

    for _ in range(2):
        compiled_model([input_array])
    timings = []
    for _ in range(5):
        start = time.perf_counter()
        compiled_model([input_array])
        timings.append(time.perf_counter() - start)
    return max(errors, default=0.0), statistics.median(timings) * 1000


def export_pair(encoder_name: str, resolution: int, export_fp16: bool) -> dict[str, str | int | float]:
    """Export one backbone/resolution pair and verify OpenVINO parity."""
    model = (
        L2BT(
            encoder_name=encoder_name,
            image_size=(resolution, resolution),
            post_processor=False,
            evaluator=False,
            visualizer=False,
        )
        .eval()
        .cuda()
    )
    images = torch.randn(1, 3, resolution, resolution, device="cuda")
    row: dict[str, str | int | float] = {
        "encoder_name": encoder_name,
        "resolution": resolution,
        "status": "ok",
    }

    with TemporaryDirectory(prefix="l2bt-dino-export-") as temp_dir:
        export_root = Path(temp_dir)

        start = time.perf_counter()
        torch_path = model.to_torch(export_root)
        row["torch_export_seconds"] = time.perf_counter() - start
        row["torch_export_mb"] = torch_path.stat().st_size / 1024**2

        start = time.perf_counter()
        onnx_path = model.to_onnx(export_root, input_size=(resolution, resolution), opset_version=18)
        onnx.checker.check_model(str(onnx_path))
        row["onnx_export_seconds"] = time.perf_counter() - start
        row["onnx_export_mb"] = onnx_path.stat().st_size / 1024**2

        start = time.perf_counter()
        openvino_path = model.to_openvino(
            export_root,
            input_size=(resolution, resolution),
            onnx_kwargs={"opset_version": 18},
        )
        row["openvino_fp32_export_seconds"] = time.perf_counter() - start
        parity_error, cpu_latency = _check_openvino_parity(model, openvino_path, images, tolerance=1e-3)
        row["openvino_fp32_parity_max_abs"] = parity_error
        row["openvino_fp32_cpu_median_ms"] = cpu_latency

        if export_fp16:
            start = time.perf_counter()
            fp16_path = model.to_openvino(
                export_root,
                model_file_name="model_fp16",
                input_size=(resolution, resolution),
                compression_type=CompressionType.FP16,
                onnx_kwargs={"opset_version": 18},
            )
            row["openvino_fp16_export_seconds"] = time.perf_counter() - start
            parity_error, cpu_latency = _check_openvino_parity(
                model,
                fp16_path,
                images,
                tolerance=2e-2,
            )
            row["openvino_fp16_parity_max_abs"] = parity_error
            row["openvino_fp16_cpu_median_ms"] = cpu_latency
    return row


def main() -> None:
    """Run export verification for the selected DINO backbones and resolutions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", default=DEFAULT_BACKBONES)
    parser.add_argument("--resolutions", nargs="+", type=int, default=DEFAULT_RESOLUTIONS)
    parser.add_argument("--output", type=Path, default=Path("runs/l2bt_dino_exports.csv"))
    parser.add_argument("--fp16", action="store_true", help="Also test OpenVINO FP16 weight compression.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        msg = "CUDA is required for L2BT DINO export verification."
        raise RuntimeError(msg)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "encoder_name",
        "resolution",
        "status",
        "error",
        "torch_export_seconds",
        "torch_export_mb",
        "onnx_export_seconds",
        "onnx_export_mb",
        "openvino_fp32_export_seconds",
        "openvino_fp32_parity_max_abs",
        "openvino_fp32_cpu_median_ms",
        "openvino_fp16_export_seconds",
        "openvino_fp16_parity_max_abs",
        "openvino_fp16_cpu_median_ms",
    ]
    failures = []
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for encoder_name in args.backbones:
            for resolution in args.resolutions:
                try:
                    result = export_pair(encoder_name, resolution, export_fp16=args.fp16)
                except (AssertionError, OSError, RuntimeError, ValueError) as exc:
                    result = {
                        "encoder_name": encoder_name,
                        "resolution": resolution,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}".replace("\n", " "),
                    }
                    failures.append(f"{encoder_name} at {resolution}: {result['error']}")
                finally:
                    # The per-instance positional-embedding binding forms a cycle.
                    gc.collect()
                    torch.cuda.empty_cache()
                writer.writerow(result)
                file.flush()
                print(result, flush=True)
    if failures:
        msg = "One or more L2BT exports failed:\n" + "\n".join(failures)
        raise RuntimeError(msg)


if __name__ == "__main__":
    main()
