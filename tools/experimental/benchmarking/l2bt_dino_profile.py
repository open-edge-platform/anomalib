# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Profile L2BT DINO backbone step latency and peak CUDA memory."""

from __future__ import annotations

import argparse
import csv
import gc
import statistics
import time
from pathlib import Path

import torch

from anomalib.models.image.l2bt.torch_model import L2BTModel

DEFAULT_BACKBONES = [
    "vit_small_patch14_reg4_dinov2",
    "vit_base_patch14_reg4_dinov2",
    "vit_large_patch14_reg4_dinov2",
    "vit_small_patch16_dinov3",
    "vit_base_patch16_dinov3",
    "vit_large_patch16_dinov3",
]
DEFAULT_RESOLUTIONS = [224, 512, 768, 1036]


def _measure_training(
    model: L2BTModel,
    images: torch.Tensor,
    warmup_steps: int,
    steps: int,
) -> tuple[float, float, list[float]]:
    """Measure one L2BT training step and peak memory."""
    optimizer = torch.optim.Adam(
        [*model.backward_net.parameters(), *model.forward_net.parameters()],
        lr=1e-4,
    )
    model.train()
    timings = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(warmup_steps + steps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        output = model(images)
        output["loss"].backward()
        optimizer.step()
        torch.cuda.synchronize()
        if step >= warmup_steps:
            timings.append(time.perf_counter() - start)
    peak_memory = torch.cuda.max_memory_allocated() / 1024**2
    return statistics.median(timings), peak_memory, timings


def _measure_inference(
    model: L2BTModel,
    images: torch.Tensor,
    warmup_steps: int,
    steps: int,
) -> tuple[float, float, list[float]]:
    """Measure L2BT inference latency and peak memory."""
    model.eval()
    timings = []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for step in range(warmup_steps + steps):
            torch.cuda.synchronize()
            start = time.perf_counter()
            model(images)
            torch.cuda.synchronize()
            if step >= warmup_steps:
                timings.append(time.perf_counter() - start)
    peak_memory = torch.cuda.max_memory_allocated() / 1024**2
    return statistics.median(timings), peak_memory, timings


def profile(
    encoder_name: str,
    resolution: int,
    batch_size: int,
    warmup_steps: int,
    steps: int,
) -> dict[str, str | int | float]:
    """Profile one encoder/resolution pair and return measurements."""
    row: dict[str, str | int | float] = {
        "encoder_name": encoder_name,
        "resolution": resolution,
        "batch_size": batch_size,
        "status": "ok",
    }
    model = None
    try:
        model = L2BTModel(encoder_name=encoder_name).cuda()
        images = torch.randn(batch_size, 3, resolution, resolution, device="cuda")
        train_latency, train_memory, train_timings = _measure_training(
            model,
            images,
            warmup_steps=warmup_steps,
            steps=steps,
        )
        infer_latency, infer_memory, infer_timings = _measure_inference(
            model,
            images,
            warmup_steps=warmup_steps,
            steps=steps,
        )
        row.update(
            training_step_median_ms=train_latency * 1000,
            training_step_mean_ms=statistics.mean(train_timings) * 1000,
            training_peak_memory_mb=train_memory,
            inference_step_median_ms=infer_latency * 1000,
            inference_step_mean_ms=statistics.mean(infer_timings) * 1000,
            inference_images_per_second=batch_size / infer_latency,
            inference_peak_memory_mb=infer_memory,
        )
    except torch.cuda.OutOfMemoryError as exc:
        row.update(status="out_of_memory", error=str(exc).replace("\n", " "))
    finally:
        if model is not None:
            del model
        if "images" in locals():
            del images
        # The per-instance positional-embedding binding forms a cycle.
        gc.collect()
        torch.cuda.empty_cache()
    return row


def main() -> None:
    """Run the requested profiling matrix and append results to a CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", default=DEFAULT_BACKBONES)
    parser.add_argument("--resolutions", nargs="+", type=int, default=DEFAULT_RESOLUTIONS)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("runs/l2bt_dino_profile.csv"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        msg = "CUDA is required for L2BT DINO profiling."
        raise RuntimeError(msg)

    fields = [
        "encoder_name",
        "resolution",
        "batch_size",
        "status",
        "training_step_median_ms",
        "training_step_mean_ms",
        "training_peak_memory_mb",
        "inference_step_median_ms",
        "inference_step_mean_ms",
        "inference_images_per_second",
        "inference_peak_memory_mb",
        "error",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for encoder_name in args.backbones:
            for resolution in args.resolutions:
                for batch_size in args.batch_sizes:
                    result = profile(
                        encoder_name=encoder_name,
                        resolution=resolution,
                        batch_size=batch_size,
                        warmup_steps=args.warmup_steps,
                        steps=args.steps,
                    )
                    writer.writerow(result)
                    file.flush()
                    print(result, flush=True)


if __name__ == "__main__":
    main()
