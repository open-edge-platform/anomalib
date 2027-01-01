# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Map model anomaly maps back onto the original image.

Some models (e.g. Dinomaly) resize the input image and then center-crop it, so the
anomaly map they produce only covers the central part of the image. Stretching such a
map over the full image or video frame misaligns the heatmap everywhere except in the
center. The helpers below replay the geometry of the model's pre-processing transform
to find the region of the original image that the anomaly map covers, and place the map
there.
"""

from functools import lru_cache

import numpy as np
from anomalib.data.transforms import ExportableCenterCrop
from anomalib.models import AnomalibModule
from loguru import logger
from torchvision.transforms.v2 import CenterCrop, Compose, Resize, Transform

# (top, left, height, width) in original image pixels.
Region = tuple[float, float, float, float]


def _resized_size(transform: Resize, height: float, width: float) -> tuple[float, float]:
    """Return the output size of a torchvision ``Resize`` for an input of the given size."""
    size = transform.size
    if isinstance(size, int) or (isinstance(size, list | tuple) and len(size) == 1):
        # A single value resizes the shorter edge, keeping the aspect ratio.
        target = size if isinstance(size, int) else size[0]
        short, long = (height, width) if height <= width else (width, height)
        new_short, new_long = float(target), target * long / short
        if transform.max_size is not None and new_long > transform.max_size:
            new_short, new_long = transform.max_size * new_short / new_long, float(transform.max_size)
        return (new_short, new_long) if height <= width else (new_long, new_short)
    if size is None:
        # ``max_size`` only: shrink so that the longer edge fits.
        scale = min(1.0, float(transform.max_size) / max(height, width))
        return height * scale, width * scale
    return float(size[0]), float(size[1])


def get_anomaly_map_region(transform: Transform | None, image_size: tuple[int, int]) -> Region:
    """Find the region of the original image that a model's anomaly map covers.

    Only ``Resize`` and center-crop transforms change the geometry; other transforms
    (e.g. ``Normalize``) are ignored.

    Args:
        transform: The model's pre-processing transform.
        image_size: Size of the original image as ``(height, width)``.

    Returns:
        Region: ``(top, left, height, width)`` of the covered region, in original image
            pixels. Without a center crop this is the whole image.
    """
    height, width = float(image_size[0]), float(image_size[1])
    # Current image coordinates map to original ones as ``orig = offset + coord * scale``.
    top, left, scale_y, scale_x = 0.0, 0.0, 1.0, 1.0

    transforms = transform.transforms if isinstance(transform, Compose) else [transform] if transform else []
    for t in transforms:
        if isinstance(t, Resize):
            new_height, new_width = _resized_size(t, height, width)
            scale_y *= height / new_height
            scale_x *= width / new_width
            height, width = new_height, new_width
        elif isinstance(t, CenterCrop | ExportableCenterCrop):
            size = t.size
            crop_height, crop_width = (size, size) if isinstance(size, int) else (size[0], size[-1])
            # Same rounding as torchvision's center crop.
            top += round((height - crop_height) / 2.0) * scale_y
            left += round((width - crop_width) / 2.0) * scale_x
            height, width = float(crop_height), float(crop_width)

    return top, left, height * scale_y, width * scale_x


def place_anomaly_map(anomaly_map: np.ndarray, image_size: tuple[int, int], region: Region) -> np.ndarray:
    """Place an anomaly map in its region of a canvas with the image's aspect ratio.

    The canvas keeps roughly the anomaly map's own resolution (it is not upscaled to
    the full image size), so resizing it to the image size aligns it with the image.
    Pixels outside the region are zero, so a heatmap built from the result is
    transparent where the model did not see the image. If the region is the whole
    image, the anomaly map is returned unchanged.

    Args:
        anomaly_map: 2D anomaly map produced by the model.
        image_size: Size of the original image as ``(height, width)``.
        region: ``(top, left, height, width)`` from :func:`get_anomaly_map_region`.

    Returns:
        np.ndarray: Anomaly map aligned with the original image when resized to it.
    """
    image_height, image_width = image_size
    top, left, height, width = region
    if (round(top), round(left), round(height), round(width)) == (0, 0, image_height, image_width):
        return anomaly_map

    # Canvas pixels per original image pixel, chosen to keep the map's resolution.
    map_height, map_width = anomaly_map.shape[:2]
    scale_y, scale_x = map_height / height, map_width / width
    canvas = np.zeros((max(round(image_height * scale_y), 1), max(round(image_width * scale_x), 1)), anomaly_map.dtype)
    y0, x0 = round(top * scale_y), round(left * scale_x)

    # Clip in case the crop extends beyond the image (the crop pads in that case).
    rows = slice(max(y0, 0), min(y0 + map_height, canvas.shape[0]))
    cols = slice(max(x0, 0), min(x0 + map_width, canvas.shape[1]))
    if rows.stop > rows.start and cols.stop > cols.start:
        canvas[rows, cols] = anomaly_map[rows.start - y0 : rows.stop - y0, cols.start - x0 : cols.stop - x0]
    return canvas


@lru_cache(maxsize=32)
def get_default_transform(architecture: str) -> Transform | None:
    """Return the default pre-processing transform of a model architecture.

    Anomalib Studio trains models with their default pre-processor, so this matches the
    transform built into the exported model. Returns ``None`` if it cannot be resolved.
    """
    name = architecture.replace("_", "").lower()
    model_class = next((cls for cls in AnomalibModule.__subclasses__() if cls.__name__.lower() == name), None)
    if model_class is None:
        logger.debug(f"Unknown model architecture: {architecture}")
        return None
    try:
        pre_processor = model_class.configure_pre_processor()
    except Exception as e:
        logger.debug(f"Could not resolve the pre-processing transform for {architecture}: {e}")
        return None
    return getattr(pre_processor, "transform", None)
