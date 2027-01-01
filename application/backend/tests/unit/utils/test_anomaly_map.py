# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import cv2
import numpy as np
import pytest
import torch
from anomalib.data.transforms import ExportableCenterCrop
from torchvision.transforms.v2 import CenterCrop, Compose, Normalize, Resize

from utils.anomaly_map import get_anomaly_map_region, get_default_transform, place_anomaly_map

NORMALIZE = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class TestGetAnomalyMapRegion:
    @pytest.mark.parametrize(
        "transform",
        [None, Resize((256, 256)), Compose([Resize((256, 256), antialias=True), NORMALIZE])],
    )
    def test_without_crop_covers_whole_image(self, transform) -> None:
        assert get_anomaly_map_region(transform, (480, 640)) == (0.0, 0.0, 480.0, 640.0)

    @pytest.mark.parametrize("crop", [CenterCrop(392), ExportableCenterCrop(392)])
    def test_resize_then_center_crop(self, crop) -> None:
        # Dinomaly's default: resize to 448x448, then center-crop 392x392.
        transform = Compose([Resize((448, 448)), crop, NORMALIZE])

        top, left, height, width = get_anomaly_map_region(transform, (896, 1344))

        # The crop keeps 392/448 of each side, centered: 28 px border at 448 px.
        assert (top, left) == pytest.approx((28 * 2, 28 * 3))
        assert (height, width) == pytest.approx((392 * 2, 392 * 3))

    def test_resize_shorter_edge(self) -> None:
        transform = Compose([Resize(100), CenterCrop(100)])

        top, left, height, width = get_anomaly_map_region(transform, (200, 400))

        # Shorter edge 200 -> 100 (x0.5), so 100x200; the crop keeps the middle 100x100.
        assert (top, left, height, width) == pytest.approx((0, 100, 200, 200))

    def test_matches_torchvision_crop(self) -> None:
        """The region holds exactly the pixels that the real transform keeps."""
        height, width = 120, 160
        image = torch.arange(height * width, dtype=torch.float32).reshape(1, 1, height, width)
        transform = Compose([Resize((80, 80), antialias=False), CenterCrop(60)])

        top, left, region_h, region_w = get_anomaly_map_region(transform, (height, width))
        expected = Resize((60, 60), antialias=False)(
            image[..., round(top) : round(top + region_h), round(left) : round(left + region_w)]
        )

        assert torch.allclose(transform(image), expected)


class TestPlaceAnomalyMap:
    def test_whole_image_region_returns_map_unchanged(self) -> None:
        anomaly_map = np.random.default_rng(0).random((64, 64), dtype=np.float32)

        assert place_anomaly_map(anomaly_map, (480, 640), (0.0, 0.0, 480.0, 640.0)) is anomaly_map

    def test_places_map_in_cropped_region(self) -> None:
        anomaly_map = np.ones((392, 392), dtype=np.float32)
        image_size = (896, 1344)
        region = get_anomaly_map_region(Compose([Resize((448, 448)), CenterCrop(392)]), image_size)

        placed = place_anomaly_map(anomaly_map, image_size, region)
        # Resizing the result to the image, as the overlay does, gives an aligned map.
        aligned = cv2.resize(placed, (image_size[1], image_size[0]), interpolation=cv2.INTER_NEAREST)

        assert placed.shape == (448, 448)
        assert aligned[: 28 * 2 - 1].max() == 0
        assert aligned[-(28 * 2 - 1) :].max() == 0
        assert aligned[:, : 28 * 3 - 1].max() == 0
        assert aligned[:, -(28 * 3 - 1) :].max() == 0
        assert aligned[28 * 2 + 1 : -(28 * 2 + 1), 28 * 3 + 1 : -(28 * 3 + 1)].min() == 1

    def test_hot_spot_lands_on_the_right_image_pixel(self) -> None:
        image_size = (896, 1344)
        transform = Compose([Resize((448, 448)), CenterCrop(392)])
        region = get_anomaly_map_region(transform, image_size)
        # A hot spot at the top-left corner of the model's (cropped) input...
        anomaly_map = np.zeros((392, 392), dtype=np.float32)
        anomaly_map[0, 0] = 1.0

        placed = place_anomaly_map(anomaly_map, image_size, region)
        aligned = cv2.resize(placed, (image_size[1], image_size[0]), interpolation=cv2.INTER_NEAREST)
        y, x = np.argwhere(aligned == 1.0)[0]

        # ...is at the crop's top-left corner in the original image, not at (0, 0).
        assert (y, x) == (28 * 2, 28 * 3)


class TestGetDefaultTransform:
    def test_dinomaly_center_crops(self) -> None:
        transform = get_default_transform("dinomaly")

        assert transform is not None
        assert get_anomaly_map_region(transform, (448, 448)) == pytest.approx((28, 28, 392, 392))

    def test_unknown_architecture_returns_none(self) -> None:
        assert get_default_transform("not_a_model") is None
