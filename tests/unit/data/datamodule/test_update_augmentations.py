# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the _update_subset_augmentations method in AnomalibDataModule."""

import logging

import pytest
import torch
from torchvision.transforms.v2 import (
    Compose,
    InterpolationMode,
    Normalize,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    Resize,
)
from torchvision.tv_tensors import Image, Mask

from anomalib.data import AnomalibDataModule, AnomalibDataset
from anomalib.data.transforms import SquarePad


class DummyDataset(AnomalibDataset):
    """Dummy dataset class for testing."""

    def __init__(self) -> None:
        pass


class TestUpdateAugmentations:
    """Tests for the _update_subset_augmentations method in AnomalibDataModule."""

    @staticmethod
    def test_conflicting_shape(caplog: pytest.LogCaptureFixture) -> None:
        """Test that a warning is logged if resize shapes mismatch."""
        dataset = DummyDataset()
        model_transform = Resize((224, 224))
        augmentations = Resize((256, 256))

        with caplog.at_level(logging.WARNING):
            AnomalibDataModule._update_subset_augmentations(dataset, augmentations, model_transform=model_transform)  # noqa: SLF001
        # check if a warning was logged
        assert any(record.levelname == "WARNING" for record in caplog.records)
        assert "Conflicting resize shape" in caplog.text
        # check if augmentations were overwritten by model transform
        assert dataset.augmentations == model_transform

    @staticmethod
    def test_conflicting_interpolation(caplog: pytest.LogCaptureFixture) -> None:
        """Test that a warning is logged if interpolation methods mismatch."""
        dataset = DummyDataset()
        model_transform = Resize((224, 224), interpolation=InterpolationMode.BILINEAR)
        augmentations = Resize((224, 224), interpolation=InterpolationMode.NEAREST)

        with caplog.at_level(logging.WARNING):
            AnomalibDataModule._update_subset_augmentations(dataset, augmentations, model_transform=model_transform)  # noqa: SLF001
        # check if a warning was logged
        assert any(record.levelname == "WARNING" for record in caplog.records)
        assert "Conflicting interpolation method" in caplog.text
        # check if augmentations were overwritten by model transform
        assert dataset.augmentations == model_transform

    @staticmethod
    def test_conflicting_antialias(caplog: pytest.LogCaptureFixture) -> None:
        """Test that a warning is logged if antialiasing setting mismatch."""
        dataset = DummyDataset()
        model_transform = Resize((224, 224), antialias=True)
        augmentations = Resize((224, 224), antialias=False)

        with caplog.at_level(logging.WARNING):
            AnomalibDataModule._update_subset_augmentations(dataset, augmentations, model_transform=model_transform)  # noqa: SLF001
        # check if a warning was logged
        assert any(record.levelname == "WARNING" for record in caplog.records)
        assert "Conflicting antialiasing setting" in caplog.text
        # check if augmentations were overwritten by model transform
        assert dataset.augmentations == model_transform

    @staticmethod
    def test_augmentations_as_compose() -> None:
        """Test that the Resize transform is added to the augmentations if augmentations is a Compose object."""
        dataset = DummyDataset()
        model_transform = Resize((224, 224))
        augmentations = Compose([RandomHorizontalFlip(), RandomVerticalFlip()])

        AnomalibDataModule._update_subset_augmentations(dataset, augmentations, model_transform=model_transform)  # noqa: SLF001
        assert dataset.augmentations.transforms[-1] == model_transform

    @staticmethod
    def test_augmentations_as_transform() -> None:
        """Test that the Resize transform is added to the augmentations if augmentations is a single transform."""
        dataset = DummyDataset()
        model_transform = Resize((224, 224))
        augmentations = RandomHorizontalFlip()

        AnomalibDataModule._update_subset_augmentations(dataset, augmentations, model_transform=model_transform)  # noqa: SLF001
        assert dataset.augmentations.transforms[-1] == model_transform

    @staticmethod
    def test_model_transform_as_compose() -> None:
        """Test that the Resize transform is added to the augmentations if model_transform is a Compose object."""
        dataset = DummyDataset()
        model_transform = Compose([Resize(224, 224), Normalize(mean=[0.5, 0.5, 0.5], std=[1.0, 1.0, 1.0])])
        augmentations = Compose([RandomHorizontalFlip(), RandomVerticalFlip()])

        AnomalibDataModule._update_subset_augmentations(dataset, augmentations, model_transform=model_transform)  # noqa: SLF001
        assert dataset.augmentations.transforms[-1] == model_transform.transforms[0]

    @staticmethod
    def test_square_pad_before_resize_is_kept() -> None:
        """Non-square samples are padded before resizing, matching the model transform instead of being stretched."""
        dataset = DummyDataset()
        square_pad, resize = SquarePad(), Resize((8, 8))
        model_transform = Compose([square_pad, resize, Normalize(mean=[0.5, 0.5, 0.5], std=[1.0, 1.0, 1.0])])
        image = Image(torch.rand(3, 4, 8))
        mask = Mask(torch.ones(4, 8, dtype=torch.uint8))

        AnomalibDataModule._update_subset_augmentations(dataset, augmentations=None, model_transform=model_transform)  # noqa: SLF001
        new_image, new_mask = dataset.augmentations(image, mask)

        torch.testing.assert_close(new_image, resize(square_pad(image)))
        assert not new_mask[0].any()
        assert not new_mask[-1].any()

    @staticmethod
    def test_no_model_transforms() -> None:
        """Test that the augmentations are added but not modified if model_transform is None."""
        dataset = DummyDataset()
        augmentations = Compose([RandomHorizontalFlip(), RandomVerticalFlip()])

        AnomalibDataModule._update_subset_augmentations(dataset, augmentations, model_transform=None)  # noqa: SLF001
        assert dataset.augmentations == augmentations

    @staticmethod
    def test_no_augmentations() -> None:
        """Test that the model_transform resize is added to the augmentations if augmentations is None."""
        dataset = DummyDataset()
        model_transform = Resize((224, 224))

        AnomalibDataModule._update_subset_augmentations(dataset, augmentations=None, model_transform=model_transform)  # noqa: SLF001
        assert dataset.augmentations == model_transform
