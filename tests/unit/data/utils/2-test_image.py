# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for image utils."""

from collections.abc import Callable
from pathlib import Path

import pytest
import tifffile
from pytest_mock import MockerFixture

from anomalib.data.utils.image import Image, get_image_filenames, np, read_image, read_mask, torch


class TestGetImageFilenames:
    """Tests for ``get_image_filenames`` function."""

    @staticmethod
    def test_existing_image_file(mvtecad_path: Path) -> None:
        """Test ``get_image_filenames`` returns the correct path for an existing image file."""
        image_path = mvtecad_path / "dummy/train/good/000.png"
        image_filenames = get_image_filenames(image_path)
        assert image_filenames == [image_path.resolve()]

    @staticmethod
    def test_existing_image_directory(mvtecad_path: Path) -> None:
        """Test ``get_image_filenames`` returns the correct image filenames from an existing directory."""
        directory_path = mvtecad_path / "dummy/train/good"
        image_filenames = get_image_filenames(directory_path)
        expected_filenames = [(directory_path / f"{i:03d}.png").resolve() for i in range(5)]
        assert set(image_filenames) == set(expected_filenames)

    @staticmethod
    def test_nonexistent_image_file() -> None:
        """Test ``get_image_filenames`` raises FileNotFoundError for a nonexistent image file."""
        with pytest.raises(FileNotFoundError):
            get_image_filenames("009.tiff")

    @staticmethod
    def test_nonexistent_image_directory() -> None:
        """Test ``get_image_filenames`` raises FileNotFoundError for a nonexistent image directory."""
        with pytest.raises(FileNotFoundError):
            get_image_filenames("nonexistent_directory")

    @staticmethod
    def test_non_image_file(dataset_path: Path, make_dummy_dataset: Callable[[str], Path]) -> None:
        """Test ``get_image_filenames`` raises ValueError for a non-image file."""
        make_dummy_dataset("avenue")
        filename = dataset_path / "avenue/ground_truth_demo/testing_label_mask/1_label.mat"
        with pytest.raises(ValueError, match=r"``filename`` is not an image file*"):
            get_image_filenames(filename)


class TestReadMask:
    """Tests for ``read_mask`` function."""

    @staticmethod
    def test_mask_conversion_as_numpy(mocker: MockerFixture) -> None:
        """Test that the function correctly converts the image to a numpy array."""
        # Sample image: [[0, 236], [255, 0]]
        mocker.patch(
            "anomalib.data.utils.image.Image.open",
            return_value=Image.fromarray(np.array([[0, 236], [255, 0]], dtype=np.uint8)),
        )

        # Mocks are setup, call function to test!
        result = read_mask("dummy_path.png", as_tensor=False)

        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, np.array([[0, 236], [255, 0]]))

    @staticmethod
    def test_mask_conversion_as_tensor(mocker: MockerFixture) -> None:
        """Test that the function correctly converts the image to a tensor (normalized to 0, 1).

        Test cases:
        - Value 0 remains non-anomalous (0)
        - Value 236 (>0) becomes anomalous (1)
        - Value 255 becomes anomalous (1)
        """
        mocker.patch(
            "anomalib.data.utils.image.Image.open",
            return_value=Image.fromarray(np.array([[0, 236], [255, 0]], dtype=np.uint8)),
        )
        result = read_mask("dummy_path.png", as_tensor=True)

        assert isinstance(result, torch.Tensor)
        assert result.dtype == torch.uint8
        assert torch.equal(result, torch.tensor([[0, 1], [1, 0]], dtype=torch.uint8))


class TestReadImage:
    """Tests for ``read_image`` function."""

    @staticmethod
    def test_read_16bit_tiff(tmp_path: Path) -> None:
        """Test ``read_image`` correctly reads 16-bit grayscale TIFF without losing precision."""
        test_file = tmp_path / "test_16bit.tiff"
        data_16bit = np.array([[0, 32767], [65535, 0]], dtype=np.uint16)
        tifffile.imwrite(test_file, data_16bit)

        img_np = read_image(test_file, as_tensor=False)
        assert img_np.shape == (2, 2, 3)
        assert img_np.dtype == np.float32

        # Verify min/max scaling
        np.testing.assert_allclose(img_np[0, 1], np.full(3, 32767 / 65535, dtype=np.float32), rtol=0, atol=1e-6)
        assert np.isclose(img_np.max(), 1.0)
        assert np.isclose(img_np.min(), 0.0)

        img_tensor = read_image(test_file, as_tensor=True)
        assert img_tensor.shape == (3, 2, 2)
        assert img_tensor.dtype == torch.float32
        torch.testing.assert_close(
            img_tensor[:, 0, 1],
            torch.full((3,), 32767 / 65535, dtype=torch.float32),
            rtol=0,
            atol=1e-6,
        )
        assert torch.isclose(img_tensor.max(), torch.tensor(1.0))

    @staticmethod
    @pytest.mark.parametrize(
        ("orientation", "expected"),
        [
            (1, [[0, 40, 70], [100, 140, 220]]),
            (2, [[70, 40, 0], [220, 140, 100]]),
            (3, [[220, 140, 100], [70, 40, 0]]),
            (4, [[100, 140, 220], [0, 40, 70]]),
            (5, [[0, 100], [40, 140], [70, 220]]),
            (6, [[100, 0], [140, 40], [220, 70]]),
            (7, [[220, 70], [140, 40], [100, 0]]),
            (8, [[70, 220], [40, 140], [0, 100]]),
        ],
    )
    def test_read_16bit_tiff_orientation(
        tmp_path: Path,
        orientation: int,
        expected: list[list[int]],
    ) -> None:
        """Test ``read_image`` applies the TIFF Orientation tag, as the Pillow path does."""
        test_file = tmp_path / f"orientation_{orientation}.tiff"
        stored = np.array([[0, 40, 70], [100, 140, 220]], dtype=np.uint16)
        tifffile.imwrite(
            test_file,
            stored,
            photometric="minisblack",
            extratags=[(274, "H", 1, orientation, False)],
            metadata=None,
            compression="deflate",
        )

        img = read_image(test_file, as_tensor=False)

        expected_np = np.array(expected, dtype=np.float32) / 65535.0
        assert img.shape == (*expected_np.shape, 3)
        for channel in range(3):
            np.testing.assert_allclose(img[..., channel], expected_np, rtol=0, atol=1e-6)

    @staticmethod
    def test_read_16bit_tiff_matches_pillow_path(tmp_path: Path) -> None:
        """Test a 16-bit TIFF decodes to the same pixels as its 8-bit Pillow counterpart."""
        # Multiples of 257 so the 8-bit counterpart carries exactly the same values.
        stored = np.array([[0, 10280, 17990], [25700, 35980, 56540]], dtype=np.uint16)
        orientation = 6
        extra = [(274, "H", 1, orientation, False)]
        tiff_16bit = tmp_path / "orientation_16bit.tiff"
        tiff_8bit = tmp_path / "orientation_8bit.tiff"
        tifffile.imwrite(
            tiff_16bit,
            stored,
            photometric="minisblack",
            extratags=extra,
            metadata=None,
            compression="deflate",
        )
        tifffile.imwrite(
            tiff_8bit,
            (stored // 257).astype(np.uint8),
            photometric="minisblack",
            extratags=extra,
            metadata=None,
            compression="deflate",
        )

        high_bit_depth = read_image(tiff_16bit, as_tensor=False)
        pillow_path = read_image(tiff_8bit, as_tensor=False)

        assert high_bit_depth.shape == pillow_path.shape
        np.testing.assert_allclose(high_bit_depth, pillow_path, rtol=0, atol=1e-6)

    @staticmethod
    def test_read_planar_rgb_tiff(tmp_path: Path) -> None:
        """Test ``read_image`` returns channel-last data for planar 16-bit RGB TIFFs."""
        test_file = tmp_path / "planar.tiff"
        data = np.zeros((3, 4, 5), dtype=np.uint16)
        data[0] = 65535
        tifffile.imwrite(test_file, data, photometric="rgb", planarconfig="separate")

        img = read_image(test_file, as_tensor=True)
        assert img.shape == (3, 4, 5)
        assert torch.all(img[0] == 1.0)
        assert torch.all(img[1:] == 0.0)

    @staticmethod
    def test_read_bilevel_tiff(tmp_path: Path) -> None:
        """Test ``read_image`` reads bilevel TIFFs through Pillow."""
        test_file = tmp_path / "bilevel.tiff"
        tifffile.imwrite(test_file, np.array([[True, False], [False, True]]))

        img = read_image(test_file)
        assert img.shape == (2, 2, 3)
        # tifffile writes booleans as MINISWHITE, so True decodes to black.
        np.testing.assert_allclose(img[0, 0], 0.0)
        np.testing.assert_allclose(img[0, 1], 1.0)

    @staticmethod
    def test_read_cmyk_tiff(tmp_path: Path) -> None:
        """Test ``read_image`` keeps photometric conversion for CMYK TIFFs."""
        test_file = tmp_path / "cmyk.tiff"
        tifffile.imwrite(test_file, np.zeros((2, 2, 4), dtype=np.uint8), photometric="separated")

        np.testing.assert_allclose(read_image(test_file), 1.0)

    @staticmethod
    def test_read_negative_float_tiff(tmp_path: Path) -> None:
        """Test ``read_image`` bounds float TIFFs with negative values to [0, 1]."""
        test_file = tmp_path / "negative.tiff"
        tifffile.imwrite(test_file, np.array([[-1.0, 0.0, 1.0]], dtype=np.float32))

        img = read_image(test_file)
        assert img.min() == 0.0
        assert img.max() == 1.0

    @staticmethod
    def test_read_32bit_tiff(tmp_path: Path) -> None:
        """Test ``read_image`` correctly reads 32-bit float grayscale TIFF."""
        test_file = tmp_path / "test_32bit.tiff"
        data_32bit = np.array([[0.0, 0.5], [1.0, 0.0]], dtype=np.float32)
        tifffile.imwrite(test_file, data_32bit)

        img_np = read_image(test_file, as_tensor=False)
        assert img_np.shape == (2, 2, 3)
        assert img_np.dtype == np.float32
        assert np.isclose(img_np.max(), 1.0)
        assert np.isclose(img_np.min(), 0.0)
