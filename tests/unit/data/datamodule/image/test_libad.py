# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit Tests - LIBAD Datamodule."""

from collections.abc import Callable
from pathlib import Path

import pytest
from pytest_mock import MockerFixture
from torchvision.transforms.v2 import Resize

from anomalib.data import LIBAD
from anomalib.data.datasets.image.libad import LIBADDataset
from tests.unit.data.datamodule.base.image import _TestAnomalibImageDatamodule


class TestLIBAD(_TestAnomalibImageDatamodule):
    """LIBAD Datamodule Unit Tests."""

    @staticmethod
    @pytest.mark.parametrize("category", ["1_wrinklng", "../outside"])
    def test_invalid_category_before_download(tmp_path: Path, mocker: MockerFixture, category: str) -> None:
        """Reject invalid categories before checking authentication or downloading."""
        download = mocker.patch("anomalib.data.datamodules.image.libad.hf_hub_download")
        token = mocker.patch("anomalib.data.datamodules.image.libad.get_token")
        datamodule = LIBAD(root=tmp_path, category=category)

        with pytest.raises(ValueError, match="Unknown category"):
            datamodule.prepare_data()

        download.assert_not_called()
        token.assert_not_called()

    @staticmethod
    def test_download_pinned_revision(tmp_path: Path, mocker: MockerFixture) -> None:
        """Download a fixed revision and extract it without network access."""
        mocker.patch("anomalib.data.datamodules.image.libad.module_available", return_value=True)
        mocker.patch("anomalib.data.datamodules.image.libad.get_token", return_value="test-token")
        download = mocker.patch(
            "anomalib.data.datamodules.image.libad.hf_hub_download",
            return_value=str(tmp_path / "LIBAD.zip"),
        )
        extract = mocker.patch("anomalib.data.datamodules.image.libad.extract")

        LIBAD(root=tmp_path).prepare_data()

        assert download.call_args.kwargs["revision"] == "1f4c5f4dbef3b6bb3c122a2340dff5b19014bf74"
        extract.assert_called_once()

    @pytest.fixture()
    @staticmethod
    def datamodule(dataset_path: Path, make_dummy_dataset: Callable[[str], Path]) -> LIBAD:
        """Create and return a LIBAD datamodule."""
        make_dummy_dataset("libad")
        datamodule_ = LIBAD(
            root=dataset_path / "libad",
            category="1_wrinkling",
            modality="A",
            train_batch_size=4,
            eval_batch_size=4,
            augmentations=Resize((256, 256)),
            test_split_ratio=0.2,
        )

        datamodule_.prepare_data()
        datamodule_.setup()

        return datamodule_

    @pytest.fixture()
    @staticmethod
    def fxt_data_config_path() -> str:
        """Return the path to the test data config."""
        return "examples/configs/data/libad.yaml"


def _make_libad_category(root: Path) -> Path:
    """Create a minimal LIBAD category with one normal and one anomalous image."""
    category = root / "1_wrinkling"
    for label in ("normal", "anomaly"):
        (category / label).mkdir(parents=True)
        (category / label / f"{label}A.tiff").touch()
    return category


@pytest.mark.parametrize(("split", "label"), [("train", "normal"), ("test", "anomaly")])
def test_dataset_split_selection(tmp_path: Path, split: str, label: str) -> None:
    """Select normal images for train and anomalous images for test."""
    _make_libad_category(tmp_path)
    samples = LIBADDataset(root=tmp_path, category="1_wrinkling", split=split).samples
    assert samples.label.tolist() == [label]


def test_dataset_rejects_category_symlink_escape(tmp_path: Path) -> None:
    """Reject a category directory that links outside the dataset root."""
    _make_libad_category(tmp_path / "outside")
    root = tmp_path / "root"
    root.mkdir()
    (root / "1_wrinkling").symlink_to(tmp_path / "outside" / "1_wrinkling")

    with pytest.raises(ValueError, match="outside"):
        LIBADDataset(root=root, category="1_wrinkling")


def test_dataset_rejects_image_symlink_escape(tmp_path: Path) -> None:
    """Reject discovered images that link outside the category directory."""
    category = _make_libad_category(tmp_path / "root")
    secret = tmp_path / "secretA.tiff"
    secret.touch()
    (category / "normal" / "linkA.tiff").symlink_to(secret)

    with pytest.raises(ValueError, match="outside"):
        LIBADDataset(root=tmp_path / "root", category="1_wrinkling")


def test_move_category_rejects_unknown_name(tmp_path: Path) -> None:
    """Reject an archive entry whose name is not a known category."""
    root = tmp_path / "root"
    root.mkdir()
    item = tmp_path / "not_a_category"
    item.mkdir()

    with pytest.raises(FileNotFoundError, match="Unexpected entry"):
        LIBAD(root=root)._move_category(item)  # noqa: SLF001


def test_move_category_skips_existing_symlink_destination(tmp_path: Path) -> None:
    """Skip installing into a destination name that is already a symlink, instead of following it."""
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "1_wrinkling").symlink_to(outside)

    item = tmp_path / "1_wrinkling"
    item.mkdir()

    LIBAD(root=root)._move_category(item)  # noqa: SLF001

    assert item.is_dir()  # left untouched, not moved into the symlink
    assert list(outside.iterdir()) == []  # nothing was written outside root


def test_move_category_skips_broken_symlink_destination(tmp_path: Path) -> None:
    """Skip a destination name that is a dangling symlink rather than replacing it blindly."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "1_wrinkling").symlink_to(tmp_path / "does_not_exist")

    item = tmp_path / "1_wrinkling"
    item.mkdir()

    LIBAD(root=root)._move_category(item)  # noqa: SLF001

    assert item.is_dir()
    assert (root / "1_wrinkling").is_symlink()


def test_move_category_skips_existing_directory_instead_of_nesting(tmp_path: Path) -> None:
    """Skip an already-installed category instead of nesting a re-download inside it."""
    root = tmp_path / "root"
    (root / "1_wrinkling").mkdir(parents=True)
    (root / "1_wrinkling" / "normal").mkdir()

    item = tmp_path / "1_wrinkling"
    (item / "anomaly").mkdir(parents=True)

    LIBAD(root=root)._move_category(item)  # noqa: SLF001

    # the pre-existing install is untouched, and the re-download was not nested inside it
    assert {p.name for p in (root / "1_wrinkling").iterdir()} == {"normal"}
