# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit Tests - ShanghaiTech Datamodule."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture
from torchvision.transforms.v2 import Resize

from anomalib.data import ShanghaiTech
from anomalib.data.datasets.video.shanghaitech import ShanghaiTechTestClipsIndexer
from tests.unit.data.datamodule.base.video import _TestAnomalibVideoDatamodule


@pytest.mark.parametrize("clip_length", [1, 3])
@pytest.mark.parametrize("order", ["C", "F"])
def test_get_mask_uses_memory_mapping(tmp_path: Path, mocker: MockerFixture, clip_length: int, order: str) -> None:
    """Read the second clip without loading the full mask array or dropping the time dimension."""
    masks = np.eye(5, 6, dtype=np.uint8).reshape(5, 2, 3)
    mask_path = tmp_path / "01_0014.npy"
    np.save(mask_path, masks.copy(order=order))
    for i in range(len(masks)):
        (tmp_path / f"{i:06}.jpg").touch()
    indexer = ShanghaiTechTestClipsIndexer(
        video_paths=[str(tmp_path)],
        mask_paths=[str(mask_path)],
        clip_length_in_frames=clip_length,
        frames_between_clips=2,
    )
    load = mocker.spy(np, "load")

    clip = indexer.get_mask(1)

    load.assert_called_once_with(str(mask_path), mmap_mode="r")
    torch.testing.assert_close(clip, torch.from_numpy(masks[2 : 2 + clip_length]), check_stride=True)


class TestShanghaiTech(_TestAnomalibVideoDatamodule):
    """ShanghaiTech Datamodule Unit Tests."""

    @pytest.fixture()
    @staticmethod
    def clip_length_in_frames() -> int:
        """Return the number of frames in each clip."""
        return 2

    @pytest.fixture()
    @staticmethod
    def datamodule(
        dataset_path: Path,
        make_dummy_dataset: Callable[[str], Path],
        clip_length_in_frames: int,
    ) -> ShanghaiTech:
        """Create and return a Shanghai datamodule."""
        make_dummy_dataset("shanghaitech")
        datamodule_ = ShanghaiTech(
            root=dataset_path / "shanghaitech",
            scene=1,
            clip_length_in_frames=clip_length_in_frames,
            train_batch_size=4,
            eval_batch_size=4,
            num_workers=0,
            augmentations=Resize((256, 256)),
        )

        datamodule_.prepare_data()
        datamodule_.setup()

        return datamodule_

    @pytest.fixture()
    @staticmethod
    def fxt_data_config_path() -> str:
        """Return the path to the test data config."""
        return "examples/configs/data/shanghaitech.yaml"
