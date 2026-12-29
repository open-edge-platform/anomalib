# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Example showing how to use your own dataset with Anomalib.

This example demonstrates how to use a custom folder dataset where images
are organized in a specific directory structure.
"""

from pathlib import Path

from anomalib.data import Folder

# 1. Basic usage with a train/test layout:
# - train/good: Normal (good) training images
# - test/good: Normal test images
# - test/defect: Anomalous test images
datamodule = Folder(
    name="my_dataset",
    root=Path("./datasets/my_dataset"),
    normal_dir="train/good",
    normal_test_dir="test/good",
    abnormal_dir="test/defect",
)

# 2. Custom Directory Structure
# For a different directory structure:
# my_dataset/
# ├── train/
# │   └── normal/         # Normal training images
# └── test/
#     ├── normal/         # Normal test images
#     └── anomaly/        # Anomalous test images
datamodule = Folder(
    name="my_dataset",
    root=Path("./datasets/my_dataset"),
    normal_dir="train/normal",
    normal_test_dir="test/normal",
    abnormal_dir="test/anomaly",
    train_batch_size=32,
    eval_batch_size=32,
    num_workers=8,
)

# By default, Folder splits validation samples from the test set.
