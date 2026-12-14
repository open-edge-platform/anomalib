# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the D1Ad lightning model."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image

from anomalib import LearningType
from anomalib.data import ImageBatch
from anomalib.models import D1Ad, get_model


def _setup(model: D1Ad, datamodule: object | None) -> D1Ad:
    model._trainer = SimpleNamespace(datamodule=datamodule)  # noqa: SLF001
    model.setup("test")
    return model


def _datamodule(tmp_path: Path, n_images: int, category: str | None = "metal_nut") -> SimpleNamespace:
    paths = []
    for i in range(n_images):
        path = tmp_path / f"{i:03}.png"
        Image.new("RGB", (8, 8), (i, 0, 0)).save(path)
        paths.append(path)
    train_data = SimpleNamespace(samples=SimpleNamespace(image_path=paths))
    return SimpleNamespace(category=category, train_data=train_data)


def test_get_model_resolves() -> None:
    """D1Ad is discoverable by snake and pascal case name."""
    assert isinstance(get_model("D1Ad"), D1Ad)
    assert isinstance(get_model("d1_ad"), D1Ad)


def test_learning_type_and_trainer_arguments() -> None:
    """k_shot selects zero-/few-shot; no trainer arguments."""
    assert D1Ad().learning_type is LearningType.ZERO_SHOT
    assert D1Ad(k_shot=2).learning_type is LearningType.FEW_SHOT
    assert D1Ad().trainer_arguments == {}


def test_no_download_on_init() -> None:
    """Creating the model does not load weights."""
    assert D1Ad().client.model is None


def test_question_zero_shot_uses_category(tmp_path: Path) -> None:
    """Zero-shot question names the datamodule category with spaces."""
    model = _setup(D1Ad(), _datamodule(tmp_path, 0))
    assert model.question == "Does this picture of a metal nut show a defect or anomaly?"


def test_question_few_shot(tmp_path: Path) -> None:
    """Few-shot question says how many normal pictures come first."""
    model = _setup(D1Ad(k_shot=2), _datamodule(tmp_path, 5))
    assert model.question == (
        "The first 2 pictures show normal metal nut samples. Does the last picture show a defect or anomaly?"
    )


def test_question_without_category(tmp_path: Path) -> None:
    """A datamodule without a category falls back to "object"; class_name overrides both."""
    assert _setup(D1Ad(), _datamodule(tmp_path, 0, category=None)).question.endswith(
        "a object show a defect or anomaly?",
    )
    assert "a bolt show" in _setup(D1Ad(class_name="bolt"), _datamodule(tmp_path, 0)).question


def test_reuse_on_another_category(tmp_path: Path) -> None:
    """Reusing one model on a second datamodule picks up its category and references."""
    model = D1Ad(k_shot=1)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = _datamodule(tmp_path / "a", 3, category="bottle")
    second = _datamodule(tmp_path / "b", 3, category="metal_nut")
    for path in second.train_data.samples.image_path:
        Image.new("RGB", (8, 8), (0, 200, 0)).save(path)

    _setup(model, first)
    first_refs = [image.tobytes() for image in model.references]
    _setup(model, second)

    assert "normal metal nut samples" in model.question
    assert [image.tobytes() for image in model.references] != first_refs


def test_reference_sampling_is_seeded(tmp_path: Path) -> None:
    """Same seed gives the same references; another seed gives others."""
    datamodule = _datamodule(tmp_path, 10)

    def refs(seed: int) -> list[bytes]:
        return [image.tobytes() for image in _setup(D1Ad(k_shot=3, seed=seed), datamodule).references]

    assert len(refs(42)) == 3
    assert refs(42) == refs(42)
    assert refs(42) != refs(0)


def test_k_shot_larger_than_train_set_raises(tmp_path: Path) -> None:
    """Asking for more references than training images fails clearly."""
    with pytest.raises(ValueError, match="k_shot=5"):
        _setup(D1Ad(k_shot=5), _datamodule(tmp_path, 3))


def test_k_shot_without_train_data_raises() -> None:
    """Few-shot without a datamodule (e.g. plain predict) fails clearly."""
    with pytest.raises(ValueError, match="k_shot=1"):
        _setup(D1Ad(k_shot=1), None)


def test_test_step_sets_raw_scores(tmp_path: Path) -> None:
    """pred_score is d1's P(yes) unchanged and no anomaly map is produced."""
    model = _setup(D1Ad(), _datamodule(tmp_path, 2))
    model.client = MagicMock()
    model.client.score.return_value = [0.9, 0.2]
    paths = [str(path) for path in sorted(tmp_path.glob("*.png"))]
    batch = ImageBatch(image=torch.rand(2, 3, 8, 8), image_path=paths)

    out = model.test_step(batch)

    assert torch.allclose(out.pred_score, torch.tensor([0.9, 0.2]))
    assert out.anomaly_map is None
    assert model.client.score.call_args.args[2] == model.question


def test_post_processor_fixed_threshold() -> None:
    """The default post-processor keeps raw scores and thresholds them at ``threshold``."""
    post_processor = D1Ad(threshold=0.3).post_processor
    assert post_processor.enable_normalization is False
    batch = ImageBatch(image=torch.rand(2, 3, 8, 8), pred_score=torch.tensor([0.25, 0.35]))

    post_processor.post_process_batch(batch)

    assert batch.pred_label.tolist() == [False, True]
    assert torch.allclose(batch.pred_score, torch.tensor([0.25, 0.35]))


def test_post_processor_keeps_fixed_threshold_after_validation() -> None:
    """Validation must not replace D1Ad's configured threshold with a learned one."""
    post_processor = D1Ad(threshold=0.3).post_processor
    validation_batch = ImageBatch(
        image=torch.rand(4, 3, 8, 8),
        pred_score=torch.tensor([0.1, 0.2, 0.8, 0.9]),
        gt_label=torch.tensor([0, 0, 1, 1]),
    )
    post_processor.on_validation_batch_end(None, None, validation_batch)
    post_processor.on_validation_epoch_end(None, None)

    test_batch = ImageBatch(image=torch.rand(2, 3, 8, 8), pred_score=torch.tensor([0.25, 0.35]))
    post_processor.post_process_batch(test_batch)

    assert not torch.isclose(post_processor.image_threshold, torch.tensor(0.3))
    assert test_batch.pred_label.tolist() == [False, True]


def test_export_not_supported() -> None:
    """Export methods are no-ops."""
    model = D1Ad()
    assert model.to_torch() is None
    assert model.to_onnx() is None
    assert model.to_openvino() is None
