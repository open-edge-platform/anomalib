# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for UniADet scoring, references, checkpoints and export.

A tiny pooling encoder replaces the real backbone; real-backbone accuracy is validated separately.
"""

import math
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from pytest_mock import MockerFixture
from timm.layers import PatchEmbed
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader

from anomalib import LearningType, TaskType
from anomalib.data import AnomalibDataModule, Folder, ImageBatch
from anomalib.deploy import CompressionType, OpenVINOInferencer, TorchInferencer
from anomalib.engine import Engine
from anomalib.metrics import AUROC
from anomalib.models import UniADet, get_model
from anomalib.models.components.base.export_mixin import ExportMixin
from anomalib.models.image.uniadet import torch_model
from anomalib.models.image.uniadet.backbones import BACKBONES, BackboneSpec, HierarchicalFeatures, UniADetBackbone
from anomalib.models.image.uniadet.head import MSDCSHead
from anomalib.models.image.uniadet.torch_model import UniADetModel

IMAGE_SIZE = 28


class TinyBackbone(nn.Module):
    """Deterministic encoder that pools RGB values into a 4x4 patch grid."""

    def __init__(self, backbone: str, pretrained: bool) -> None:
        super().__init__()
        del pretrained
        spec = BACKBONES[backbone]
        self.image_size = spec.image_size
        self.feature_dim = 3
        self.grid_size = 4
        self.num_layers = len(spec.layers)

    def forward(self, images: torch.Tensor) -> HierarchicalFeatures:
        """Return identical features for every selected block."""
        patches = functional.adaptive_avg_pool2d(images, self.grid_size).flatten(2).transpose(1, 2)
        return HierarchicalFeatures([patches.mean(dim=1)] * self.num_layers, [patches] * self.num_layers)


@pytest.fixture(autouse=True)
def tiny_backbone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace only the encoder; head, scoring, memory, lifecycle and export stay real."""
    monkeypatch.setitem(BACKBONES, "dinov2", BackboneSpec("tiny", IMAGE_SIZE, 7, 3))
    monkeypatch.setattr(torch_model, "UniADetBackbone", TinyBackbone)


def _model(**kwargs: Any) -> UniADet:  # noqa: ANN401
    model = UniADet(pretrained=False, evaluator=False, visualizer=False, **kwargs)
    model.model.head_loaded.fill_(value=True)
    return model.eval()


def _write_image(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((IMAGE_SIZE, IMAGE_SIZE, 3), value, dtype=np.uint8)).save(path)


def _folder(root: Path) -> Folder:
    """Return a datamodule whose test images are black when normal and white (fully masked) when anomalous."""
    (root / "masks").mkdir(parents=True)
    for index in range(4):
        _write_image(root / "good" / f"{index}.png", 0)
        _write_image(root / "good_test" / f"{index}.png", 0)
        _write_image(root / "bad" / f"{index}.png", 255)
        Image.fromarray(np.full((IMAGE_SIZE, IMAGE_SIZE), 255, dtype=np.uint8)).save(root / "masks" / f"{index}.png")
    return Folder(
        name="tiny",
        root=root,
        normal_dir="good",
        abnormal_dir="bad",
        normal_test_dir="good_test",
        mask_dir="masks",
        val_split_mode="same_as_test",
        train_batch_size=1,
        eval_batch_size=1,
        num_workers=0,
    )


@pytest.mark.parametrize("k_shot", [0, 2])
def test_constant_image_follows_released_score_calibration(k_shot: int) -> None:
    """Hand-computed head probabilities, sigmoid calibrations and fusion weights of the released detector."""
    model = UniADetModel(pretrained=False)
    model.head_loaded.fill_(value=True)
    with torch.no_grad():
        for prototypes in [*model.head.class_prompts, *model.head.patch_prompts]:
            prototypes.weight.copy_(torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
    images = torch.ones(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    if k_shot:
        model.set_reference_images(images.repeat(k_shot, 1, 1, 1))

    prediction = model(images)

    probability = torch.sigmoid(torch.tensor((1 - 1 / math.sqrt(3)) / 0.07))
    anomaly_map = torch.sigmoid(15 * (probability - 0.4))
    if k_shot:
        # Exact references have zero distance.
        anomaly_map = 0.2 * anomaly_map + 0.8 * torch.sigmoid(torch.tensor(-4.5))
    peak_weight = 0.5 if k_shot else 0.1
    torch.testing.assert_close(prediction.anomaly_map, anomaly_map.expand(1, 1, IMAGE_SIZE, IMAGE_SIZE))
    torch.testing.assert_close(
        prediction.pred_score,
        ((1 - peak_weight) * probability + peak_weight * anomaly_map)[None],
    )


@pytest.mark.parametrize("k_shot", [0, 2])
def test_batch_matches_single_images_and_state_dict_roundtrip(k_shot: int) -> None:
    """Images are scored independently, and the head and memory restore from the state dict."""
    torch.manual_seed(0)
    model = UniADetModel(pretrained=False)
    model.head_loaded.fill_(value=True)
    if k_shot:
        model.set_reference_images(torch.rand(k_shot, 3, IMAGE_SIZE, IMAGE_SIZE))
    images = torch.rand(3, 3, IMAGE_SIZE, IMAGE_SIZE)

    batch = model(images)
    for index, image in enumerate(images):
        single = model(image[None])
        torch.testing.assert_close(single.pred_score, batch.pred_score[index : index + 1])
        torch.testing.assert_close(single.anomaly_map, batch.anomaly_map[index : index + 1])

    restored = UniADetModel(pretrained=False)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(images).anomaly_map, batch.anomaly_map)


def test_rejects_missing_head_references_and_invalid_settings() -> None:
    """Fail early instead of scoring with random prototypes or unknown settings."""
    model = UniADetModel(pretrained=False)
    with pytest.raises(RuntimeError, match="authors' head"):
        model(torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE))
    with pytest.raises(ValueError, match="reference image"):
        model.set_reference_images(torch.empty(0, 3, IMAGE_SIZE, IMAGE_SIZE))
    with pytest.raises(ValueError, match="k_shot"):
        UniADet(pretrained=False, k_shot=-1)
    with pytest.raises(ValueError, match="auxiliary dataset"):
        UniADet(pretrained=False, auxiliary_dataset="real_iad")
    with pytest.raises(ValueError, match="backbone"):
        UniADetBackbone("resnet18", pretrained=False)
    with pytest.raises(RuntimeError, match="references are missing"):
        _model(k_shot=1)(torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE))


def test_preprocessor_accepts_only_the_backbone_size() -> None:
    """Keep the preprocessor resolution consistent with the fixed encoder grid."""
    size = (IMAGE_SIZE, IMAGE_SIZE)
    preprocessor = UniADet.configure_pre_processor(image_size=size)
    assert preprocessor(torch.zeros(1, 3, 16, 16)).shape[-2:] == size
    with pytest.raises(ValueError, match=r"dinov2.*requires image_size"):
        UniADet.configure_pre_processor(image_size=(IMAGE_SIZE, IMAGE_SIZE // 2))


@pytest.mark.parametrize("backbone", ["clip", "dinov3"])
def test_backbone_adapts_pretrained_tokens(backbone: str, mocker: MockerFixture) -> None:
    """Exercise the real wrapper with deterministic encoder weights instead of downloading them."""
    is_clip = backbone == "clip"
    spec = BACKBONES[backbone]
    encoder = nn.Module()
    encoder.patch_embed = PatchEmbed(
        img_size=336 if is_clip else spec.image_size,
        patch_size=spec.patch_size,
        embed_dim=2,
    )
    encoder.pos_embed = nn.Parameter(torch.ones(1, encoder.patch_embed.num_patches + 1, 2))
    with torch.no_grad():
        encoder.pos_embed[:, 0] = 3
    encoder.head = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        encoder.head.weight.copy_(torch.tensor([[2.0, -1.0]]))
    encoder.rope = nn.Module()
    encoder.rope.register_buffer("periods", torch.tensor([1.003, 1.01]))
    encoder.rope.pos_embed_cached = torch.ones(1)

    grid_size = spec.image_size // spec.patch_size
    patches = torch.tensor([0.0, 1.0]).expand(2, grid_size**2, 2)
    prefixes = torch.tensor([[2.0, 3.0], [9.0, 9.0]]).expand(2, 2, 2)
    indices = [11, 14, 17, 20, 23]
    encoder.forward_intermediates = mocker.Mock(return_value=[(patches + index, prefixes + index) for index in indices])
    mocker.patch("timm.create_model", return_value=encoder)

    wrapper = UniADetBackbone(backbone, pretrained=False)
    images = torch.zeros(2, 3, spec.image_size, spec.image_size)
    features = wrapper(images)

    encoder.forward_intermediates.assert_called_once_with(
        images,
        indices=indices,
        return_prefix_tokens=True,
        norm=is_clip,
        output_fmt="NLC",
        intermediates_only=True,
    )
    assert len(features.image_tokens) == len(features.patch_tokens) == len(indices)
    if is_clip:
        assert encoder.patch_embed.img_size == (518, 518)
        torch.testing.assert_close(encoder.pos_embed[:, :1], torch.full((1, 1, 2), 3.0))
        torch.testing.assert_close(encoder.pos_embed[:, 1:], torch.ones(1, grid_size**2, 2))
        for index, image_tokens, patch_tokens in zip(indices, *features, strict=True):
            torch.testing.assert_close(image_tokens, torch.full((2, 1), index + 1.0))
            torch.testing.assert_close(patch_tokens, torch.full((2, grid_size**2, 1), index - 1.0))
    else:
        torch.testing.assert_close(encoder.rope.periods, torch.tensor([1.0, 1.0078125]))
        assert encoder.rope.pos_embed_cached is None
        for index, image_tokens, patch_tokens in zip(indices, *features, strict=True):
            torch.testing.assert_close(image_tokens, prefixes[:, 0] + index)
            torch.testing.assert_close(patch_tokens, patches + index)


def test_pretrained_head_downloads_pinned_author_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Download the matching head file at the pinned revision and load its ``msdcs`` weights."""
    head = MSDCSHead(feature_dim=3, num_layers=5)
    path = tmp_path / "epoch_15.pth"
    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch
    torch.save({"msdcs": head.state_dict()}, path)
    requests = []

    def download(**kwargs: str) -> str:
        requests.append(kwargs)
        return str(path)

    monkeypatch.setattr(torch_model, "_HAS_HF_HUB", value=True)
    monkeypatch.setattr(torch_model, "hf_hub_download", download, raising=False)
    model = UniADetModel("dinov3", "mvtec", pretrained=True)

    assert requests == [
        {
            "repo_id": "csgaobb/UniADet",
            "filename": "train_on_mvtec_zs_ViT-L-16-DINOv3_imagesize512_1015/epoch_15.pth",
            "revision": torch_model.HEAD_REVISION,
        },
    ]
    assert model.head_loaded
    torch.testing.assert_close(model.head.state_dict(), head.state_dict())

    monkeypatch.setattr(torch_model, "_HAS_HF_HUB", value=False)
    with pytest.raises(ImportError, match=r"anomalib\[huggingface\]"):
        UniADetModel(pretrained=True)


def test_references_are_sampled_with_replacement(tmp_path: Path) -> None:
    """As in the authors' protocol, ``k_shot`` may exceed the number of available references."""
    _write_image(tmp_path / "normal.png", 128)
    model = _model(k_shot=3, few_shot_source=tmp_path)

    model.on_test_start()

    chunks = model.model.memory_bank.chunk(3, dim=1)
    assert model.model.memory_bank.shape == (5, 3 * 16, 3)
    for chunk in chunks[1:]:
        torch.testing.assert_close(chunk, chunks[0])


def test_references_must_stay_inside_source(tmp_path: Path) -> None:
    """Symlinks cannot pull reference images from outside ``few_shot_source``."""
    _write_image(tmp_path / "outside.png", 0)
    source = tmp_path / "references"
    source.mkdir()
    (source / "link.png").symlink_to(tmp_path / "outside.png")

    with pytest.raises(ValueError, match="outside"):
        _model(k_shot=1, few_shot_source=source).on_test_start()
    with pytest.raises(ValueError, match="few_shot_source"):
        _model(k_shot=1).on_test_start()


def test_datamodule_references_must_stay_inside_root(tmp_path: Path) -> None:
    """Validate datamodule reference paths before opening any image."""
    root = tmp_path / "dataset"
    datamodule = _folder(root)
    _write_image(tmp_path / "outside.png", 0)
    (root / "good" / "link.png").symlink_to(tmp_path / "outside.png")
    datamodule.setup("fit")
    model = _model(k_shot=1)
    model.trainer = SimpleNamespace(datamodule=datamodule)

    with pytest.raises(ValueError, match="outside"):
        model._reference_paths()  # noqa: SLF001


@pytest.mark.parametrize(
    "changed",
    [{"k_shot": 2}, {"seed": 11}, {"auxiliary_dataset": "mvtec"}, {"few_shot_source": "other"}],
)
def test_checkpoint_rejects_different_settings(tmp_path: Path, changed: dict[str, Any]) -> None:
    """Stored head and references must match the requested model settings."""
    _write_image(tmp_path / "normal.png", 128)
    settings = {"k_shot": 1, "few_shot_source": tmp_path}
    model = _model(**settings)
    model.on_test_start()
    checkpoint = {"state_dict": model.state_dict()}
    model.on_save_checkpoint(checkpoint)

    _model(**settings).on_load_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="different UniADet settings"):
        _model(**{**settings, **changed}).on_load_checkpoint(checkpoint)


def test_validation_calibrates_thresholds_on_raw_scores(tmp_path: Path) -> None:
    """Scores stay unnormalized after validation, since clamped normalization would tie their ranks."""
    torch.manual_seed(0)
    model = _model()
    engine = Engine(accelerator="cpu", default_root_dir=tmp_path / "engine", logger=False)
    engine.validate(model, datamodule=_folder(tmp_path / "data"))
    images = torch.rand(3, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        raw = model.model(model.pre_processor(images))
        prediction = model(images)

    threshold = model.post_processor.image_threshold
    assert not torch.isnan(threshold)
    torch.testing.assert_close(prediction.pred_score, raw.pred_score)
    torch.testing.assert_close(prediction.anomaly_map, raw.anomaly_map)
    assert torch.equal(prediction.pred_label, raw.pred_score > threshold)


@pytest.mark.parametrize(("k_shot", "learning_type"), [(0, LearningType.ZERO_SHOT), (1, LearningType.FEW_SHOT)])
def test_model_discovery_and_learning_type(k_shot: int, learning_type: LearningType) -> None:
    """Model lookup reports the configured learning type."""
    model = get_model("UniADet", pretrained=False, k_shot=k_shot)
    assert isinstance(model, UniADet)
    assert model.learning_type == learning_type


@pytest.mark.parametrize("k_shot", [0, 2])
def test_exports_match_eager_model(tmp_path: Path, k_shot: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Torch, ONNX and OpenVINO exports reproduce eager predictions for single images and batches."""
    onnxruntime = pytest.importorskip("onnxruntime")
    pytest.importorskip("openvino")
    torch.manual_seed(0)
    model = _model(k_shot=k_shot)
    if k_shot:
        model.model.set_reference_images(torch.rand(k_shot, 3, IMAGE_SIZE, IMAGE_SIZE))
    monkeypatch.setenv("TRUST_REMOTE_CODE", "1")
    torch_inferencer = TorchInferencer(model.to_torch(tmp_path / "torch"), device="cpu")
    onnx_session = onnxruntime.InferenceSession(model.to_onnx(tmp_path / "onnx", input_size=(IMAGE_SIZE,) * 2))
    openvino_path = model.to_openvino(tmp_path / "openvino", input_size=(IMAGE_SIZE,) * 2)
    monkeypatch.chdir(tmp_path)
    openvino_inferencer = OpenVINOInferencer(openvino_path, device="CPU", config={"INFERENCE_PRECISION_HINT": "f32"})

    for batch_size in (1, 3):
        images = torch.rand(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE)
        with torch.no_grad():
            expected = model(images)
        onnx_score, *_, onnx_map = onnx_session.run(["pred_score", "anomaly_map"], {"input": images.numpy()})
        for prediction in (torch_inferencer.predict(images), openvino_inferencer.predict(images)):
            np.testing.assert_allclose(np.asarray(prediction.pred_score).reshape(-1), expected.pred_score, atol=1e-5)
            np.testing.assert_allclose(
                np.asarray(prediction.anomaly_map).reshape(expected.anomaly_map.shape),
                expected.anomaly_map,
                atol=1e-5,
            )
        np.testing.assert_allclose(onnx_score.reshape(-1), expected.pred_score, atol=1e-5)
        np.testing.assert_allclose(onnx_map, expected.anomaly_map, atol=1e-5)


def test_activation_quantization_keeps_postprocessing_in_float(tmp_path: Path, mocker: MockerFixture) -> None:
    """PTQ uses NNCF's transformer recipe and leaves fixed resizing and smoothing unquantized."""
    openvino = pytest.importorskip("openvino")
    nncf = pytest.importorskip("nncf")
    quantize = mocker.spy(nncf, "quantize")
    model = _model(k_shot=1)
    model.model.set_reference_images(torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE))

    path = model.to_openvino(
        tmp_path / "openvino",
        input_size=(IMAGE_SIZE,) * 2,
        compression_type=CompressionType.INT8_PTQ,
        datamodule=_folder(tmp_path / "data"),
    )

    assert quantize.call_args.kwargs["model_type"] == nncf.ModelType.TRANSFORMER
    operations = openvino.Core().read_model(path).get_ordered_ops()
    assert any(operation.get_type_name() == "FakeQuantize" for operation in operations)
    for operation in operations:
        if operation.get_type_name() in {"Interpolate", "Convolution"}:
            assert operation.input_value(0).get_node().get_type_name() != "FakeQuantize"


@pytest.mark.parametrize(
    ("task", "fields"),
    [(TaskType.CLASSIFICATION, ["pred_score", "gt_label"]), (TaskType.SEGMENTATION, ["anomaly_map", "gt_mask"])],
)
def test_accuracy_control_scores_each_candidate_independently(
    tmp_path: Path,
    mocker: MockerFixture,
    task: TaskType,
    fields: list[str],
) -> None:
    """ACQ measures each candidate independently and ranks aggregate metrics on all batches."""
    pytest.importorskip("nncf")
    observed = []

    def quantize_with_accuracy_control(
        model: Any,  # noqa: ANN401
        calibration_dataset: Any,  # noqa: ANN401
        validation_dataset: Any,  # noqa: ANN401
        validation_fn: Callable[[Callable, Iterable[ImageBatch]], tuple[float, list[float] | None]],
        **kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        del calibration_dataset
        assert kwargs["advanced_accuracy_restorer_parameters"].ranking_subset_size == validation_dataset.get_length()
        for batch, images in zip(validation_dataset.get_data(), validation_dataset.get_inference_data(), strict=True):
            torch.testing.assert_close(images, batch.image)
        for inverted in (False, True):

            def infer(images: torch.Tensor, inverted: bool = inverted) -> dict[str, np.ndarray]:
                scores = images[:, 0, 0, 0].numpy()
                scores = 1 - scores if inverted else scores
                maps = np.broadcast_to(scores[:, None, None, None], (len(scores), 1, IMAGE_SIZE, IMAGE_SIZE)).copy()
                return {"pred_score": scores, "pred_label": scores > 0.5, "anomaly_map": maps, "pred_mask": maps > 0.5}

            metric_value, ranking_scores = validation_fn(infer, validation_dataset.get_data())
            observed.append(metric_value)
            assert ranking_scores == [0.0] * validation_dataset.get_length()
        return model

    mocker.patch("nncf.quantize_with_accuracy_control", side_effect=quantize_with_accuracy_control)
    _model().to_openvino(
        tmp_path / "openvino",
        input_size=(IMAGE_SIZE,) * 2,
        compression_type=CompressionType.INT8_ACQ,
        datamodule=_folder(tmp_path / "data"),
        metric=AUROC(fields=fields),
        task=task,
    )

    assert observed == [1.0, 0.0]


@pytest.mark.parametrize("aggregate_metric", [False, True])
@pytest.mark.filterwarnings("error:invalid value encountered in scalar divide:RuntimeWarning")
def test_accuracy_control_rolls_back_with_empty_normal_masks(
    mocker: MockerFixture,
    aggregate_metric: bool,
) -> None:
    """Force an accuracy drop and require ACQ to restore it even with all-zero ranking outputs."""
    openvino = pytest.importorskip("openvino")
    ops = pytest.importorskip("openvino.opset13")
    nncf = pytest.importorskip("nncf")

    def batch(value: float, *, anomalous: bool = False) -> ImageBatch:
        return ImageBatch(
            image=torch.full((1, 3, 4, 4), value),
            gt_label=torch.tensor([anomalous]),
            gt_mask=torch.full((1, 4, 4), anomalous),
        )

    image = ops.parameter([1, 3, 4, 4], openvino.Type.f32)
    weights = np.full((1, 3, 1, 1), 1 / 3, dtype=np.float32)
    anomaly_map = ops.convolution(image, weights, [1, 1], [0, 0], [0, 0], [1, 1])
    score = ops.reduce_mean(anomaly_map, np.array([1, 2, 3], dtype=np.int64))
    threshold = np.float32(0.8)
    outputs = {
        "pred_score": score,
        "pred_label": ops.greater(score, threshold),
        "anomaly_map": anomaly_map,
        "pred_mask": ops.greater(anomaly_map, threshold),
    }
    for name, output in outputs.items():
        output.output(0).set_names({name})
    model = openvino.Model(list(outputs.values()), [image])
    calibration = DataLoader(  # nosemgrep: trailofbits.python.automatic-memory-pinning.automatic-memory-pinning
        [batch(0.1), batch(0.2)],
        batch_size=None,
    )
    normal, anomaly = batch(0.6), batch(1.0, anomalous=True)
    datamodule = mocker.Mock(spec=AnomalibDataModule)
    datamodule.task = TaskType.SEGMENTATION
    datamodule.val_dataloader.return_value = calibration
    validation = DataLoader(  # nosemgrep: trailofbits.python.automatic-memory-pinning.automatic-memory-pinning
        [normal, anomaly],
        batch_size=None,
    )
    datamodule.test_dataloader.return_value = validation

    ptq = nncf.quantize(model, nncf.Dataset(calibration, lambda sample: sample.image))
    quantized = openvino.compile_model(ptq, "CPU")
    assert not quantized(anomaly.image)["pred_label"].item()
    np.testing.assert_array_equal(
        quantized(normal.image)["pred_score"],
        quantized(anomaly.image)["pred_score"],
    )

    metric = AUROC(fields=["pred_score", "gt_label"]) if aggregate_metric else None
    restored = ExportMixin._accuracy_control_quantization_ov(model, datamodule, metric, max_drop=0)  # noqa: SLF001
    compiled = openvino.compile_model(restored, "CPU")
    assert not compiled(normal.image)["pred_mask"].any()
    assert compiled(anomaly.image)["pred_label"].item()
