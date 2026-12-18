# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""UniADet: language-free zero- and few-shot anomaly detection.

Paper: One Language-Free Foundation Model Is Enough for Universal Vision Anomaly Detection.
https://arxiv.org/abs/2601.05552
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, OPENAI_CLIP_MEAN, OPENAI_CLIP_STD
from torch import nn
from torchvision.transforms.v2 import Compose, Normalize, Resize

from anomalib import LearningType, TaskType
from anomalib.data import AnomalibDataModule, ImageBatch, InferenceBatch
from anomalib.data.utils import get_image_filenames, read_image
from anomalib.data.utils.path import resolve_path_under_root
from anomalib.deploy import CompressionType
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

from .backbones import BACKBONES
from .torch_model import UniADetModel

if TYPE_CHECKING:
    from lightning_utilities.core.imports import module_available
    from torchmetrics import Metric

    if module_available("openvino"):
        from openvino import Model as OVModel


class UniADet(AnomalibModule):
    """UniADet zero- and few-shot anomaly detection.

    A detection head pretrained by the authors on an auxiliary dataset scores frozen encoder
    features, so nothing is trained on the target data. With ``k_shot > 0``, patches of normal
    reference images from the target category refine the anomaly map. As in the authors'
    protocol, references are sampled with replacement. Full checkpoints and exported models
    store the head and references.

    The head is downloaded from the gated ``csgaobb/UniADet`` Hugging Face repository. Accept
    its terms and log in with ``hf auth login`` before first use.

    Args:
        backbone (str): Frozen encoder, ``"clip"``, ``"dinov2"`` or ``"dinov3"``. Defaults to ``"dinov2"``.
        auxiliary_dataset (str): Dataset the head was trained on, ``"mvtec"`` or ``"visa"``. Choose the
            one that differs from the target data. Defaults to ``"visa"``.
        k_shot (int): Number of normal reference images; ``0`` selects zero-shot detection. Defaults to ``0``.
        few_shot_source (str | Path | None): Directory of normal reference images. If ``None``, use normal
            training images from a datamodule with a dataset root. Defaults to ``None``.
        seed (int): Seed for reference sampling. Defaults to ``10``.
        pretrained (bool): Download the encoder weights and head. Defaults to ``True``.
        pre_processor (nn.Module | bool): Pre-processor or flag to use the default. Defaults to ``True``.
        post_processor (nn.Module | bool): Post-processor or flag to use the default. Defaults to ``True``.
        evaluator (Evaluator | bool): Evaluator or flag to use the default. Defaults to ``True``.
        visualizer (Visualizer | bool): Visualizer or flag to use the default. Defaults to ``True``.

    Raises:
        ValueError: If ``k_shot`` is negative, or the backbone or auxiliary dataset is unknown.

    Example:
        >>> from anomalib.data import MVTecAD
        >>> from anomalib.engine import Engine
        >>> from anomalib.models import UniADet
        >>> model = UniADet(backbone="dinov2", auxiliary_dataset="visa", k_shot=4)  # doctest: +SKIP
        >>> Engine().test(model, datamodule=MVTecAD(category="bottle"))  # doctest: +SKIP
    """

    def __init__(
        self,
        backbone: str = "dinov2",
        auxiliary_dataset: str = "visa",
        k_shot: int = 0,
        few_shot_source: str | Path | None = None,
        seed: int = 10,
        pretrained: bool = True,
        pre_processor: nn.Module | bool = True,
        post_processor: nn.Module | bool = True,
        evaluator: Evaluator | bool = True,
        visualizer: Visualizer | bool = True,
    ) -> None:
        if k_shot < 0:
            msg = "k_shot must be nonnegative."
            raise ValueError(msg)
        model = UniADetModel(backbone, auxiliary_dataset, pretrained)
        if pre_processor is True:
            pre_processor = self.configure_pre_processor(backbone=backbone)
        super().__init__(pre_processor, post_processor, evaluator, visualizer)
        self.model = model
        self.auxiliary_dataset = auxiliary_dataset
        self.k_shot = k_shot
        self.few_shot_source = Path(few_shot_source) if few_shot_source is not None else None
        self.seed = seed
        # Full checkpoints contain all weights, so restoring them must not download again.
        self.hparams["pretrained"] = False

    def _config(self) -> dict[str, int | str | None]:
        return {
            "auxiliary_dataset": self.auxiliary_dataset,
            "k_shot": self.k_shot,
            "seed": self.seed,
            "few_shot_source": str(self.few_shot_source) if self.few_shot_source is not None else None,
        }

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Store the head and reference settings that the saved weights correspond to.

        Args:
            checkpoint (dict[str, Any]): Lightning checkpoint to populate.
        """
        super().on_save_checkpoint(checkpoint)
        checkpoint["uniadet_config"] = self._config()

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Reject checkpoints whose head or references differ from this model's settings.

        Args:
            checkpoint (dict[str, Any]): Lightning checkpoint to restore.

        Raises:
            ValueError: If the stored settings or memory size differ from this model.
        """
        config = checkpoint.get("uniadet_config")
        memory = checkpoint["state_dict"].get("model.memory_bank")
        memory_sizes = {0, self.k_shot * self.model.backbone.grid_size**2}
        changed_config = config is not None and config != self._config()
        if changed_config or (memory is not None and memory.shape[1] not in memory_sizes):
            msg = f"Checkpoint was saved with different UniADet settings; expected {self._config()}."
            raise ValueError(msg)
        super().on_load_checkpoint(checkpoint)

    def _reference_paths(self) -> list[Path]:
        if self.few_shot_source is not None:
            root = self.few_shot_source.resolve()
            return sorted(resolve_path_under_root(root, path) for path in get_image_filenames(root))
        if self._trainer is not None and self.trainer.datamodule is not None:
            datamodule = self.trainer.datamodule
            dataset = datamodule.train_data
            dataset_root = getattr(datamodule, "root", None) or getattr(dataset, "root", None)
            if isinstance(dataset_root, (str, Path)):
                samples = dataset.samples
                paths = sorted(samples.image_path[samples.label_index == 0])
                return [resolve_path_under_root(dataset_root, Path(path).absolute()) for path in paths]
        msg = "Few-shot UniADet needs few_shot_source or a datamodule with a dataset root and normal training images."
        raise ValueError(msg)

    def _initialize_references(self) -> None:
        if not self.k_shot or self.model.memory_bank.shape[1]:
            return
        paths = self._reference_paths()
        if not paths:
            msg = "No normal reference images found."
            raise ValueError(msg)
        generator = torch.Generator().manual_seed(self.seed)
        indices = torch.randint(len(paths), (self.k_shot,), generator=generator).tolist()
        images = []
        for index in indices:
            image = read_image(paths[index], as_tensor=True).unsqueeze(0).to(self.device)
            images.append(self.pre_processor(image) if self.pre_processor else image)
        self.model.set_reference_images(torch.cat(images))

    def on_validation_start(self) -> None:
        """Collect few-shot references after checkpoint restoration and device transfer."""
        self._initialize_references()

    def on_test_start(self) -> None:
        """Collect few-shot references before testing."""
        self._initialize_references()

    def on_predict_start(self) -> None:
        """Collect few-shot references before prediction."""
        self._initialize_references()

    def forward(self, batch: torch.Tensor, *args: object, **kwargs: object) -> InferenceBatch:
        """Run pre-processing, detection and post-processing, as used by exported models.

        Args:
            batch (torch.Tensor): Input images.
            *args (object): Unused positional arguments.
            **kwargs (object): Unused keyword arguments.

        Returns:
            InferenceBatch: Predictions.

        Raises:
            RuntimeError: If a few-shot model has no references yet.
        """
        if self.k_shot and not self.model.memory_bank.shape[1]:
            msg = "Few-shot references are missing. Run Engine.test/predict or load a full checkpoint first."
            raise RuntimeError(msg)
        return super().forward(batch, *args, **kwargs)

    def validation_step(self, batch: ImageBatch, *args: object, **kwargs: object) -> ImageBatch:
        """Predict a validation batch.

        Args:
            batch (ImageBatch): Pre-processed images and ground truth.
            *args (object): Unused positional arguments.
            **kwargs (object): Unused keyword arguments.

        Returns:
            ImageBatch: Input batch updated with predictions.
        """
        del args, kwargs
        return batch.update(**self.model(batch.image)._asdict())

    @property
    def learning_type(self) -> LearningType:
        """Return zero-shot or few-shot learning, depending on ``k_shot``."""
        return LearningType.FEW_SHOT if self.k_shot else LearningType.ZERO_SHOT

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """Return no model-specific Trainer arguments."""
        return {}

    @staticmethod
    def configure_pre_processor(
        image_size: tuple[int, int] | None = None,
        backbone: str = "dinov2",
    ) -> PreProcessor:
        """Resize to the encoder resolution and apply the encoder's normalization.

        Args:
            image_size (tuple[int, int] | None): Must match the encoder resolution. Defaults to that resolution.
            backbone (str): Encoder whose resolution and statistics are used. Defaults to ``"dinov2"``.

        Returns:
            PreProcessor: Pre-processor shared by Engine and exported models.

        Raises:
            ValueError: If the requested image size does not match the encoder resolution.
        """
        size = (BACKBONES[backbone].image_size,) * 2
        if image_size is not None and image_size != size:
            msg = f"The {backbone} backbone requires image_size={size}, got {image_size}."
            raise ValueError(msg)
        if backbone == "clip":
            mean, std = OPENAI_CLIP_MEAN, OPENAI_CLIP_STD
        else:
            mean, std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
        return PreProcessor(Compose([Resize(size, antialias=False), Normalize(mean, std)]))

    @staticmethod
    def configure_post_processor() -> PostProcessor:
        """Threshold raw scores and maps without min-max normalization.

        Normalization clamps scores outside the validation range, which ties their ranks.

        Returns:
            PostProcessor: Post-processor without normalization.
        """
        return PostProcessor(enable_normalization=False)

    def _compress_ov_model(
        self,
        model: "OVModel",
        compression_type: CompressionType | None = None,
        datamodule: AnomalibDataModule | None = None,
        metric: "Metric | None" = None,
        task: TaskType | None = None,
        max_drop: float = 0.01,
    ) -> "OVModel":
        """Quantize with NNCF's transformer recipe, keeping fixed resizing and smoothing in floating point."""
        if compression_type not in {CompressionType.INT8_PTQ, CompressionType.INT8_ACQ}:
            return super()._compress_ov_model(model, compression_type, datamodule, metric, task, max_drop)
        import nncf

        # Fixed resizing and blurring have no learned weights; quantizing them can clip unseen anomaly maps.
        postprocessing = [
            node.friendly_name
            for node in model.get_ordered_ops()
            if node.get_type_name() == "Interpolate"
            or (
                node.get_type_name() == "Convolution"
                and node.input(1).get_partial_shape().is_static
                and list(node.input(1).get_shape())[:2] == [1, 1]
            )
        ]
        ignored_scope = nncf.IgnoredScope(names=postprocessing)
        model_type = nncf.ModelType.TRANSFORMER
        if compression_type == CompressionType.INT8_PTQ:
            return self._post_training_quantization_ov(model, datamodule, ignored_scope, model_type)
        return self._accuracy_control_quantization_ov(
            model,
            datamodule,
            metric,
            task,
            max_drop,
            ignored_scope,
            model_type,
        )
