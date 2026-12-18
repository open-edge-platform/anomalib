# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""D1Ad: zero-/few-shot anomaly detection with Liquid AI d1 decision models.

d1 answers a yes/no question about each image ("does this show a defect?") in one forward pass. The probability
of "yes" is the image anomaly score. In few-shot mode, ``k_shot`` normal training images are shown before the
test image in the same call.

Example:
    >>> from anomalib.data import MVTecAD
    >>> from anomalib.engine import Engine
    >>> from anomalib.models import D1Ad
    >>> model = D1Ad(k_shot=2)
    >>> engine = Engine()
    >>> engine.test(model=model, datamodule=MVTecAD())  # doctest: +SKIP

Note:
    The weights (LFM Open License v1.0) and the model code are downloaded from Hugging Face on first use, with
    ``trust_remote_code=True`` pinned to ``revision``. Requires ``transformers>=5.19``.
"""

import logging
import random
from typing import Any

import torch
from torch import nn

from anomalib import LearningType
from anomalib.data import ImageBatch
from anomalib.metrics import AUROC, Evaluator, F1Score
from anomalib.models.components import AnomalibModule
from anomalib.post_processing import PostProcessor
from anomalib.visualization import Visualizer

from .client import D1Client, _to_rgb

logger = logging.getLogger(__name__)

D1_2B_REVISION = "8d1a2371d74692795ed438fef5c425f2978c80f0"


class _D1AdPostProcessor(PostProcessor):
    """Keep D1Ad's configured probability threshold fixed across validation."""

    @property
    def image_decision_threshold(self) -> torch.Tensor:
        """Return the configured threshold on the same device as the learned one."""
        return self.normalized_image_threshold.to(self.image_threshold)


class D1Ad(AnomalibModule):
    """Liquid AI d1 decision model for zero-/few-shot image anomaly detection.

    Args:
        model_name (str): Hugging Face id of the d1 checkpoint. Defaults to ``"LiquidAI/d1-2B"``.
        revision (str | None): Checkpoint revision. Pinned to a known d1-2B commit by default, because the model
            runs remote code. Set it when changing ``model_name``. ``None`` uses the default branch.
        k_shot (int): Number of normal training images shown before each test image. ``0`` is zero-shot.
            Defaults to ``0``.
        class_name (str | None): Object name used in the question. Defaults to the datamodule's category, or
            ``"object"`` if it has none.
        threshold (float): P(yes) above which an image is labelled anomalous. Defaults to ``0.5``.
        seed (int): Seed for sampling the reference images. Defaults to ``42``.
        pre_processor (nn.Module | bool): Pre-processor. d1 reads the original image files, so the
            pre-processed tensor is only used for visualisation. Defaults to ``True``.
        post_processor (nn.Module | bool): Post-processor. The default keeps the raw P(yes) and thresholds it
            at ``threshold``. Defaults to ``True``.
        evaluator (Evaluator | bool): Evaluator. Defaults to ``True`` (image AUROC and F1).
        visualizer (Visualizer | bool): Visualizer. Defaults to ``True``.

    Example:
        >>> from anomalib.models import D1Ad
        >>> model = D1Ad()  # zero-shot
        >>> model = D1Ad(k_shot=2, threshold=0.3)
    """

    def __init__(
        self,
        model_name: str = "LiquidAI/d1-2B",
        revision: str | None = D1_2B_REVISION,
        k_shot: int = 0,
        class_name: str | None = None,
        threshold: float = 0.5,
        seed: int = 42,
        pre_processor: nn.Module | bool = True,
        post_processor: nn.Module | bool = True,
        evaluator: Evaluator | bool = True,
        visualizer: Visualizer | bool = True,
    ) -> None:
        # configure_post_processor reads the threshold during super().__init__().
        self.threshold = threshold
        super().__init__(
            pre_processor=pre_processor,
            post_processor=post_processor,
            evaluator=evaluator,
            visualizer=visualizer,
        )
        self.client = D1Client(model_name, revision)
        self.k_shot = k_shot
        self.class_name = class_name
        self.seed = seed
        self.references: list = []
        self._question_name = class_name or "object"

    def setup(self, stage: str) -> None:
        """Resolve the class name and sample the reference images.

        Args:
            stage (str): Lightning stage. Unused.

        Raises:
            ValueError: If ``k_shot`` is larger than the number of training images, or there are none.
        """
        del stage
        datamodule = self._trainer.datamodule if self._trainer is not None else None
        category = getattr(datamodule, "category", None)
        self._question_name = self.class_name or (category.replace("_", " ") if category else "object")
        self.references = []
        if self.k_shot:
            train_data = getattr(datamodule, "train_data", None)
            paths = sorted(map(str, train_data.samples.image_path)) if train_data is not None else []
            if len(paths) < self.k_shot:
                msg = f"k_shot={self.k_shot} needs at least {self.k_shot} training images, found {len(paths)}."
                raise ValueError(msg)
            selected = random.Random(self.seed).sample(paths, self.k_shot)  # noqa: S311  # nosec B311
            logger.info("Using reference images: %s", selected)
            self.references = [_to_rgb(path) for path in selected]

    @property
    def question(self) -> str:
        """Yes/no question asked about each test image."""
        name = self._question_name
        if self.k_shot:
            return (
                f"The first {self.k_shot} pictures show normal {name} samples. "
                "Does the last picture show a defect or anomaly?"
            )
        return f"Does this picture of a {name} show a defect or anomaly?"

    def validation_step(self, batch: ImageBatch, *args, **kwargs) -> ImageBatch:
        """Score each image with d1's P(yes).

        Args:
            batch (ImageBatch): Batch with ``image_path`` set.
            *args: Unused.
            **kwargs: Unused.

        Returns:
            ImageBatch: Batch with ``pred_score`` set.
        """
        del args, kwargs
        assert batch.image_path is not None
        self.client.load(self.device)
        scores = self.client.score([_to_rgb(path) for path in batch.image_path], self.references, self.question)
        return batch.update(pred_score=torch.tensor(scores, device=self.device))

    def test_step(self, batch: ImageBatch, *args, **kwargs) -> ImageBatch:  # type: ignore[override]
        """Redirect to validation step."""
        return self.validation_step(batch, *args, **kwargs)

    def predict_step(self, batch: ImageBatch, *args, **kwargs) -> ImageBatch:  # type: ignore[override]
        """Redirect to validation step."""
        return self.validation_step(batch, *args, **kwargs)

    @property
    def learning_type(self) -> LearningType:
        """ZERO_SHOT when ``k_shot`` is 0, else FEW_SHOT."""
        return LearningType.ZERO_SHOT if self.k_shot == 0 else LearningType.FEW_SHOT

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """No trainer arguments; d1 is not trained."""
        return {}

    def configure_post_processor(self) -> PostProcessor:
        """Keep raw P(yes) scores and apply the configured fixed threshold.

        Validation data must not replace D1Ad's user-configured decision threshold with a learned threshold.

        Returns:
            PostProcessor: Post-processor with a fixed image threshold.
        """
        return _D1AdPostProcessor(enable_normalization=False, image_sensitivity=1 - self.threshold)

    @staticmethod
    def configure_evaluator() -> Evaluator:
        """Image AUROC and image F1.

        Returns:
            Evaluator: Evaluator with image-level metrics.
        """
        image_auroc = AUROC(fields=["pred_score", "gt_label"], prefix="image_")
        image_f1score = F1Score(fields=["pred_label", "gt_label"], prefix="image_")
        return Evaluator(test_metrics=[image_auroc, image_f1score])

    @staticmethod
    def _export_not_supported_message() -> None:
        logger.warning("Exporting the model is not supported for D1Ad. Skipping...")

    def to_torch(self, *_, **__) -> None:  # type: ignore[override]
        """Skip export to torch."""
        return self._export_not_supported_message()

    def to_onnx(self, *_, **__) -> None:  # type: ignore[override]
        """Skip export to onnx."""
        return self._export_not_supported_message()

    def to_openvino(self, *_, **__) -> None:  # type: ignore[override]
        """Skip export to openvino."""
        return self._export_not_supported_message()
