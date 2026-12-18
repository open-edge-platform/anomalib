# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Client for Liquid AI d1 decision models.

d1 answers typed questions about pictures in one forward pass. ``D1Client`` loads a d1 checkpoint on first use
and asks one yes/no (``noul``) question per image, returning P(yes).
"""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from lightning_utilities.core.imports import module_available
from packaging.version import Version
from PIL import Image

if module_available("transformers"):
    import transformers
else:
    transformers = None

MIN_TRANSFORMERS_VERSION = "5.19"
INSTALL_HINT = (
    f"D1Ad needs transformers>={MIN_TRANSFORMERS_VERSION}. "
    f'Install it with: pip install "transformers>={MIN_TRANSFORMERS_VERSION}"'
)


def _check_transformers() -> None:
    """Raise an ``ImportError`` if transformers is missing or too old for d1."""
    try:
        installed = version("transformers")
    except PackageNotFoundError as error:
        raise ImportError(INSTALL_HINT) from error
    if Version(installed) < Version(MIN_TRANSFORMERS_VERSION):
        msg = f"{INSTALL_HINT} (found {installed})."
        raise ImportError(msg)


def _dtype_for(device: torch.device) -> torch.dtype:
    """Return bf16 on CUDA and fp32 elsewhere, as the d1 model card recommends."""
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def _to_rgb(path: str | Path) -> Image.Image:
    """Open an image file as RGB."""
    with Image.open(path) as image:
        if image.mode.startswith("I"):
            # 16-bit grayscale clips when converted straight to RGB, so scale it to 8 bits first.
            return image.convert("I").point(lambda v: v / 256).convert("RGB")
        return image.convert("RGB")


class D1Client:
    """Load a d1 checkpoint lazily and score images with a yes/no question.

    Args:
        model_name (str): Hugging Face model id, for example ``"LiquidAI/d1-2B"``.
        revision (str | None): Model revision (commit hash or tag). ``None`` uses the default branch.
    """

    def __init__(self, model_name: str, revision: str | None) -> None:
        self.model_name = model_name
        self.revision = revision
        self.model: Any = None

    def load(self, device: torch.device) -> None:
        """Load the weights on ``device`` if they are not loaded yet.

        Args:
            device (torch.device): Device to load the model on.
        """
        if self.model is not None:
            return
        _check_transformers()
        self.model = transformers.AutoModel.from_pretrained(
            self.model_name,
            revision=self.revision,
            trust_remote_code=True,
            dtype=_dtype_for(device),
        )
        self.model = self.model.to(device).eval()

    @torch.inference_mode()
    def score(self, images: list[Image.Image], references: list[Image.Image], question: str) -> list[float]:
        """Return P(yes) to ``question`` for each image, showing ``references`` before it.

        Args:
            images (list[Image.Image]): Images to score.
            references (list[Image.Image]): Normal reference images shown before each image.
            question (str): Yes/no question about the last picture.

        Returns:
            list[float]: P(yes) for each image.

        Raises:
            RuntimeError: If ``load()`` has not been called.
        """
        if self.model is None:
            msg = "Call load() before score()."
            raise RuntimeError(msg)
        questions = {"anomaly": {"type": "noul", "instructions": question}}
        requests = [(None, questions, [*references, image]) for image in images]
        return [float(out["answers"]["anomaly"]["noul"]) for out in self.model.system_one_batch(requests)]
