# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the d1 client used by D1Ad."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image

from anomalib.models.image.d1_ad.client import D1Client, _check_transformers, _dtype_for, _to_rgb


def test_check_transformers_too_old() -> None:
    """An old transformers raises an ImportError with the install hint."""
    with (
        patch("anomalib.models.image.d1_ad.client.version", return_value="4.57.0"),
        pytest.raises(ImportError, match=r"transformers>=5\.19"),
    ):
        _check_transformers()


def test_check_transformers_ok() -> None:
    """A recent transformers passes the check."""
    with patch("anomalib.models.image.d1_ad.client.version", return_value="5.19.0"):
        _check_transformers()


def test_dtype_for() -> None:
    """bf16 on CUDA, fp32 on CPU."""
    assert _dtype_for(torch.device("cpu")) is torch.float32
    assert _dtype_for(torch.device("cuda")) is torch.bfloat16


@pytest.mark.parametrize("mode", ["L", "RGBA", "I;16"])
def test_to_rgb(tmp_path: Path, mode: str) -> None:
    """Grayscale, RGBA and 16-bit images are converted to RGB."""
    path = tmp_path / "img.png"
    Image.new(mode, (8, 8)).save(path)
    assert _to_rgb(path).mode == "RGB"


def test_score_sends_references_then_image() -> None:
    """Each request has the references followed by the test image, and the noul answer is returned."""
    client = D1Client("x", None)
    client.model = MagicMock()
    client.model.system_one_batch.return_value = [
        {"answers": {"anomaly": {"noul": 0.8}}},
        {"answers": {"anomaly": {"noul": 0.1}}},
    ]
    ref, img_a, img_b = (Image.new("RGB", (4, 4)) for _ in range(3))

    assert client.score([img_a, img_b], [ref], "q?") == [0.8, 0.1]
    requests = client.model.system_one_batch.call_args.args[0]
    question = {"anomaly": {"type": "noul", "instructions": "q?"}}
    assert requests == [(None, question, [ref, img_a]), (None, question, [ref, img_b])]


def test_score_before_load_raises() -> None:
    """Scoring without loading the model gives a clear error."""
    with pytest.raises(RuntimeError, match="load"):
        D1Client("x", None).score([], [], "q?")


def test_load_is_idempotent() -> None:
    """The weights are loaded once, pinned to the revision, with remote code enabled."""
    client = D1Client("LiquidAI/d1-2B", "abc")
    with (
        patch("anomalib.models.image.d1_ad.client._check_transformers"),
        patch("transformers.AutoModel.from_pretrained") as from_pretrained,
    ):
        client.load(torch.device("cpu"))
        client.load(torch.device("cpu"))
    from_pretrained.assert_called_once_with(
        "LiquidAI/d1-2B",
        revision="abc",
        trust_remote_code=True,
        dtype=torch.float32,
    )
    assert client.model is not None
