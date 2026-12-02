# UniADet

[UniADet](https://arxiv.org/abs/2601.05552) detects anomalies without text prompts. A frozen vision transformer
feeds classification and segmentation heads that the authors trained on an auxiliary dataset. Anomalib downloads
these heads, so nothing is trained on the target data. In few-shot mode, the detector also compares patches with
normal reference images.

## Architecture

```{eval-rst}
.. image:: ../../../../../images/uniadet/architecture.svg
    :alt: UniADet architecture
```

Backbones: OpenAI CLIP ViT-L/14, DINOv2-R ViT-L/14, and DINOv3 ViT-L/16.

## Usage

Accept the terms of the gated [csgaobb/UniADet](https://huggingface.co/csgaobb/UniADet) repository, then run
`pip install anomalib[huggingface]` and `hf auth login`.

```python
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import UniADet

model = UniADet(backbone="dinov2", auxiliary_dataset="visa", k_shot=4)
Engine().test(model=model, datamodule=MVTecAD(category="bottle"))
```

Choose the `auxiliary_dataset` head that differs from your data. Few-shot references come from normal training
images within the datamodule's dataset root or `few_shot_source`. Run `Engine.test` or `Engine.predict` before
exporting a few-shot model.
Scores and maps are not min-max normalized; validation calibrates the label thresholds on the raw scores.

## Benchmarks and deployment

See the [PR validation][validation] for the paper and Engine comparisons and the OpenVINO INT8 results.
Prefer ONNX or OpenVINO FP32/FP16 when close agreement with PyTorch is important.

The [authors confirm](https://github.com/gaobb/UniADet/issues/7#issuecomment-7075731743) that the code and heads
are Apache-2.0. The heads are not bundled. Encoder weights have their own licenses: CLIP (MIT), DINOv2
(Apache-2.0), and DINOv3 (DINOv3 License).

## API

```{eval-rst}
.. automodule:: anomalib.models.image.uniadet.lightning_model
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: anomalib.models.image.uniadet.torch_model
   :members:
   :show-inheritance:
```

[validation]: https://github.com/open-edge-platform/anomalib/pull/3947
