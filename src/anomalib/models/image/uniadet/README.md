# UniADet

UniADet is a language-free zero- and few-shot anomaly detector based on
[One Language-Free Foundation Model Is Enough for Universal Vision Anomaly Detection](https://arxiv.org/abs/2601.05552)
by Bin-Bin Gao and Chengjie Wang.

Model Type: Segmentation

## Description

A frozen vision transformer extracts features from five blocks. Separate classification and segmentation heads
compare them with learned normal and anomaly prototypes. The authors trained these heads on an auxiliary dataset.
Anomalib downloads them, so nothing is trained on the target data.

With `k_shot > 0`, the detector also compares each patch with patches of `k` normal reference images of the
target category. This needs no training either.

## Architecture

![UniADet architecture](/docs/source/images/uniadet/architecture.svg)

| `backbone` | Encoder              | Input size |
| ---------- | -------------------- | ---------- |
| `clip`     | OpenAI CLIP ViT-L/14 | 518 × 518  |
| `dinov2`   | DINOv2-R ViT-L/14    | 518 × 518  |
| `dinov3`   | DINOv3 ViT-L/16      | 512 × 512  |

## Usage

The heads are in the gated [csgaobb/UniADet](https://huggingface.co/csgaobb/UniADet) repository. Accept its terms,
then install and log in once:

```bash
pip install anomalib[huggingface]
hf auth login
```

`anomalib test --model UniADet --model.k_shot 4 --data MVTecAD --data.category bottle`

```python
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import UniADet

model = UniADet(backbone="dinov2", auxiliary_dataset="visa", k_shot=4)
Engine().test(model=model, datamodule=MVTecAD(category="bottle"))
```

- `auxiliary_dataset` selects the head (`"mvtec"` or `"visa"`). Use the one that differs from your data.
- Few-shot references come from normal training images within the datamodule's dataset root, or from
  `few_shot_source` (a directory of normal images). They are sampled with replacement using `seed`.
  Use one model per category.
- Full checkpoints and exported models contain the references. Run `Engine.test` or `Engine.predict`
  before exporting a few-shot model.
- Scores and maps are not min-max normalized. Validation calibrates the label thresholds on the raw scores.

## Benchmarks

See the [PR validation][validation] for the MVTec AD and VisA paper comparisons and the MVTec AD Engine check.

## Deployment

Prefer ONNX or OpenVINO FP32/FP16 when close agreement with PyTorch is important.
The [PR validation][validation] records the differences observed with OpenVINO INT8 variants.
Exported inputs must already have the encoder's input size.

## Licenses

The [authors confirm](https://github.com/gaobb/UniADet/issues/7#issuecomment-7075731743) that the UniADet code
and heads are Apache-2.0. Anomalib implements the model independently and does not bundle the heads.
Encoder weights have their own licenses: CLIP (MIT), DINOv2 (Apache-2.0), and DINOv3 (DINOv3 License).

[validation]: https://github.com/open-edge-platform/anomalib/pull/3947
