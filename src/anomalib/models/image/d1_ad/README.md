# D1-AD: Zero-/Few-Shot Anomaly Detection with Liquid AI d1

This model uses [Liquid AI d1](https://huggingface.co/LiquidAI/d1-2B) decision models for image anomaly detection.

Model Type: Classification

## Description

d1 answers typed questions about pictures in one forward pass and returns a probability for each answer, without
generating text. D1-AD asks one yes/no question per test image, "Does this picture of a {category} show a defect or
anomaly?", and uses d1's P(yes) as the image anomaly score.

In few-shot mode (`k_shot > 0`), `k_shot` normal images from the training set are shown before the test image in
the same call, and the question becomes "The first {k} pictures show normal {category} samples. Does the last
picture show a defect or anomaly?". The reference images are sampled with a fixed seed, so runs repeat.

The anomaly score is d1's raw P(yes); it is not rescaled. An image is labelled anomalous when P(yes) is above
`threshold` (0.5 by default). The model does not produce anomaly maps, and it cannot be exported to ONNX, OpenVINO
or Torch.

## Architecture

![D1-AD Architecture](/docs/source/images/d1_ad/architecture.png "D1-AD Architecture")

A 2-shot example on MVTec AD bottle. d1 reads the reference images, the test image and the yes/no question in one
forward pass and returns P(yes), which is the anomaly score. No text is generated and no weights are trained.

## Installation

D1-AD needs `transformers>=5.19`:

```bash
pip install "transformers>=5.19"
```

The weights (about 4 GB) and the model code are downloaded from Hugging Face on first use. The model code runs with
`trust_remote_code=True`, pinned to a fixed `revision` by default.

## License

The d1 weights and model code are released by Liquid AI under the
[LFM Open License v1.0](https://huggingface.co/LiquidAI/d1-2B/blob/8d1a2371d74692795ed438fef5c425f2978c80f0/LICENSE),
not under anomalib's Apache-2.0 license. In short:

- **Research and non-commercial use** is free, with no revenue limit.
- **Commercial use** is allowed only if your organization, counted together with the entities it controls or is
  controlled by, has less than 10 million US dollars in annual revenue. Above that, commercial use is not covered by
  the license; you need a separate agreement with Liquid AI.
- **Redistribution** of the weights, or of a modified or fine-tuned version, is allowed if you include a copy of the
  license, mark the files you changed, and keep the existing copyright and attribution notices.
- **Patents:** the license includes a patent grant, which ends if you sue claiming that the model infringes a patent.
  The whole license ends if you break its terms, and you must then delete your copies.
- **Compatibility with anomalib:** anomalib does not ship or redistribute the d1 weights. They are downloaded from
  Hugging Face when the model first runs. The `D1Ad` code only calls d1's interfaces, which the LFM license does not
  count as a derivative work, so anomalib's code, including `D1Ad`, stays under Apache-2.0. Running `D1Ad` means you
  use the d1 weights, so their license applies to you, and a product that ships anomalib together with the d1
  weights must follow both licenses. Because of the revenue limit, the LFM license is more restrictive than
  Apache-2.0 and is not an OSI-approved open-source license.

This is a summary, not legal advice. Read the full license before you use d1 commercially.

## Usage

### 0-Shot

`anomalib test --model D1Ad --data MVTecAD`

### 2-Shot

`anomalib test --model D1Ad --model.k_shot 2 --data MVTecAD`

```python
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import D1Ad

engine = Engine()
engine.test(model=D1Ad(k_shot=2), datamodule=MVTecAD(category="bottle"))
```

## Parameters

| Parameter  | Type        | Description                                                                                          | Default          |
| :--------- | :---------- | :--------------------------------------------------------------------------------------------------- | :--------------- |
| model_name | str         | Hugging Face id of the d1 checkpoint.                                                                | `LiquidAI/d1-2B` |
| revision   | str \| None | Checkpoint revision. Pinned to a known d1-2B commit; set it when you change `model_name`.            | pinned commit    |
| k_shot     | int         | Number of normal reference images shown before each test image. `0` is zero-shot.                    | `0`              |
| class_name | str \| None | Object name used in the question. Defaults to the datamodule's category, or `object` if it has none. | `null`           |
| threshold  | float       | P(yes) above which an image is labelled anomalous.                                                   | `0.5`            |
| seed       | int         | Seed for sampling the reference images.                                                              | `42`             |

## Benchmark

All results were gathered with seed `42` on one NVIDIA RTX 3090 in bf16, with `LiquidAI/d1-2B` at revision
`8d1a2371d74692795ed438fef5c425f2978c80f0` and transformers `5.24.1`. Each category was run with:

```python
Engine(limit_val_batches=0).test(model=D1Ad(k_shot=k), datamodule=datamodule)
```

`limit_val_batches=0` skips the validation pass, which D1-AD does not need, so each image goes through d1 once.

Image AUROC is the number to compare with other models. Image F1 is measured at the fixed 0.5 threshold, so it shows
how well d1's own probabilities are calibrated. Other models' READMEs report F1 at a threshold fitted on the
validation data, so the F1 numbers are not directly comparable.

Takeaways from these runs:

- Showing 1 or 2 normal images helps on MVTec AD (mean AUROC 0.920 zero-shot, 0.966 with 2 images) and VisA
  (0.909 to 0.931).
- 4 images does not help further and hurts on VisA (0.867), with large drops on some categories such as candle.
- MVTec AD 2 is much harder for d1 (mean AUROC 0.63 to 0.68), as it is for most models.

### [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)

#### Image AUROC

|        |  Avg  | Bottle | Cable | Capsule | Carpet | Grid  | Hazelnut | Leather | Metal Nut | Pill  | Screw | Tile  | Toothbrush | Transistor | Wood  | Zipper |
| ------ | :---: | :----: | :---: | :-----: | :----: | :---: | :------: | :-----: | :-------: | :---: | :---: | :---: | :--------: | :--------: | :---: | :----: |
| 0-shot | 0.920 | 0.964  | 0.922 |  0.922  | 0.996  | 0.998 |  0.970   |  0.999  |   0.976   | 0.811 | 0.835 | 0.775 |   0.886    |   0.805    | 1.000 | 0.946  |
| 1-shot | 0.955 | 0.978  | 0.938 |  0.956  | 0.994  | 0.998 |  0.956   |  0.999  |   0.992   | 0.936 | 0.843 | 0.954 |   0.985    |   0.855    | 0.993 | 0.951  |
| 2-shot | 0.966 | 0.991  | 0.930 |  0.973  | 0.995  | 0.999 |  0.953   |  0.999  |   0.983   | 0.953 | 0.892 | 0.961 |   1.000    |   0.890    | 0.999 | 0.967  |
| 4-shot | 0.957 | 0.982  | 0.923 |  0.967  | 0.986  | 0.983 |  0.926   |  0.999  |   0.995   | 0.955 | 0.860 | 0.973 |   1.000    |   0.846    | 0.997 | 0.958  |

#### Image F1 Score (threshold 0.5)

|        |  Avg  | Bottle | Cable | Capsule | Carpet | Grid  | Hazelnut | Leather | Metal Nut | Pill  | Screw | Tile  | Toothbrush | Transistor | Wood  | Zipper |
| ------ | :---: | :----: | :---: | :-----: | :----: | :---: | :------: | :-----: | :-------: | :---: | :---: | :---: | :--------: | :--------: | :---: | :----: |
| 0-shot | 0.834 | 0.885  | 0.829 |  0.698  | 0.947  | 0.964 |  0.889   |  0.972  |   0.760   | 0.918 | 0.636 | 0.800 |   0.873    |   0.694    | 0.947 | 0.700  |
| 1-shot | 0.856 | 0.933  | 0.860 |  0.809  | 0.941  | 0.974 |  0.871   |  0.797  |   0.873   | 0.914 | 0.613 | 0.916 |   0.949    |   0.778    | 0.899 | 0.720  |
| 2-shot | 0.897 | 0.968  | 0.897 |  0.828  | 0.965  | 0.983 |  0.862   |  0.961  |   0.938   | 0.951 | 0.624 | 0.957 |   0.984    |   0.795    | 0.947 | 0.792  |
| 4-shot | 0.825 | 0.914  | 0.872 |  0.809  | 0.947  | 0.874 |  0.727   |  0.871  |   0.973   | 0.909 | 0.568 | 0.865 |   0.909    |   0.783    | 0.571 | 0.786  |

### [VisA](https://github.com/amazon-science/spot-diff)

#### Image AUROC

|        |  Avg  | Candle | Capsules | Cashew | Chewinggum | Fryum | Macaroni1 | Macaroni2 | Pcb1  | Pcb2  | Pcb3  | Pcb4  | Pipe Fryum |
| ------ | :---: | :----: | :------: | :----: | :--------: | :---: | :-------: | :-------: | :---: | :---: | :---: | :---: | :--------: |
| 0-shot | 0.909 | 0.975  |  0.984   | 0.932  |   0.993    | 0.956 |   0.904   |   0.724   | 0.704 | 0.887 | 0.872 | 0.988 |   0.987    |
| 1-shot | 0.925 | 0.969  |  0.984   | 0.876  |   0.995    | 0.957 |   0.915   |   0.745   | 0.876 | 0.905 | 0.909 | 0.981 |   0.992    |
| 2-shot | 0.931 | 0.971  |  0.984   | 0.906  |   0.997    | 0.970 |   0.923   |   0.765   | 0.896 | 0.896 | 0.908 | 0.986 |   0.965    |
| 4-shot | 0.867 | 0.624  |  0.984   | 0.768  |   0.994    | 0.972 |   0.891   |   0.766   | 0.698 | 0.867 | 0.903 | 0.983 |   0.957    |

#### Image F1 Score (threshold 0.5)

|        |  Avg  | Candle | Capsules | Cashew | Chewinggum | Fryum | Macaroni1 | Macaroni2 | Pcb1  | Pcb2  | Pcb3  | Pcb4  | Pipe Fryum |
| ------ | :---: | :----: | :------: | :----: | :--------: | :---: | :-------: | :-------: | :---: | :---: | :---: | :---: | :--------: |
| 0-shot | 0.780 | 0.880  |  0.901   | 0.540  |   0.958    | 0.824 |   0.762   |   0.612   | 0.621 | 0.788 | 0.612 | 0.933 |   0.930    |
| 1-shot | 0.699 | 0.821  |  0.889   | 0.450  |   0.824    | 0.795 |   0.671   |   0.365   | 0.786 | 0.843 | 0.582 | 0.893 |   0.473    |
| 2-shot | 0.767 | 0.870  |  0.870   | 0.540  |   0.907    | 0.876 |   0.693   |   0.436   | 0.807 | 0.829 | 0.710 | 0.935 |   0.734    |
| 4-shot | 0.603 | 0.655  |  0.895   | 0.387  |   0.765    | 0.851 |   0.485   |   0.228   | 0.667 | 0.768 | 0.667 | 0.795 |   0.077    |

### [MVTec AD 2 (public test)](https://www.mvtec.com/company/research/datasets/mvtec-ad-2)

#### Image AUROC

|        |  Avg  |  Can  | Fabric | Fruit Jelly | Rice  | Sheet Metal | Vial  | Wallplugs | Walnuts |
| ------ | :---: | :---: | :----: | :---------: | :---: | :---------: | :---: | :-------: | :-----: |
| 0-shot | 0.634 | 0.704 | 0.435  |    0.609    | 0.670 |    0.668    | 0.557 |   0.535   |  0.896  |
| 1-shot | 0.650 | 0.642 | 0.473  |    0.664    | 0.687 |    0.618    | 0.682 |   0.552   |  0.883  |
| 2-shot | 0.644 | 0.442 | 0.589  |    0.515    | 0.712 |    0.722    | 0.642 |   0.629   |  0.898  |
| 4-shot | 0.677 | 0.471 | 0.520  |    0.653    | 0.691 |    0.761    | 0.870 |   0.563   |  0.887  |

#### Image F1 Score (threshold 0.5)

|        |  Avg  |  Can  | Fabric | Fruit Jelly | Rice  | Sheet Metal | Vial  | Wallplugs | Walnuts |
| ------ | :---: | :---: | :----: | :---------: | :---: | :---------: | :---: | :-------: | :-----: |
| 0-shot | 0.392 | 0.000 | 0.395  |    0.400    | 0.065 |    0.747    | 0.743 |   0.000   |  0.784  |
| 1-shot | 0.390 | 0.000 | 0.298  |    0.450    | 0.022 |    0.847    | 0.848 |   0.021   |  0.636  |
| 2-shot | 0.302 | 0.000 | 0.211  |    0.065    | 0.065 |    0.628    | 0.791 |   0.000   |  0.657  |
| 4-shot | 0.290 | 0.000 | 0.233  |    0.000    | 0.000 |    0.676    | 0.712 |   0.000   |  0.696  |

### Sample Results

Each figure shows the 2 reference images d1 sees, then the first normal and the first defective test image of the
category with d1's P(yes) and the resulting label at the 0.5 threshold. The MVTec AD 2 walnut is a miss: the defect
is scored 0.45 and labelled normal.

![Sample Result 1](/docs/source/images/d1_ad/results/0.png "Sample Result 1")

![Sample Result 2](/docs/source/images/d1_ad/results/1.png "Sample Result 2")

![Sample Result 3](/docs/source/images/d1_ad/results/2.png "Sample Result 3")
