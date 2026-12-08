# D1-AD

D1-AD uses a [Liquid AI d1](https://huggingface.co/LiquidAI/d1-2B) decision model for zero-/few-shot image anomaly
detection. d1 answers "does this picture show a defect or anomaly?" in one forward pass, and its P(yes) is the image
anomaly score. In few-shot mode, `k_shot` normal training images are shown before the test image in the same call.
The model gives image-level scores only (no anomaly maps). It needs `transformers>=5.19`, and the d1 weights use the
LFM Open License v1.0. See the model README for benchmark results.

## Architecture

```{eval-rst}
.. image:: ../../../../../images/d1_ad/architecture.png
    :alt: D1-AD Architecture
```

A 2-shot example on MVTec AD bottle. The vision encoder and projector turn each picture into image tokens. The
LFM3 backbone reads the image tokens and the question tokens in one forward pass. The logits at the answer slot for
the yes and no tokens give P(yes), which is the anomaly score. No text is generated and no weights are trained.

## Sample Results

The 2 reference images d1 sees, then a normal and a defective test image with d1's P(yes) and the label at the 0.5
threshold. The MVTec AD 2 walnut defect is missed.

```{eval-rst}
.. image:: ../../../../../images/d1_ad/results/0.png
```

```{eval-rst}
.. image:: ../../../../../images/d1_ad/results/1.png
```

```{eval-rst}
.. image:: ../../../../../images/d1_ad/results/2.png
```

```{eval-rst}
.. automodule:: anomalib.models.image.d1_ad.lightning_model
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: anomalib.models.image.d1_ad.client
   :members:
   :show-inheritance:
```
