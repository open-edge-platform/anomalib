# D1-AD

D1-AD uses a [Liquid AI d1](https://huggingface.co/LiquidAI/d1-2B) decision model for zero-/few-shot image anomaly
detection. d1 answers "does this picture show a defect or anomaly?" in one forward pass, and its P(yes) is the image
anomaly score. In few-shot mode, `k_shot` normal training images are shown before the test image in the same call.
The model gives image-level scores only (no anomaly maps). It needs `transformers>=5.19`, and the d1 weights use the
LFM Open License v1.0. See the model README for benchmark results.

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
