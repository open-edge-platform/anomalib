# L2BT

## Architecture

```{eval-rst}
.. image:: ../../../../../images/l2bt/architecture.jpg
    :alt: L2BT Architecture
```

L2BT uses a configurable DINOv2 or DINOv3 teacher backbone loaded through
`timm`. DINOv3 weights require accepting
[Meta's DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE)
on Hugging Face before downloading; anomalib does not bundle these weights.
Dimensions not divisible by the encoder patch size are edge-padded internally,
while anomaly maps retain the configured input size.

```{eval-rst}
.. automodule:: anomalib.models.image.l2bt.lightning_model
   :members: L2BT
   :show-inheritance:
```

```{eval-rst}
.. automodule:: anomalib.models.image.l2bt.torch_model
   :members: L2BTModel
   :show-inheritance:
```
