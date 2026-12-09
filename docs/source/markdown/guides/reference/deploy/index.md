# Inference

ONNX and OpenVINO export use math scaled-dot-product attention during graph capture to avoid device-specific fused
attention layout failures. Training and PyTorch inference retain their existing attention backends.

Re-export DFKDE, DFM, FRE, RAD, and UniNet models if an older ONNX or OpenVINO export rejects single-image inputs with a
batch-size mismatch.

On Intel GPUs, OpenVINO can return incorrect RAD anomaly maps at default precision when a batch exceeds the largest
batch previously inferred by the compiled model. For variable batch sizes, pass
`config={"INFERENCE_PRECISION_HINT": "f32"}` to `OpenVINOInferencer`. Alternatively, run the largest intended batch first.

```{eval-rst}
.. automodule:: anomalib.deploy
   :members:
   :exclude-members: Inferencer
   :show-inheritance:
```
