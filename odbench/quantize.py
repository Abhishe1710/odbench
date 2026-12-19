"""INT8 dynamic quantization (weights to int8, activations quantized at run time)."""
from __future__ import annotations

from pathlib import Path


def quantize_int8(model_path: str, output_path: str) -> Path:
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:  # onnxruntime.quantization needs the `onnx` package
        raise RuntimeError("Quantization needs the 'onnx' package: pip install onnx") from exc
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(model_path, str(out), weight_type=QuantType.QInt8)
    return out
