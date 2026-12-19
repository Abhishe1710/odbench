"""odbench: measure whether an ONNX model is ready to ship on a target device.

It answers the questions an on-device AI release review asks: how fast is it
(p50/p95 latency), how much memory does it need, how much quality does INT8
quantization cost, and does it pass the acceptance criteria for this device?
"""

__version__ = "0.1.0"
