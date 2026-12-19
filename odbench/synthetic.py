"""Build small ONNX models without the `onnx` package.

Writing the protobuf directly keeps the benchmark self-contained: CI and new
machines can produce a deterministic test model with only onnxruntime installed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FLOAT = 1  # TensorProto.DataType.FLOAT


def _varint(value: int) -> bytes:
    out = bytearray()
    value &= (1 << 64) - 1  # two's complement for negative int64
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _int(field: int, value: int) -> bytes:
    return _key(field, 0) + _varint(value)


def _bytes(field: int, value: bytes) -> bytes:
    return _key(field, 2) + _varint(len(value)) + value


def _str(field: int, value: str) -> bytes:
    return _bytes(field, value.encode())


def _tensor(name: str, array: np.ndarray) -> bytes:
    array = np.ascontiguousarray(array, dtype="<f4")
    dims = b"".join(_int(1, d) for d in array.shape)
    return dims + _int(2, FLOAT) + _str(8, name) + _bytes(9, array.tobytes())


def _value_info(name: str, shape: list[int | str]) -> bytes:
    dims = b"".join(
        _bytes(1, _str(2, d) if isinstance(d, str) else _int(1, d)) for d in shape
    )
    tensor_type = _int(1, FLOAT) + _bytes(2, dims)
    return _str(1, name) + _bytes(2, _bytes(1, tensor_type))


def _node(op: str, inputs: list[str], outputs: list[str], name: str) -> bytes:
    return (
        b"".join(_str(1, i) for i in inputs)
        + b"".join(_str(2, o) for o in outputs)
        + _str(3, name)
        + _str(4, op)
    )


def make_mlp(
    path: str | Path,
    in_dim: int = 256,
    hidden: int = 512,
    out_dim: int = 10,
    layers: int = 3,
    seed: int = 0,
) -> Path:
    """Write a float32 MLP classifier: [batch, in_dim] -> [batch, out_dim] logits."""
    if layers < 1:
        raise ValueError("layers must be >= 1")
    rng = np.random.default_rng(seed)
    nodes, inits = [], []
    current, width = "input", in_dim
    for i in range(layers):
        last = i == layers - 1
        nxt = out_dim if last else hidden
        w = rng.normal(0, np.sqrt(2 / width), (width, nxt)).astype(np.float32)
        b = rng.normal(0, 0.01, (nxt,)).astype(np.float32)
        inits += [_tensor(f"W{i}", w), _tensor(f"B{i}", b)]
        nodes.append(_node("MatMul", [current, f"W{i}"], [f"mm{i}"], f"matmul_{i}"))
        add_out = "logits" if last else f"add{i}"
        nodes.append(_node("Add", [f"mm{i}", f"B{i}"], [add_out], f"add_{i}"))
        if not last:
            nodes.append(_node("Relu", [add_out], [f"relu{i}"], f"relu_{i}"))
            current = f"relu{i}"
        width = nxt
    graph = (
        b"".join(_bytes(1, n) for n in nodes)
        + _str(2, "odbench_mlp")
        + b"".join(_bytes(5, t) for t in inits)
        + _bytes(11, _value_info("input", ["batch", in_dim]))
        + _bytes(12, _value_info("logits", ["batch", out_dim]))
    )
    model = (
        _int(1, 8)  # IR version 8
        + _str(2, "odbench")
        + _bytes(7, graph)
        + _bytes(8, _str(1, "") + _int(2, 13))  # default domain, opset 13
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model)
    return path


__all__ = ["make_mlp"]
