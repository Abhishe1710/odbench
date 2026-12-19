"""Pick an execution provider and build inputs for an ONNX Runtime session."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

# Preferred order for a Windows AI PC: NPU (QNN/OpenVINO), GPU (DirectML/CUDA), then CPU.
DEFAULT_PREFERENCE = [
    "QNNExecutionProvider",
    "OpenVINOExecutionProvider",
    "DmlExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]

_DTYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}


@dataclass(frozen=True)
class ProviderChoice:
    requested: list[str]
    used: list[str]
    fell_back: bool


def available_providers() -> list[str]:
    return list(ort.get_available_providers())


def resolve_providers(requested: list[str] | None = None) -> list[str]:
    """Keep the requested providers that this machine has, always ending with CPU."""
    available = set(available_providers())
    order = requested or DEFAULT_PREFERENCE
    chosen = [p for p in order if p in available and p != "CPUExecutionProvider"]
    return chosen + ["CPUExecutionProvider"]


def create_session(model_path: str, providers: list[str] | None = None,
                   threads: int | None = None) -> tuple[ort.InferenceSession, ProviderChoice]:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        options.intra_op_num_threads = threads
    resolved = resolve_providers(providers)
    session = ort.InferenceSession(model_path, sess_options=options, providers=resolved)
    used = session.get_providers()
    wanted_accelerator = [p for p in (providers or []) if p != "CPUExecutionProvider"]
    fell_back = bool(wanted_accelerator) and not any(p in used for p in wanted_accelerator)
    return session, ProviderChoice(requested=providers or DEFAULT_PREFERENCE, used=used, fell_back=fell_back)


def make_inputs(session: ort.InferenceSession, batch: int = 1,
                overrides: dict[str, int] | None = None, seed: int = 0) -> dict[str, np.ndarray]:
    """Random inputs that match the model signature. Symbolic dims use `overrides` or `batch`."""
    rng = np.random.default_rng(seed)
    overrides = overrides or {}
    feeds = {}
    for meta in session.get_inputs():
        dtype = _DTYPES.get(meta.type)
        if dtype is None:
            raise ValueError(f"Unsupported input type {meta.type} for '{meta.name}'")
        shape = []
        for i, dim in enumerate(meta.shape):
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            elif isinstance(dim, str) and dim in overrides:
                shape.append(overrides[dim])
            else:
                shape.append(batch if i == 0 else overrides.get("*", 1))
        if np.issubdtype(dtype, np.floating):
            feeds[meta.name] = rng.standard_normal(shape).astype(dtype)
        elif dtype is np.bool_:
            feeds[meta.name] = rng.integers(0, 2, shape).astype(bool)
        else:
            feeds[meta.name] = rng.integers(0, 100, shape).astype(dtype)
    return feeds
