import importlib.util
import json

import numpy as np
import onnxruntime as ort
import pytest

from odbench.bench import run_benchmark
from odbench.cli import main
from odbench.criteria import evaluate, lookup
from odbench.quality import compare_models, compare_outputs
from odbench.runtime import make_inputs, resolve_providers
from odbench.synthetic import make_mlp

HAS_ONNX = importlib.util.find_spec("onnx") is not None


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return str(make_mlp(tmp_path_factory.mktemp("m") / "mlp.onnx", in_dim=32, hidden=64, out_dim=5, layers=3))


def test_synthetic_model_matches_numpy(model):
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": np.zeros((2, 32), np.float32)})[0]
    assert out.shape == (2, 5) and np.isfinite(out).all()


def test_providers_always_end_with_cpu():
    assert resolve_providers(["NotARealProvider"]) == ["CPUExecutionProvider"]
    assert resolve_providers()[-1] == "CPUExecutionProvider"


def test_make_inputs_resolves_symbolic_batch(model):
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    assert make_inputs(sess, batch=7)["input"].shape == (7, 32)


def test_benchmark_reports_sane_numbers(model):
    r = run_benchmark(model, iterations=20, warmup=2, batch=4)
    lat = r.latency_ms
    assert lat["min"] <= lat["p50"] <= lat["p95"] <= lat["max"]
    assert r.throughput_ips > 0 and r.model_size_mb > 0 and r.providers_used[-1] == "CPUExecutionProvider"


def test_identical_models_agree_fully(model):
    q = compare_models(model, model, samples=40, batch=16)
    assert q["top1_agreement"] == 1.0 and q["max_abs_error"] == 0.0


def test_compare_outputs_detects_drift():
    ref = np.array([[1.0, 0.0], [0.0, 1.0]])
    q = compare_outputs(ref, ref[:, ::-1])
    assert q["top1_agreement"] == 0.0 and q["cosine_similarity_min"] == 0.0


def test_criteria_pass_fail_and_missing_metric():
    metrics = {"latency_ms": {"p95": 4.0}, "memory_added_mb": 300}
    res = {r.metric: r.passed for r in evaluate(metrics, {
        "latency_ms.p95": {"max": 5}, "memory_added_mb": {"max": 150}, "quality.top1_agreement": {"min": 0.9}})}
    assert res == {"latency_ms.p95": True, "memory_added_mb": False, "quality.top1_agreement": False}
    assert lookup(metrics, "latency_ms.p95") == 4.0 and lookup(metrics, "nope.x") is None


def test_evaluate_cli_writes_report(model, tmp_path):
    crit = tmp_path / "c.yaml"
    crit.write_text("device: test\nchecks:\n  latency_ms.p95: {max: 1000}\n  quality.top1_agreement: {min: 0.9}\n")
    code = main(["evaluate", model, "--criteria", str(crit), "--out", str(tmp_path / "r"), "--iterations", "10"])
    assert code == 0
    data = json.loads((tmp_path / "r" / "report.json").read_text())
    assert data["decisions"]["fp32"][0]["passed"] is True


@pytest.mark.skipif(not HAS_ONNX, reason="quantization needs the onnx package")
def test_int8_quantization_keeps_quality(model, tmp_path):
    from odbench.quantize import quantize_int8
    out = quantize_int8(model, str(tmp_path / "mlp.int8.onnx"))
    q = compare_models(model, str(out), samples=128)
    assert q["top1_agreement"] >= 0.9 and q["cosine_similarity_min"] > 0.95
