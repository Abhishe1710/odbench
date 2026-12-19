# odbench: on-device AI readiness benchmark

[![ci](https://github.com/Abhishe1710/odbench/actions/workflows/ci.yml/badge.svg)](https://github.com/Abhishe1710/odbench/actions/workflows/ci.yml)

Before an AI feature ships on a laptop, a release review has to answer four questions:

1. **Is it fast enough?** p50 / p95 / p99 latency, cold-start time and throughput.
2. **Does it fit?** Memory added by the model and its file size.
3. **What does compression cost?** Output drift of an INT8 model compared with FP32.
4. **Can we ship it on this device class?** A pass/fail decision against written acceptance criteria.

`odbench` answers all four for any ONNX model on any ONNX Runtime execution provider
(CPU, DirectML, QNN for NPUs, OpenVINO, CUDA), and writes a Markdown/JSON report that can
be attached to a design or release review. CI runs it on Linux and Windows for every commit,
so a regression in latency, memory or quality fails the build.

## Quick start

```sh
pip install -e ".[dev]"             # onnxruntime, numpy, psutil, pyyaml (+ onnx for INT8)
odbench providers                   # what this machine can run on
odbench synth models/mlp.onnx --hidden 1024 --layers 4
odbench evaluate models/mlp.onnx --criteria examples/criteria_thin_laptop_cpu.yaml --quantize
```

On a Windows AI PC, request the GPU or NPU and let odbench fall back to CPU when it is not present:

```sh
pip install onnxruntime-directml
odbench bench your_model.onnx --providers DmlExecutionProvider,CPUExecutionProvider
```

## Acceptance criteria

Criteria are plain YAML, one file per device class, so product, UX and engineering can agree on them:

```yaml
device: "Thin & light laptop, CPU only (fallback path)"
checks:
  latency_ms.p95: {max: 5.0}
  memory_added_mb: {max: 150}
  model_size_mb: {max: 10}
  first_run_ms: {max: 200}
  quality.top1_agreement: {min: 0.98}
  quality.cosine_similarity_min: {min: 0.99}
```

A missing metric fails its check, so a report can never pass by accident.

## Example report (FP32, measured in a Linux container, CPU provider)

| Variant | Provider | Size (MB) | p50 (ms) | p95 (ms) | Memory added (MB) | Verdict |
|---|---|---|---|---|---|---|
| fp32 | CPUExecutionProvider | 9.05 | 0.360 | 0.426 | 27.6 | PASS |

The INT8 rows are produced by the CI job (`--quantize`); download them from the workflow artifacts.

## Design

```
odbench/
  synthetic.py   writes a deterministic ONNX MLP directly as protobuf (no `onnx` dependency)
  runtime.py     provider preference NPU > GPU > CPU, fallback detection, inputs from model signature
  bench.py       warm-up, timed runs, percentiles, background peak-RSS sampling
  quantize.py    INT8 dynamic quantization through onnxruntime.quantization
  quality.py     drift between reference and candidate: max/mean error, cosine, top-1 agreement
  criteria.py    YAML acceptance checks -> pass/fail per metric
  report.py      Markdown + JSON report
  cli.py         synth | providers | bench | quantize | compare | evaluate
```

Decisions worth noting:

- **CPU is always the last provider.** A feature must still work, more slowly, on machines without a GPU or NPU; the report records whether the requested accelerator was actually used.
- **Peak memory is sampled in a background thread**, because the peak happens during session creation and the first run, not at the end.
- **Quality is measured against the original model** on identical inputs, so quantization drift is separated from model accuracy.

## Roadmap

- Power: Windows energy estimation (`powercfg /srumutil`) per run.
- Real workloads: Whisper-tiny encoder and a small language model, with task-level quality metrics.
- Per-operator profiling via ONNX Runtime's profiler to find what blocks NPU offload.

MIT License.
