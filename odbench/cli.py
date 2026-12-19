"""Command line: odbench synth | bench | quantize | compare | evaluate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .bench import run_benchmark
from .criteria import evaluate, load_criteria
from .quality import compare_models
from .quantize import quantize_int8
from .report import write_report
from .runtime import available_providers
from .synthetic import make_mlp


def _providers(text: str | None):
    return [p.strip() for p in text.split(",") if p.strip()] if text else None


def cmd_evaluate(args) -> int:
    criteria = load_criteria(args.criteria)
    checks = criteria["checks"]
    variants, decisions = {}, {}
    candidates = {"fp32": args.model}
    if args.quantize:
        int8 = Path(args.out) / (Path(args.model).stem + ".int8.onnx")
        candidates["int8"] = str(quantize_int8(args.model, str(int8)))
    for name, path in candidates.items():
        metrics = run_benchmark(path, _providers(args.providers), args.batch,
                                args.warmup, args.iterations).to_dict()
        if name != "fp32":
            metrics["quality"] = compare_models(args.model, path, samples=args.quality_samples)
        else:
            metrics["quality"] = {"top1_agreement": 1.0, "cosine_similarity_min": 1.0,
                                  "max_abs_error": 0.0, "mean_abs_error": 0.0}
        variants[name] = metrics
        decisions[name] = evaluate(metrics, checks)
    md, _ = write_report(args.out, criteria.get("device", "unspecified"), variants, decisions)
    print(md.read_text(encoding="utf-8"))
    shippable = [n for n, d in decisions.items() if all(c.passed for c in d)]
    print("Shippable variants:", ", ".join(shippable) or "none")
    return 0 if shippable else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="odbench", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="write a synthetic MLP model")
    s.add_argument("output"); s.add_argument("--in-dim", type=int, default=256)
    s.add_argument("--hidden", type=int, default=512); s.add_argument("--out-dim", type=int, default=10)
    s.add_argument("--layers", type=int, default=3)

    sub.add_parser("providers", help="list execution providers on this machine")

    b = sub.add_parser("bench", help="measure latency and memory")
    b.add_argument("model"); b.add_argument("--providers"); b.add_argument("--batch", type=int, default=1)
    b.add_argument("--warmup", type=int, default=10); b.add_argument("--iterations", type=int, default=100)

    q = sub.add_parser("quantize", help="INT8 dynamic quantization")
    q.add_argument("model"); q.add_argument("output")

    c = sub.add_parser("compare", help="output drift between two models")
    c.add_argument("reference"); c.add_argument("candidate"); c.add_argument("--samples", type=int, default=256)

    e = sub.add_parser("evaluate", help="benchmark + quality + acceptance criteria report")
    e.add_argument("model"); e.add_argument("--criteria", required=True); e.add_argument("--out", default="reports")
    e.add_argument("--providers"); e.add_argument("--batch", type=int, default=1)
    e.add_argument("--warmup", type=int, default=10); e.add_argument("--iterations", type=int, default=100)
    e.add_argument("--quantize", action="store_true", help="also evaluate an INT8 variant")
    e.add_argument("--quality-samples", type=int, default=256)

    args = p.parse_args(argv)
    if args.cmd == "synth":
        print(make_mlp(args.output, args.in_dim, args.hidden, args.out_dim, args.layers))
    elif args.cmd == "providers":
        print("\n".join(available_providers()))
    elif args.cmd == "bench":
        print(json.dumps(run_benchmark(args.model, _providers(args.providers), args.batch,
                                       args.warmup, args.iterations).to_dict(), indent=2))
    elif args.cmd == "quantize":
        print(quantize_int8(args.model, args.output))
    elif args.cmd == "compare":
        print(json.dumps(compare_models(args.reference, args.candidate, args.samples), indent=2))
    elif args.cmd == "evaluate":
        return cmd_evaluate(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
