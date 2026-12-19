"""Markdown and JSON reports that can be attached to a release review."""
from __future__ import annotations

import json
import platform
from pathlib import Path

from .criteria import CheckResult


def _fmt(v):
    return "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def write_report(out_dir: str | Path, device: str, variants: dict[str, dict],
                 decisions: dict[str, list[CheckResult]]) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    host = f"{platform.system()} {platform.release()} / {platform.machine()} / {platform.processor() or 'cpu'}"
    lines = [f"# On-device readiness report", "", f"- Target profile: **{device}**",
             f"- Measured on: `{host}`", ""]
    lines += ["| Variant | Provider | Size (MB) | p50 (ms) | p95 (ms) | Memory added (MB) | Verdict |",
              "|---|---|---|---|---|---|---|"]
    for name, m in variants.items():
        checks = decisions.get(name, [])
        verdict = "PASS" if checks and all(c.passed for c in checks) else ("FAIL" if checks else "-")
        lines.append(f"| {name} | {m['providers_used'][0]} | {m['model_size_mb']:.2f} | "
                     f"{m['latency_ms']['p50']:.3f} | {m['latency_ms']['p95']:.3f} | "
                     f"{m['memory_added_mb']:.1f} | {verdict} |")
    for name, checks in decisions.items():
        lines += ["", f"## {name}: acceptance checks", "", "| Metric | Value | Limit | Result |", "|---|---|---|---|"]
        lines += [f"| `{c.metric}` | {_fmt(c.value)} | {c.limit} | {'pass' if c.passed else 'FAIL'} |" for c in checks]
    md = out / "report.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    js = out / "report.json"
    js.write_text(json.dumps({"device": device, "host": host, "variants": variants,
                              "decisions": {k: [c.__dict__ for c in v] for k, v in decisions.items()}},
                             indent=2), encoding="utf-8")
    return md, js
