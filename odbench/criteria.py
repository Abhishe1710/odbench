"""Acceptance criteria: turn measured metrics into a release pass/fail decision."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CheckResult:
    metric: str
    value: float | None
    limit: str
    passed: bool


def load_criteria(path: str | Path) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data.get("checks"), dict):
        raise ValueError("Criteria file needs a 'checks' mapping")
    return data


def lookup(metrics: dict, dotted: str):
    node = metrics
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def evaluate(metrics: dict, checks: dict) -> list[CheckResult]:
    """Each check is {'max': x} and/or {'min': y}. A missing metric fails the check."""
    results = []
    for metric, rule in checks.items():
        value = lookup(metrics, metric)
        lo, hi = rule.get("min"), rule.get("max")
        parts = ([f">= {lo}"] if lo is not None else []) + ([f"<= {hi}"] if hi is not None else [])
        ok = isinstance(value, (int, float))
        if ok and lo is not None:
            ok = value >= lo
        if ok and hi is not None:
            ok = value <= hi
        results.append(CheckResult(metric, value if isinstance(value, (int, float)) else None,
                                   " and ".join(parts), bool(ok)))
    return results
