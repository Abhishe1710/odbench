"""Latency and memory measurement for one model on one execution provider."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import psutil

from .runtime import create_session, make_inputs


class PeakRssSampler:
    """Samples this process's resident memory in the background and keeps the peak."""

    def __init__(self, interval_s: float = 0.005):
        self._proc = psutil.Process(os.getpid())
        self._interval = interval_s
        self._stop = threading.Event()
        self.peak = self._proc.memory_info().rss
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            self._stop.wait(self._interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._proc.memory_info().rss)


@dataclass
class BenchResult:
    model: str
    providers_used: list[str]
    provider_fell_back: bool
    batch: int
    iterations: int
    model_size_mb: float
    load_ms: float
    first_run_ms: float
    latency_ms: dict = field(default_factory=dict)
    throughput_ips: float = 0.0
    rss_baseline_mb: float = 0.0
    rss_peak_mb: float = 0.0
    memory_added_mb: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _stats(samples_ms: list[float]) -> dict:
    arr = np.asarray(samples_ms)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def run_benchmark(model_path: str, providers: list[str] | None = None, batch: int = 1,
                  warmup: int = 10, iterations: int = 100, threads: int | None = None,
                  overrides: dict[str, int] | None = None) -> BenchResult:
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    proc = psutil.Process(os.getpid())
    baseline = proc.memory_info().rss
    with PeakRssSampler() as sampler:
        t0 = time.perf_counter()
        session, choice = create_session(model_path, providers, threads)
        load_ms = (time.perf_counter() - t0) * 1000
        feeds = make_inputs(session, batch=batch, overrides=overrides)

        t0 = time.perf_counter()
        session.run(None, feeds)
        first_ms = (time.perf_counter() - t0) * 1000
        for _ in range(warmup):
            session.run(None, feeds)
        samples = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            session.run(None, feeds)
            samples.append((time.perf_counter() - t0) * 1000)

    lat = _stats(samples)
    mb = 1024 * 1024
    return BenchResult(
        model=os.path.basename(model_path),
        providers_used=choice.used,
        provider_fell_back=choice.fell_back,
        batch=batch,
        iterations=iterations,
        model_size_mb=os.path.getsize(model_path) / mb,
        load_ms=load_ms,
        first_run_ms=first_ms,
        latency_ms=lat,
        throughput_ips=batch * 1000 / lat["mean"],
        rss_baseline_mb=baseline / mb,
        rss_peak_mb=sampler.peak / mb,
        memory_added_mb=max(0.0, (sampler.peak - baseline) / mb),
    )
