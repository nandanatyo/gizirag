"""Measurement helpers for computational performance (Tabel 4.17, K1 to K4)."""

from __future__ import annotations

import os
import pickle
import platform
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from importlib import metadata

import numpy as np
import psutil


@dataclass
class Measurement:
    seconds: float = 0.0
    peak_rss_mb: float = 0.0
    rss_increase_mb: float = 0.0
    cuda_peak_mb: float | None = None
    extra: dict = field(default_factory=dict)


@contextmanager
def measure(sample_interval_s: float = 0.005) -> Iterator[Measurement]:
    """Wall-clock time and peak resident memory of the enclosed block.

    A background thread samples the process RSS, so short peaks inside library calls
    (e.g. while FAISS or PyTorch allocate) are captured as well.
    """
    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss
    peak = baseline
    stop = threading.Event()

    def sampler() -> None:
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, process.memory_info().rss)
            stop.wait(sample_interval_s)

    cuda = _cuda()
    if cuda is not None:
        cuda.reset_peak_memory_stats()
    thread = threading.Thread(target=sampler, daemon=True)
    result = Measurement()
    thread.start()
    start = time.perf_counter()
    try:
        yield result
    finally:
        result.seconds = time.perf_counter() - start
        stop.set()
        thread.join()
        peak = max(peak, process.memory_info().rss)
        result.peak_rss_mb = peak / 2**20
        result.rss_increase_mb = (peak - baseline) / 2**20
        if cuda is not None:
            cuda.synchronize()
            result.cuda_peak_mb = cuda.max_memory_allocated() / 2**20


def _cuda():
    try:
        import torch

        return torch.cuda if torch.cuda.is_available() else None
    except ImportError:
        return None


def pickled_size_mb(obj: object) -> float:
    return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)) / 2**20


def latency_summary(seconds: Sequence[float]) -> dict[str, float]:
    ms = np.asarray(seconds) * 1000.0
    return {
        "n": int(ms.size),
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "mean_ms": float(ms.mean()),
    }


def environment_info() -> dict[str, object]:
    """Hardware and library versions, stored next to every benchmark result."""
    info: dict[str, object] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
    }
    cuda = _cuda()
    if cuda is not None:
        info["gpu"] = cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(cuda.get_device_properties(0).total_memory / 2**30, 1)
    for package in (
        "numpy",
        "faiss-cpu",
        "faiss-gpu",
        "torch",
        "sentence-transformers",
        "openai",
        "ragas",
        "bert-score",
        "vllm",
    ):
        with suppress(metadata.PackageNotFoundError):
            info[package] = metadata.version(package)
    return info
