from __future__ import annotations
import datetime as dt
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from . import __version__
from .build_info import build_info
from .ops import fused_masked_rms_norm
from .reference import fused_masked_rms_norm_reference


def _sync(device):
    if device.upper() == "GPU":
        tf.experimental.async_wait()


def _measure(fn, warmup, iterations, device):
    for _ in range(warmup): fn()
    _sync(device)
    samples = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        fn()
        _sync(device)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return samples


def benchmark(batch, sequence, hidden, iterations, device, output, warmup=10):
    if min(batch, sequence, hidden, iterations) <= 0:
        raise ValueError("batch, sequence, hidden, and iterations must be positive")
    if device.upper() == "GPU" and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("GPU requested but TensorFlow exposes no compatible GPU")
    dev = "/GPU:0" if device.upper()=="GPU" else "/CPU:0"
    with tf.device(dev):
        x = tf.random.normal([batch, sequence, hidden])
        mask = tf.random.uniform([batch, sequence]) > 0.2
        gamma = tf.ones([hidden])
        custom = tf.function(lambda: fused_masked_rms_norm(x, mask, gamma))
        reference = tf.function(lambda: fused_masked_rms_norm_reference(x, mask, gamma))
        def custom_backward():
            with tf.GradientTape() as tape:
                tape.watch([x, gamma])
                loss = tf.reduce_sum(fused_masked_rms_norm(x, mask, gamma))
            return tape.gradient(loss, [x, gamma])

        def reference_backward():
            with tf.GradientTape() as tape:
                tape.watch([x, gamma])
                loss = tf.reduce_sum(fused_masked_rms_norm_reference(x, mask, gamma))
            return tape.gradient(loss, [x, gamma])

        custom_fb = tf.function(custom_backward)
        reference_fb = tf.function(reference_backward)
        custom()
        reference()
        _sync(device)
        c = _measure(custom, warmup, iterations, device)
        r = _measure(reference, warmup, iterations, device)
        cfb = _measure(custom_fb, warmup, iterations, device)
        rfb = _measure(reference_fb, warmup, iterations, device)
        a = custom()
        b = reference()
        abs_err = float(tf.reduce_max(tf.abs(a - b)))
        rel_err = float(tf.reduce_max(tf.abs(a - b) / (tf.abs(b) + 1e-7)))
    def stats(v):
        return {"median_ms":statistics.median(v),"mean_ms":statistics.mean(v),"stddev_ms":statistics.pstdev(v),
                "p90_ms":float(np.percentile(v,90)),"p95_ms":float(np.percentile(v,95)),"p99_ms":float(np.percentile(v,99))}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    info = build_info()
    report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": commit,
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "package": __version__,
        "cpu_model": platform.processor() or "unknown",
        "gpu_model": [d.name for d in tf.config.list_physical_devices("GPU")] or None,
        "cuda_version": tf.sysconfig.get_build_info().get("cuda_version"),
        "compiler": info.get("native", {}).get("compiler"),
        "dtype": "float32",
        "shape": [batch, sequence, hidden],
        "warmup_iterations": warmup,
        "measured_iterations": iterations,
        "device": device.upper(),
        "synchronization": (
            "tf.experimental.async_wait"
            if device.upper() == "GPU"
            else "synchronous CPU eager boundary"
        ),
        "custom_forward": stats(c),
        "reference_forward": stats(r),
        "custom_forward_backward": stats(cfb),
        "reference_forward_backward": stats(rfb),
        "max_absolute_error": abs_err,
        "max_relative_error": rel_err,
    }
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    (path / "benchmark.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report
