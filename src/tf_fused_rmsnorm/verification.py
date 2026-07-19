from __future__ import annotations
import datetime as dt
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from .build_info import doctor
from .ops import fused_masked_rms_norm
from .reference import fused_masked_rms_norm_reference


def verify(output):
    tf.random.set_seed(314159)
    x = tf.random.normal([2, 4, 17])
    mask = tf.constant([[True, False, True, True], [False, True, True, False]])
    gamma = tf.random.uniform([17], 0.5, 1.5)
    upstream = tf.random.normal(x.shape)
    with tf.GradientTape() as tape:
        tape.watch([x, gamma])
        y = fused_masked_rms_norm(x, mask, gamma)
        loss = tf.reduce_sum(y * upstream)
    dx, dg = tape.gradient(loss, [x, gamma])
    with tf.GradientTape() as tape:
        tape.watch([x, gamma])
        ref = fused_masked_rms_norm_reference(x, mask, gamma)
        ref_loss = tf.reduce_sum(ref * upstream)
    rdx, rdg = tape.gradient(ref_loss, [x, gamma])
    report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": doctor(),
        "shape": list(x.shape),
        "forward_max_abs_error": float(tf.reduce_max(tf.abs(y-ref))),
        "grad_x_max_abs_error": float(tf.reduce_max(tf.abs(dx-rdx))),
        "grad_gamma_max_abs_error": float(tf.reduce_max(tf.abs(dg-rdg))),
        "all_finite": bool(np.all(np.isfinite(y.numpy())) and np.all(np.isfinite(dx.numpy()))),
    }
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    (path / "verification.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report
