from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import tensorflow as tf
from .benchmark import benchmark
from .build_info import doctor
from .layer import FusedMaskedRMSNormLayer
from .ops import fused_masked_rms_norm
from .reference import fused_masked_rms_norm_reference
from .verification import verify


def demo(args):
    if min(args.batch, args.sequence, args.hidden) <= 0:
        raise ValueError("batch, sequence, and hidden must be positive")
    if args.device.upper() == "GPU" and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("GPU requested but TensorFlow exposes no compatible GPU")
    dtype = getattr(tf, args.dtype)
    dev = "/GPU:0" if args.device.upper() == "GPU" else "/CPU:0"
    with tf.device(dev):
        x = tf.random.normal([args.batch, args.sequence, args.hidden], dtype=dtype)
        mask = tf.random.uniform([args.batch, args.sequence]) > 0.25
        gamma = tf.ones([args.hidden], dtype)
        with tf.GradientTape() as tape:
            tape.watch([x, gamma])
            y = fused_masked_rms_norm(x, mask, gamma)
            loss = tf.reduce_sum(y)
        dx, dg = tape.gradient(loss, [x, gamma])
        ref = fused_masked_rms_norm_reference(x, mask, gamma)
        graph = tf.function(fused_masked_rms_norm)(x, mask, gamma)
        layer = FusedMaskedRMSNormLayer(dtype=dtype)
        ly = layer((x, mask))
    result={"device":args.device.upper(),"shape":list(y.shape),"forward_max_abs_error":float(tf.reduce_max(tf.abs(y-ref))),
            "tf_function_max_abs_error":float(tf.reduce_max(tf.abs(graph-ref))),"keras_max_abs_error":float(tf.reduce_max(tf.abs(ly-ref))),
            "grad_x_finite":bool(tf.reduce_all(tf.math.is_finite(dx))),"grad_gamma_finite":bool(tf.reduce_all(tf.math.is_finite(dg)))}
    print(json.dumps(result, indent=2))
    return 0


class SavedModule(tf.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gamma = tf.Variable(tf.ones([hidden]), name="gamma")

    @tf.function(input_signature=[tf.TensorSpec([None,None,None],tf.float32),tf.TensorSpec([None,None],tf.bool)])
    def __call__(self, x, mask):
        return {"y": fused_masked_rms_norm(x, mask, self.gamma)}


def saved_model_demo(args):
    out = Path(args.output)
    model = SavedModule(17)
    x = tf.random.normal([2, 3, 17])
    mask = tf.constant([[True, False, True], [True, True, False]])
    expected = model(x, mask)["y"]
    tf.saved_model.save(model, str(out))
    loaded = tf.saved_model.load(str(out))
    actual = loaded(x, mask)["y"]
    result = {"output": str(out), "max_abs_error": float(tf.reduce_max(tf.abs(expected - actual))),
              "note": "Load tf_fused_rmsnorm before loading in a fresh process."}
    print(json.dumps(result, indent=2))
    return 0


def parser():
    p = argparse.ArgumentParser(prog="tf-custom-op-lab")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    d = sub.add_parser("demo")
    d.add_argument("--batch", type=int, default=4)
    d.add_argument("--sequence", type=int, default=16)
    d.add_argument("--hidden", type=int, default=128)
    d.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    d.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    v = sub.add_parser("verify")
    v.add_argument("--output", default="artifacts/verification")
    b = sub.add_parser("benchmark")
    b.add_argument("--batch", type=int, default=32)
    b.add_argument("--sequence", type=int, default=128)
    b.add_argument("--hidden", type=int, default=768)
    b.add_argument("--iterations", type=int, default=100)
    b.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    b.add_argument("--output", default="artifacts/benchmark")
    s = sub.add_parser("saved-model-demo")
    s.add_argument("--output", default="artifacts/saved_model")
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.command == "doctor":
            print(json.dumps(doctor(), indent=2, default=str))
            return 0
        if args.command == "demo":
            return demo(args)
        if args.command == "verify":
            print(json.dumps(verify(args.output), indent=2, default=str))
            return 0
        if args.command == "benchmark":
            result = benchmark(args.batch, args.sequence, args.hidden, args.iterations,
                               args.device, args.output)
            print(json.dumps(result, indent=2, default=str))
            return 0
        return saved_model_demo(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
