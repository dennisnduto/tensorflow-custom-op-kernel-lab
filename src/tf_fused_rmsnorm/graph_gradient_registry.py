"""Opt-in gradient registration for direct raw-op graph use."""
from tensorflow.python.framework import ops  # Deliberately isolated internal import.
from .loader import load_library


@ops.RegisterGradient("FusedMaskedRmsNorm")
def _raw_gradient(op, grad_y, _grad_inv_rms):
    dx, dgamma = load_library().fused_masked_rms_norm_grad(
        grad_y, op.inputs[0], op.inputs[1], op.inputs[2], op.outputs[1]
    )
    return dx, None, dgamma
