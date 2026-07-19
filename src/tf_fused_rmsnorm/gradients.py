"""Public compiled-gradient helper."""
from .loader import load_library


def fused_masked_rms_norm_grad(grad_y, x, mask, gamma, inv_rms):
    return load_library().fused_masked_rms_norm_grad(grad_y, x, mask, gamma, inv_rms)
