from __future__ import annotations
import tensorflow as tf
from .loader import load_library


def _validate_epsilon(epsilon):
    if not isinstance(epsilon, (int, float)) or epsilon <= 0:
        raise ValueError("epsilon must be a strictly positive Python float")
    return float(epsilon)


def fused_masked_rms_norm_with_stats(x, mask, gamma, epsilon=1e-6, name=None):
    epsilon = _validate_epsilon(epsilon)
    native = load_library()
    x = tf.convert_to_tensor(x)
    mask = tf.convert_to_tensor(mask, dtype=tf.bool)
    gamma = tf.convert_to_tensor(gamma, dtype=x.dtype)

    @tf.custom_gradient
    def apply(x_, mask_, gamma_):
        y, inv = native.fused_masked_rms_norm(x_, mask_, gamma_, epsilon=epsilon, name=name)

        def grad(grad_y, grad_inv):
            del grad_inv
            dx, dgamma = native.fused_masked_rms_norm_grad(grad_y, x_, mask_, gamma_, inv)
            return dx, None, dgamma

        return (y, inv), grad

    return apply(x, mask, gamma)


def fused_masked_rms_norm(x, mask, gamma, epsilon=1e-6, name=None):
    return fused_masked_rms_norm_with_stats(x, mask, gamma, epsilon, name)[0]


def raw_ops():
    return load_library()
