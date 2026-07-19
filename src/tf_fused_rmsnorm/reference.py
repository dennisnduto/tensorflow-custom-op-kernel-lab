import tensorflow as tf


def fused_masked_rms_norm_reference(x, mask, gamma, epsilon=1e-6, *, return_stats=False):
    x = tf.convert_to_tensor(x)
    mask = tf.convert_to_tensor(mask, dtype=tf.bool)
    gamma = tf.convert_to_tensor(gamma, dtype=x.dtype)
    epsilon_t = tf.cast(epsilon, x.dtype)
    tf.debugging.assert_positive(epsilon_t, message="epsilon must be > 0")
    inv = tf.math.rsqrt(tf.reduce_mean(tf.square(x), axis=-1) + epsilon_t)
    inv = tf.where(mask, inv, tf.zeros_like(inv))
    y = x * inv[..., None] * gamma
    return (y, inv) if return_stats else y
