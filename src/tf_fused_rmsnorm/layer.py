from __future__ import annotations
import tensorflow as tf
from .ops import fused_masked_rms_norm


@tf.keras.utils.register_keras_serializable(package="tf_fused_rmsnorm")
class FusedMaskedRMSNormLayer(tf.keras.layers.Layer):
    def __init__(self, epsilon=1e-6, **kwargs):
        super().__init__(**kwargs)
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        self.epsilon = float(epsilon)

    def build(self, input_shape):
        x_shape = input_shape.get("x") if isinstance(input_shape, dict) else input_shape[0]
        hidden = tf.TensorShape(x_shape)[-1]
        if hidden is None:
            raise ValueError("The hidden dimension of x must be known when building the layer")
        self.gamma = self.add_weight(name="gamma", shape=(hidden,), initializer="ones", trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        if isinstance(inputs, dict):
            x, mask = inputs["x"], inputs["mask"]
        else:
            x, mask = inputs
        return fused_masked_rms_norm(x, mask, self.gamma, self.epsilon)

    def compute_output_shape(self, input_shape):
        return tf.TensorShape(input_shape.get("x") if isinstance(input_shape, dict) else input_shape[0])

    def get_config(self):
        return {**super().get_config(), "epsilon": self.epsilon}
