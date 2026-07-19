import pytest
import tensorflow as tf
from tf_fused_rmsnorm import fused_masked_rms_norm, fused_masked_rms_norm_reference


@pytest.mark.unit
def test_dynamic_batch_sequence():
    @tf.function(input_signature=[tf.TensorSpec([None,None,5],tf.float32),tf.TensorSpec([None,None],tf.bool),tf.TensorSpec([5],tf.float32)])
    def fn(x,m,g):return fused_masked_rms_norm(x,m,g)
    for shape in [(1,2,5),(3,4,5)]:
        x=tf.random.normal(shape);m=tf.ones(shape[:2],tf.bool);g=tf.ones([5]);tf.debugging.assert_near(fn(x,m,g),fused_masked_rms_norm_reference(x,m,g))
