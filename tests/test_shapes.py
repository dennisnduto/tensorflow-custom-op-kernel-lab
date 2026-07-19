import pytest
import tensorflow as tf
from tf_fused_rmsnorm import fused_masked_rms_norm_with_stats
from tf_fused_rmsnorm.ops import raw_ops


@pytest.mark.unit
def test_inferred_dynamic_shapes_without_execution():
    native=raw_ops()
    @tf.function(input_signature=[tf.TensorSpec([None,None,17],tf.float32),tf.TensorSpec([None,None],tf.bool),tf.TensorSpec([17],tf.float32)])
    def f(x,m,g):return native.fused_masked_rms_norm(x,m,g)
    outputs=f.get_concrete_function().output_shapes
    assert outputs==(tf.TensorShape([None,None,17]),tf.TensorShape([None,None]))


@pytest.mark.unit
@pytest.mark.parametrize("args", [
    (tf.ones([2,3]),tf.ones([2,3],tf.bool),tf.ones([3])),
    (tf.ones([2,3,4]),tf.ones([3,3],tf.bool),tf.ones([4])),
    (tf.ones([2,3,4]),tf.ones([2,4],tf.bool),tf.ones([4])),
    (tf.ones([2,3,4]),tf.ones([2,3],tf.bool),tf.ones([5])),
])
def test_invalid_shapes(args):
    with pytest.raises((ValueError,tf.errors.InvalidArgumentError)):
        raw_ops().fused_masked_rms_norm(*args)


@pytest.mark.unit
def test_invalid_epsilon_and_zero_hidden():
    with pytest.raises(ValueError):fused_masked_rms_norm_with_stats(tf.ones([1,1,1]),[[True]],[1.0],epsilon=0)
    with pytest.raises((ValueError,tf.errors.InvalidArgumentError)):
        raw_ops().fused_masked_rms_norm(tf.ones([1,1,0]),tf.ones([1,1],tf.bool),tf.ones([0]))
    with pytest.raises((ValueError, tf.errors.InvalidArgumentError)):
        raw_ops().fused_masked_rms_norm(
            tf.ones([1, 1, 1]), tf.ones([1, 1], tf.bool), tf.ones([1]), epsilon=-1.0
        )


@pytest.mark.unit
def test_empty_batch_and_sequence():
    for shape,mask_shape in [([0,3,4],[0,3]),([2,0,4],[2,0])]:
        y,inv=raw_ops().fused_masked_rms_norm(tf.ones(shape),tf.ones(mask_shape,tf.bool),tf.ones([4]))
        assert y.shape==shape and inv.shape==mask_shape
