import pytest
import tensorflow as tf
from tf_fused_rmsnorm import fused_masked_rms_norm, fused_masked_rms_norm_reference
from tf_fused_rmsnorm.ops import raw_ops


@pytest.mark.unit
@pytest.mark.parametrize("dtype,tol", [(tf.float32, 2e-6), (tf.float64, 1e-12)])
@pytest.mark.parametrize("hidden", [1, 3, 127, 128])
def test_forward_cpu_parity(dtype, tol, hidden):
    with tf.device("/CPU:0"):
        x=tf.random.normal([2,4,hidden],dtype=dtype);g=tf.random.uniform([hidden],dtype=dtype);m=tf.constant([[True,False,True,True],[False,True,False,True]])
        actual=fused_masked_rms_norm(x,m,g);expected=fused_masked_rms_norm_reference(x,m,g)
    tf.debugging.assert_near(actual,expected,atol=tol,rtol=tol)


@pytest.mark.unit
def test_zero_and_all_masked():
    x=tf.zeros([2,3,3]);m=tf.zeros([2,3],tf.bool);g=tf.ones([3]);y,inv=raw_ops().fused_masked_rms_norm(x,m,g,epsilon=1e-9)
    assert not tf.reduce_any(y);assert not tf.reduce_any(inv)


@pytest.mark.unit
def test_direct_raw_op():
    y,inv=raw_ops().fused_masked_rms_norm(tf.ones([1,1,3]),tf.constant([[True]]),tf.ones([3]))
    assert y.shape==(1,1,3) and inv.shape==(1,1)


@pytest.mark.unit
def test_large_finite_values_remain_finite():
    x = tf.fill([1, 2, 7], tf.constant(1e20, tf.float32))
    y = fused_masked_rms_norm(x, tf.ones([1, 2], tf.bool), tf.ones([7]))
    assert tf.reduce_all(tf.math.is_finite(y))
