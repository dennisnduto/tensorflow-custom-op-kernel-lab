import pytest
import tensorflow as tf
from tf_fused_rmsnorm import fused_masked_rms_norm, fused_masked_rms_norm_reference


@pytest.mark.unit
@pytest.mark.parametrize("dtype,tol",[(tf.float32,3e-5),(tf.float64,2e-10)])
@pytest.mark.parametrize("seed",[7,23,91])
def test_compiled_gradient_matches_reference(dtype,tol,seed):
    tf.random.set_seed(seed);x=tf.random.normal([2,3,7],dtype=dtype);g=tf.random.normal([7],dtype=dtype);m=tf.constant([[True,False,True],[True,True,False]]);dy=tf.random.normal(x.shape,dtype=dtype)
    def grads(fn):
        with tf.GradientTape() as tape:tape.watch([x,g]);loss=tf.reduce_sum(fn(x,m,g)*dy)
        return tape.gradient(loss,[x,g])
    dx,dg=grads(fused_masked_rms_norm);rdx,rdg=grads(fused_masked_rms_norm_reference)
    tf.debugging.assert_near(dx,rdx,atol=tol,rtol=tol);tf.debugging.assert_near(dg,rdg,atol=tol,rtol=tol)
    assert not tf.reduce_any(dx[:,1:2,:][tf.constant([[True],[False]])])


@pytest.mark.unit
def test_compute_gradient():
    x=tf.random.normal([1,2,3]);g=tf.random.normal([3]);m=tf.constant([[True,False]])
    theoretical,numerical=tf.test.compute_gradient(lambda a,b:fused_masked_rms_norm(a,m,b),(x,g),delta=1e-3)
    for t,n in zip(theoretical,numerical):tf.debugging.assert_near(t,n,atol=3e-3,rtol=3e-3)


@pytest.mark.unit
def test_tf_function_gradient():
    @tf.function
    def f(x,g,m):
        with tf.GradientTape() as tape:tape.watch([x,g]);loss=tf.reduce_sum(fused_masked_rms_norm(x,m,g))
        return tape.gradient(loss,[x,g])
    dx,dg=f(tf.ones([2,2,3]),tf.ones([3]),tf.constant([[True,False],[True,True]]));assert dx.shape==(2,2,3) and dg.shape==(3,)
