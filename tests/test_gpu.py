import pytest
import tensorflow as tf
from tf_fused_rmsnorm import build_info, fused_masked_rms_norm


def gpu_ready():return bool(tf.config.list_physical_devices("GPU")) and build_info()["native"].get("cuda_enabled",False)


@pytest.mark.gpu
@pytest.mark.parametrize("hidden",[3,127,1024])
def test_gpu_forward_gradient_parity(hidden):
    if not gpu_ready():pytest.skip("CUDA kernel was not built or no compatible NVIDIA GPU is available")
    x=tf.random.normal([2,4,hidden]);m=tf.constant([[True,False,True,True],[False,True,True,False]]);g=tf.random.normal([hidden]);dy=tf.random.normal(x.shape)
    def run(device):
        with tf.device(device):
            xx=tf.identity(x);gg=tf.identity(g)
            with tf.GradientTape() as tape:tape.watch([xx,gg]);y=fused_masked_rms_norm(xx,m,gg);loss=tf.reduce_sum(y*dy)
            return y,*tape.gradient(loss,[xx,gg])
    cpu=run("/CPU:0");gpu=run("/GPU:0")
    for a,b in zip(cpu,gpu):tf.debugging.assert_near(a,b,atol=5e-5,rtol=5e-5)


@pytest.mark.gpu
def test_gpu_non_finite_is_not_silently_hidden():
    if not gpu_ready():pytest.skip("CUDA kernel was not built or no compatible NVIDIA GPU is available")
    with tf.device("/GPU:0"):
        x=tf.constant([[[float("inf"),1.0,2.0]]]);y=fused_masked_rms_norm(x,[[True]],tf.ones([3]))
    assert tf.reduce_any(~tf.math.is_finite(y))
