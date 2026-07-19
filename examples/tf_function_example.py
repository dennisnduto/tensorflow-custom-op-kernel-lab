import tensorflow as tf
from tf_fused_rmsnorm import fused_masked_rms_norm
@tf.function
def run(x,m,g):
    return fused_masked_rms_norm(x,m,g)
print(run(tf.ones([1,2,3]),tf.ones([1,2],tf.bool),tf.ones([3])))
