import tensorflow as tf
from tf_fused_rmsnorm import fused_masked_rms_norm
x=tf.random.normal([2,4,17]);mask=tf.ones([2,4],tf.bool);gamma=tf.Variable(tf.ones([17]))
with tf.GradientTape() as tape:y=fused_masked_rms_norm(x,mask,gamma);loss=tf.reduce_sum(y)
print(y.shape,tape.gradient(loss,gamma).shape)
