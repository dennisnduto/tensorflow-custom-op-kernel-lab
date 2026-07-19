import tensorflow as tf
from tf_fused_rmsnorm import FusedMaskedRMSNormLayer
layer=FusedMaskedRMSNormLayer();x=tf.random.normal([2,3,5]);mask=tf.ones([2,3],tf.bool)
with tf.GradientTape() as tape:loss=tf.reduce_mean(layer((x,mask))**2)
tf.keras.optimizers.Adam().apply_gradients(zip(tape.gradient(loss,layer.trainable_variables),layer.trainable_variables))
