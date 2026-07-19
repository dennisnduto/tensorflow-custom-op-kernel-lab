import pytest
import tensorflow as tf
from tf_fused_rmsnorm import FusedMaskedRMSNormLayer, fused_masked_rms_norm_reference


@pytest.mark.integration
def test_layer_tuple_mapping_serialization_and_train_step(tmp_path):
    x=tf.random.normal([2,3,5]);m=tf.constant([[True,False,True],[True,True,False]])
    layer=FusedMaskedRMSNormLayer();y=layer((x,m));tf.debugging.assert_near(y,fused_masked_rms_norm_reference(x,m,layer.gamma))
    mapped=FusedMaskedRMSNormLayer();assert mapped({"x":x,"mask":m}).shape==x.shape
    clone=FusedMaskedRMSNormLayer.from_config(layer.get_config());assert clone((x,m)).shape==x.shape
    with tf.GradientTape() as tape:loss=tf.reduce_sum(layer((x,m))**2)
    grad=tape.gradient(loss,layer.trainable_variables);tf.keras.optimizers.SGD(.01).apply_gradients(zip(grad,layer.trainable_variables))

    x_in = tf.keras.Input([None, 5], name="x")
    mask_in = tf.keras.Input([None], dtype=tf.bool, name="mask")
    model = tf.keras.Model([x_in, mask_in], FusedMaskedRMSNormLayer()((x_in, mask_in)))
    path = tmp_path / "model.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path)
    tf.debugging.assert_near(restored([x, m]), model([x, m]))


@pytest.mark.unit
def test_unknown_hidden_rejected():
    layer=FusedMaskedRMSNormLayer()
    with pytest.raises(ValueError):layer.build((tf.TensorShape([None,None,None]),tf.TensorShape([None,None])))
