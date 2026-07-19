import pytest
import tensorflow as tf
from tf_fused_rmsnorm import FusedMaskedRMSNormLayer


@pytest.mark.integration
def test_export_reload_signature(tmp_path):
    class Model(tf.Module):
        def __init__(self):super().__init__();self.layer=FusedMaskedRMSNormLayer();self.layer.build(([None,None,4],[None,None]))
        @tf.function(input_signature=[tf.TensorSpec([None,None,4],tf.float32),tf.TensorSpec([None,None],tf.bool)])
        def serve(self,x,m):return {"y":self.layer((x,m))}
    model=Model();x=tf.random.normal([2,3,4]);m=tf.ones([2,3],tf.bool);expected=model.serve(x,m)["y"]
    tf.saved_model.save(model,str(tmp_path),signatures={"serving_default":model.serve});loaded=tf.saved_model.load(str(tmp_path));actual=loaded.signatures["serving_default"](x=x,m=m)["y"]
    tf.debugging.assert_near(actual,expected)
