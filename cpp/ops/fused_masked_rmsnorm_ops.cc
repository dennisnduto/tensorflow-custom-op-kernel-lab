#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/shape_inference.h"

namespace tensorflow {
namespace {
using shape_inference::InferenceContext;
using shape_inference::ShapeHandle;

absl::Status ForwardShape(InferenceContext* c) {
  float epsilon;
  TF_RETURN_IF_ERROR(c->GetAttr("epsilon", &epsilon));
  if (epsilon <= 0.0f) {
    return errors::InvalidArgument("epsilon must be > 0");
  }
  ShapeHandle x, mask, gamma;
  TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &x));
  TF_RETURN_IF_ERROR(c->WithRank(c->input(1), 2, &mask));
  TF_RETURN_IF_ERROR(c->WithRank(c->input(2), 1, &gamma));
  shape_inference::DimensionHandle batch, sequence, hidden;
  TF_RETURN_IF_ERROR(c->Merge(c->Dim(x, 0), c->Dim(mask, 0), &batch));
  TF_RETURN_IF_ERROR(c->Merge(c->Dim(x, 1), c->Dim(mask, 1), &sequence));
  TF_RETURN_IF_ERROR(c->Merge(c->Dim(x, 2), c->Dim(gamma, 0), &hidden));
  c->set_output(0, c->MakeShape({batch, sequence, hidden}));
  c->set_output(1, c->MakeShape({batch, sequence}));
  return absl::OkStatus();
}

absl::Status GradShape(InferenceContext* c) {
  ShapeHandle grad_y, x, mask, gamma, inv_rms;
  TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &grad_y));
  TF_RETURN_IF_ERROR(c->WithRank(c->input(1), 3, &x));
  TF_RETURN_IF_ERROR(c->WithRank(c->input(2), 2, &mask));
  TF_RETURN_IF_ERROR(c->WithRank(c->input(3), 1, &gamma));
  TF_RETURN_IF_ERROR(c->WithRank(c->input(4), 2, &inv_rms));
  ShapeHandle merged;
  TF_RETURN_IF_ERROR(c->Merge(grad_y, x, &merged));
  shape_inference::DimensionHandle b, s, h;
  TF_RETURN_IF_ERROR(c->Merge(c->Dim(x, 0), c->Dim(mask, 0), &b));
  TF_RETURN_IF_ERROR(c->Merge(b, c->Dim(inv_rms, 0), &b));
  TF_RETURN_IF_ERROR(c->Merge(c->Dim(x, 1), c->Dim(mask, 1), &s));
  TF_RETURN_IF_ERROR(c->Merge(s, c->Dim(inv_rms, 1), &s));
  TF_RETURN_IF_ERROR(c->Merge(c->Dim(x, 2), c->Dim(gamma, 0), &h));
  c->set_output(0, c->MakeShape({b, s, h}));
  c->set_output(1, c->MakeShape({h}));
  return absl::OkStatus();
}
}  // namespace

REGISTER_OP("FusedMaskedRmsNorm")
    .Input("x: T").Input("mask: bool").Input("gamma: T")
    .Output("y: T").Output("inv_rms: T")
    .Attr("T: {float, double}").Attr("epsilon: float = 1e-6")
    .SetShapeFn(ForwardShape)
    .Doc(R"doc(Fused masked RMS normalization.
x is [batch, sequence, hidden], mask is [batch, sequence], and gamma is
[hidden]. Masked rows produce zero y and zero inv_rms. epsilon must be positive.
)doc");

REGISTER_OP("FusedMaskedRmsNormGrad")
    .Input("grad_y: T").Input("x: T").Input("mask: bool")
    .Input("gamma: T").Input("inv_rms: T")
    .Output("grad_x: T").Output("grad_gamma: T")
    .Attr("T: {float, double}").SetShapeFn(GradShape)
    .Doc(R"doc(Compiled gradient for FusedMaskedRmsNorm.
All inputs follow the forward operation's shapes. Masked rows contribute zero.
)doc");
}  // namespace tensorflow
