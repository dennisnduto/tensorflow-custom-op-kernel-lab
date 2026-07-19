#pragma once
#include "tensorflow/core/framework/op_kernel.h"

namespace tf_fused_rmsnorm {
inline absl::Status ValidateForward(const tensorflow::Tensor& x,
                                    const tensorflow::Tensor& mask,
                                    const tensorflow::Tensor& gamma, float epsilon) {
  if (epsilon <= 0.0f) return tensorflow::errors::InvalidArgument("epsilon must be > 0");
  if (x.dims() != 3) return tensorflow::errors::InvalidArgument("x must have rank 3");
  if (mask.dims() != 2) return tensorflow::errors::InvalidArgument("mask must have rank 2");
  if (gamma.dims() != 1) return tensorflow::errors::InvalidArgument("gamma must have rank 1");
  if (x.dim_size(2) <= 0) return tensorflow::errors::InvalidArgument("hidden dimension must be > 0");
  if (mask.dim_size(0) != x.dim_size(0) || mask.dim_size(1) != x.dim_size(1))
    return tensorflow::errors::InvalidArgument("mask dimensions must match x batch and sequence");
  if (gamma.dim_size(0) != x.dim_size(2))
    return tensorflow::errors::InvalidArgument("gamma length must match x hidden dimension");
  return absl::OkStatus();
}

inline absl::Status ValidateGrad(const tensorflow::Tensor& dy, const tensorflow::Tensor& x,
                                const tensorflow::Tensor& mask, const tensorflow::Tensor& gamma,
                                const tensorflow::Tensor& inv) {
  TF_RETURN_IF_ERROR(ValidateForward(x, mask, gamma, 1.0f));
  if (dy.shape() != x.shape()) return tensorflow::errors::InvalidArgument("grad_y shape must equal x shape");
  if (inv.dims() != 2 || inv.dim_size(0) != x.dim_size(0) || inv.dim_size(1) != x.dim_size(1))
    return tensorflow::errors::InvalidArgument("inv_rms shape must match [batch, sequence]");
  return absl::OkStatus();
}
}  // namespace tf_fused_rmsnorm
