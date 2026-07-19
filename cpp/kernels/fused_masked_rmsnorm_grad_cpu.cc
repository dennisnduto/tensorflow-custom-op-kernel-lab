#include <algorithm>
#include <type_traits>

#include "compatibility/tensorflow_compat.h"
#include "kernels/fused_masked_rmsnorm_kernels.h"

namespace tensorflow {
template <typename T>
class FusedMaskedRmsNormGradCpu : public OpKernel {
 public:
  explicit FusedMaskedRmsNormGradCpu(OpKernelConstruction* context) : OpKernel(context) {}

  void Compute(OpKernelContext* context) override {
    const Tensor& grad_y = context->input(0);
    const Tensor& x = context->input(1);
    const Tensor& mask = context->input(2);
    const Tensor& gamma = context->input(3);
    const Tensor& inv = context->input(4);
    OP_REQUIRES_OK(context,
                   tf_fused_rmsnorm::ValidateGrad(grad_y, x, mask, gamma, inv));
    Tensor* grad_x = nullptr;
    Tensor* grad_gamma = nullptr;
    OP_REQUIRES_OK(context, context->allocate_output(0, x.shape(), &grad_x));
    OP_REQUIRES_OK(context,
                   context->allocate_output(1, gamma.shape(), &grad_gamma));
    const int64_t hidden = x.dim_size(2);
    const int64_t rows = x.NumElements() / hidden;
    const T* grad_y_data = grad_y.flat<T>().data();
    const T* x_data = x.flat<T>().data();
    const bool* mask_data = mask.flat<bool>().data();
    const T* gamma_data = gamma.flat<T>().data();
    const T* inv_data = inv.flat<T>().data();
    T* grad_x_data = grad_x->flat<T>().data();
    std::fill_n(grad_gamma->flat<T>().data(), hidden, T(0));

    tf_fused_rmsnorm::ShardRows(
        context, rows, hidden * 10, [&](int64_t begin, int64_t end) {
          for (int64_t row = begin; row < end; ++row) {
            const int64_t offset = row * hidden;
            if (!mask_data[row]) {
              std::fill_n(grad_x_data + offset, hidden, T(0));
              continue;
            }
            using Acc =
                std::conditional_t<std::is_same_v<T, float>, double, long double>;
            Acc dot = Acc(0);
            const T r = inv_data[row];
            for (int64_t h = 0; h < hidden; ++h) {
              dot += static_cast<Acc>(grad_y_data[offset + h]) * gamma_data[h] *
                     x_data[offset + h];
            }
            const T scale = static_cast<T>(static_cast<Acc>(r) * r * r * dot /
                                           static_cast<Acc>(hidden));
            for (int64_t h = 0; h < hidden; ++h) {
              grad_x_data[offset + h] = r * gamma_data[h] * grad_y_data[offset + h] -
                                        x_data[offset + h] * scale;
            }
          }
        });

    // Feature-wise reduction is deterministic and has no locks or data races.
    T* grad_gamma_data = grad_gamma->flat<T>().data();
    tf_fused_rmsnorm::ShardRows(
        context, hidden, rows * 4, [&](int64_t begin, int64_t end) {
          for (int64_t h = begin; h < end; ++h) {
            using Acc =
                std::conditional_t<std::is_same_v<T, float>, double, long double>;
            Acc sum = Acc(0);
            for (int64_t row = 0; row < rows; ++row) {
              if (mask_data[row]) {
                sum += static_cast<Acc>(grad_y_data[row * hidden + h]) *
                       x_data[row * hidden + h] * inv_data[row];
              }
            }
            grad_gamma_data[h] = static_cast<T>(sum);
          }
        });
  }
};

#define REGISTER_CPU(T)                                                \
  REGISTER_KERNEL_BUILDER(                                             \
      Name("FusedMaskedRmsNormGrad").Device(DEVICE_CPU).TypeConstraint<T>("T"), \
      FusedMaskedRmsNormGradCpu<T>);
REGISTER_CPU(float);
REGISTER_CPU(double);
#undef REGISTER_CPU
}  // namespace tensorflow
