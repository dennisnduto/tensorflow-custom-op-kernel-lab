#include <algorithm>
#include <cmath>
#include <type_traits>

#include "compatibility/tensorflow_compat.h"
#include "kernels/fused_masked_rmsnorm_kernels.h"

namespace tensorflow {
template <typename T>
class FusedMaskedRmsNormCpu : public OpKernel {
 public:
  explicit FusedMaskedRmsNormCpu(OpKernelConstruction* context) : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("epsilon", &epsilon_));
    OP_REQUIRES(context, epsilon_ > 0.0f,
                errors::InvalidArgument("epsilon must be > 0"));
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& x = context->input(0);
    const Tensor& mask = context->input(1);
    const Tensor& gamma = context->input(2);
    OP_REQUIRES_OK(context,
                   tf_fused_rmsnorm::ValidateForward(x, mask, gamma, epsilon_));
    Tensor* y = nullptr;
    Tensor* inv = nullptr;
    OP_REQUIRES_OK(context, context->allocate_output(0, x.shape(), &y));
    OP_REQUIRES_OK(
        context,
        context->allocate_output(1, TensorShape({x.dim_size(0), x.dim_size(1)}), &inv));
    const int64_t hidden = x.dim_size(2);
    const int64_t rows = x.NumElements() / hidden;
    const T* x_data = x.flat<T>().data();
    const bool* mask_data = mask.flat<bool>().data();
    const T* gamma_data = gamma.flat<T>().data();
    T* y_data = y->flat<T>().data();
    T* inv_data = inv->flat<T>().data();
    tf_fused_rmsnorm::ShardRows(
        context, rows, hidden * 8, [&](int64_t begin, int64_t end) {
          for (int64_t row = begin; row < end; ++row) {
            T* y_row = y_data + row * hidden;
            const T* x_row = x_data + row * hidden;
            if (!mask_data[row]) {
              inv_data[row] = T(0);
              std::fill_n(y_row, hidden, T(0));
              continue;
            }
            using Acc =
                std::conditional_t<std::is_same_v<T, float>, double, long double>;
            Acc sum = Acc(0);
            for (int64_t h = 0; h < hidden; ++h) {
              const Acc value = static_cast<Acc>(x_row[h]);
              sum += value * value;
            }
            const T r = static_cast<T>(
                Acc(1) / std::sqrt(sum / static_cast<Acc>(hidden) +
                                   static_cast<Acc>(epsilon_)));
            inv_data[row] = r;
            for (int64_t h = 0; h < hidden; ++h) {
              y_row[h] = x_row[h] * r * gamma_data[h];
            }
          }
        });
  }

 private:
  float epsilon_;
};

#define REGISTER_CPU(T)                                                \
  REGISTER_KERNEL_BUILDER(                                             \
      Name("FusedMaskedRmsNorm").Device(DEVICE_CPU).TypeConstraint<T>("T"), \
      FusedMaskedRmsNormCpu<T>);
REGISTER_CPU(float);
REGISTER_CPU(double);
#undef REGISTER_CPU
}  // namespace tensorflow
