#if GOOGLE_CUDA
#define EIGEN_USE_GPU
#include "kernels/cuda_helpers.cuh"
#include "kernels/fused_masked_rmsnorm_kernels.h"
#include "tensorflow/core/framework/register_types.h"

namespace tensorflow {
using GPUDevice = Eigen::GpuDevice;

__global__ void ForwardKernel(const float* x, const bool* mask, const float* gamma,
                              int64_t rows, int64_t hidden, float epsilon, float* y,
                              float* inv) {
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t offset = row * hidden;
    if (!mask[row]) {
      for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        y[offset + h] = 0.0f;
      }
      if (threadIdx.x == 0) inv[row] = 0.0f;
      continue;
    }
    double sum = 0.0;
    for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
      const double value = static_cast<double>(x[offset + h]);
      sum += value * value;
    }
    sum = tf_fused_rmsnorm::BlockSum(sum);
    __shared__ float r;
    if (threadIdx.x == 0) {
      r = static_cast<float>(1.0 / sqrt(sum / static_cast<double>(hidden) + epsilon));
      inv[row] = r;
    }
    __syncthreads();
    for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
      y[offset + h] = x[offset + h] * r * gamma[h];
    }
  }
}

class FusedMaskedRmsNormGpu : public OpKernel {
 public:
  explicit FusedMaskedRmsNormGpu(OpKernelConstruction* context) : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("epsilon", &epsilon_));
    OP_REQUIRES(context, epsilon_ > 0,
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
    const int64_t rows = x.NumElements() / x.dim_size(2);
    if (rows == 0) return;
    auto config = GetGpuLaunchConfig(rows, context->eigen_gpu_device());
    OP_REQUIRES_OK(
        context,
        GpuLaunchKernel(ForwardKernel, config.block_count, 256, 0,
                        context->eigen_gpu_device().stream(), x.flat<float>().data(),
                        mask.flat<bool>().data(), gamma.flat<float>().data(), rows,
                        x.dim_size(2), epsilon_, y->flat<float>().data(),
                        inv->flat<float>().data()));
  }

 private:
  float epsilon_;
};

REGISTER_KERNEL_BUILDER(
    Name("FusedMaskedRmsNorm").Device(DEVICE_GPU).TypeConstraint<float>("T"),
    FusedMaskedRmsNormGpu);
}  // namespace tensorflow
#endif
