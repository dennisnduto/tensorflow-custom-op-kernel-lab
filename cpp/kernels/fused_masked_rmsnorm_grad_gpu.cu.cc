#if GOOGLE_CUDA
#define EIGEN_USE_GPU
#include "kernels/cuda_helpers.cuh"
#include "kernels/fused_masked_rmsnorm_kernels.h"

namespace tensorflow {
__global__ void ZeroKernel(float* output, int64_t count) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    output[i] = 0.0f;
  }
}

__global__ void GradKernel(const float* grad_y, const float* x, const bool* mask,
                           const float* gamma, const float* inv, int64_t rows,
                           int64_t hidden, float* grad_x, float* grad_gamma) {
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t offset = row * hidden;
    if (!mask[row]) {
      for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        grad_x[offset + h] = 0.0f;
      }
      continue;
    }
    double dot = 0.0;
    for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
      dot += static_cast<double>(grad_y[offset + h]) * gamma[h] * x[offset + h];
    }
    dot = tf_fused_rmsnorm::BlockSum(dot);
    __shared__ double scale;
    if (threadIdx.x == 0) {
      const double r = inv[row];
      scale = r * r * r * dot / static_cast<double>(hidden);
    }
    __syncthreads();
    const float r = inv[row];
    for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
      grad_x[offset + h] = r * gamma[h] * grad_y[offset + h] -
                           x[offset + h] * static_cast<float>(scale);
      atomicAdd(grad_gamma + h, grad_y[offset + h] * x[offset + h] * r);
    }
  }
}

class FusedMaskedRmsNormGradGpu : public OpKernel {
 public:
  explicit FusedMaskedRmsNormGradGpu(OpKernelConstruction* context) : OpKernel(context) {}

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
    OP_REQUIRES_OK(context, context->allocate_output(1, gamma.shape(), &grad_gamma));
    const int64_t hidden = x.dim_size(2);
    const int64_t rows = x.NumElements() / hidden;
    auto stream = context->eigen_gpu_device().stream();
    auto zero_config = GetGpuLaunchConfig(hidden, context->eigen_gpu_device());
    OP_REQUIRES_OK(context,
                   GpuLaunchKernel(ZeroKernel, zero_config.block_count,
                                   zero_config.thread_per_block, 0, stream,
                                   grad_gamma->flat<float>().data(), hidden));
    if (rows == 0) return;
    auto config = GetGpuLaunchConfig(rows, context->eigen_gpu_device());
    OP_REQUIRES_OK(
        context,
        GpuLaunchKernel(GradKernel, config.block_count, 256, 0, stream,
                        grad_y.flat<float>().data(), x.flat<float>().data(),
                        mask.flat<bool>().data(), gamma.flat<float>().data(),
                        inv.flat<float>().data(), rows, hidden,
                        grad_x->flat<float>().data(), grad_gamma->flat<float>().data()));
  }
};

REGISTER_KERNEL_BUILDER(
    Name("FusedMaskedRmsNormGrad").Device(DEVICE_GPU).TypeConstraint<float>("T"),
    FusedMaskedRmsNormGradGpu);
}  // namespace tensorflow
#endif
