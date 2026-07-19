# CUDA kernel
One block strides over rows. Warp/block reductions support arbitrary positive H. Mask branches
do not surround barriers. Gradient gamma uses documented float32 `atomicAdd`; launch helpers
propagate CUDA launch errors. GPU sources compile only with GOOGLE_CUDA and EIGEN_USE_GPU.
