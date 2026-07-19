# CPU kernel
Rows are sharded through TensorFlow CPU worker threads. Each forward row uses a typed accumulator;
gradient-x is row-parallel and gamma is deterministically feature-parallel. A serial fallback is
isolated in `tensorflow_compat.h`.
