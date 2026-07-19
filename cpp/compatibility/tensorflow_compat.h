#pragma once
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/platform/status.h"
#include "tensorflow/core/util/work_sharder.h"

namespace tf_fused_rmsnorm {
template <class Fn>
inline void ShardRows(tensorflow::OpKernelContext* context, int64_t rows,
                      int64_t cost_per_row, Fn fn) {
  auto* workers = context->device()->tensorflow_cpu_worker_threads();
  if (workers == nullptr || workers->workers == nullptr || rows < 2) {
    fn(0, rows);
    return;
  }
  tensorflow::Shard(workers->num_threads, workers->workers, rows, cost_per_row, fn);
}
}  // namespace tf_fused_rmsnorm
