# Architecture
The package locates its private shared object and calls `tf.load_op_library` once. REGISTER_OP
shape functions define graph shapes; separate CPU and conditional CUDA OpKernels execute forward
and backward. The public custom gradient retains `inv_rms` for the compiled backward call.
