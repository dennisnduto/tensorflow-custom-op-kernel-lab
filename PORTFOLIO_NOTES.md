# Portfolio notes

Suggested GitHub description: **TensorFlow 2.21 fused masked RMSNorm custom op with C++ CPU and
CUDA kernels, compiled gradients, Keras/SavedModel integration, wheels, and numerical validation.**

Suggested topics: `tensorflow`, `custom-op`, `cpp`, `cuda`, `rmsnorm`, `keras`, `machine-learning`,
`numerical-computing`, `scikit-build-core`, `python-packaging`.

Resume bullets (use only with the validation qualifiers in `VALIDATION.md`):

- Designed a native TensorFlow op with static/runtime shape contracts and parallel float32/float64 CPU kernels.
- Derived and implemented the RMSNorm backward equation as a second compiled operation, validated against autodiff and finite differences.
- Integrated native kernels with GradientTape, tf.function, Keras, SavedModel, CMake, and PEP 517 wheel packaging.
- Authored real float32 CUDA forward/backward kernels and an honest hardware-gated GPU validation workflow.

Likely interview questions and answers:

1. Why expose inv_rms? It avoids repeating the reduction in backward and makes the saved forward state explicit.
2. Why custom_gradient? It directs the public API to the compiled gradient without globally mutating TensorFlow's registry.
3. What is the derivative? Product and chain rules yield `r gamma dy - x r^3 dot/H`.
4. How are shapes checked? REGISTER_OP uses rank/merge inference; kernels repeat checks for eager and adversarial calls.
5. How is CPU work parallelized? TensorFlow worker threads shard rows; gamma gradient shards independent features deterministically.
6. Why float32 atomics on GPU? They are a correct simple cross-block accumulation; the low-bit nondeterminism is documented.
7. How are odd hidden sizes handled? Threads stride H and block reduction pads inactive lanes with zero.
8. How is ABI compatibility handled? All compiler/link/ABI flags are queried from the installed TensorFlow package at build time.
9. What about SavedModel? The graph retains the custom op, so its library must be loaded before deserialization.
10. How are benchmark claims controlled? Reports include environment, synchronization, distributions, and errors; no universal speed claim is made.

Commands the owner must personally run include the GPU workflow on a compatible NVIDIA host,
sanitizer builds, release signing, publishing, and benchmarks on every claimed production target.
Never claim GPU correctness, deterministic CUDA gradients, mixed-precision support, universal
speedups, manylinux compatibility, or sanitizer cleanliness without corresponding genuine results.
