# tensorflow-custom-op-kernel-lab

An original, production-oriented TensorFlow 2.21 custom operation implementing fused masked
RMSNorm for sequence tensors. It covers C++ registration and shape inference, parallel CPU
kernels, real CUDA kernels, a compiled backward operation, `tf.custom_gradient`, Keras,
SavedModel, wheels, numerical verification, and honest benchmarking.

## Mathematics and contract

For `x[B,S,H]`, `mask[B,S]`, and trainable `gamma[H]`, an unmasked row computes
`r = 1/sqrt(mean(x²) + epsilon)` and `y[h] = x[h] r gamma[h]`. A masked row returns zeros for
both `y` and `r`. The compiled backward kernel uses
`dx[h] = r gamma[h] dy[h] - x[h] r³ sum(dy*gamma*x)/H` and
`dgamma[h] += dy[h] x[h] r`. CPU supports float32/float64; CUDA supports float32 on Linux.

```mermaid
flowchart LR
  P["Python/Keras API"] --> C["tf.custom_gradient"]
  C --> F["FusedMaskedRmsNorm"]
  C --> G["FusedMaskedRmsNormGrad"]
  F --> CPU["Parallel CPU rows"]
  G --> CPU
  F --> CUDA["CUDA block reductions"]
  G --> CUDA
```

Static shape inference enforces ranks and cross-input dimensions. Runtime kernels repeat these
checks and reject `H=0` and non-positive epsilon. Empty batch and sequence dimensions are valid.

## Build and install

Linux is the supported wheel platform. TensorFlow include, link, ABI, CUDA, and cuDNN metadata
come exclusively from `tf.sysconfig`; no TensorFlow paths are hard-coded.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
pytest -q -m 'not gpu'
tf-custom-op-lab doctor
```

Build controls are `TF_CUSTOM_OP_BUILD_TYPE=Release|Debug`,
`TF_CUSTOM_OP_ENABLE_CUDA=ON|OFF`, and `TF_CUSTOM_OP_CUDA_ARCHITECTURES` (a CMake CUDA
architecture list). CUDA mode fails clearly outside Linux or without nvcc. A sanitizer developer
build can use `CXXFLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer'` and matching
`LDFLAGS`.

```bash
python -m build
python -m pip install dist/tf_fused_rmsnorm-*.whl
TF_CUSTOM_OP_ENABLE_CUDA=ON TF_CUSTOM_OP_CUDA_ARCHITECTURES=80 python -m pip install -v .
```

## Quick start and Keras

```python
import tensorflow as tf
from tf_fused_rmsnorm import fused_masked_rms_norm, FusedMaskedRMSNormLayer
x = tf.random.normal([2, 4, 17])
mask = tf.constant([[True, True, False, True], [True, False, True, True]])
gamma = tf.Variable(tf.ones([17]))
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(fused_masked_rms_norm(x, mask, gamma))
dx, dgamma = tape.gradient(loss, [x, gamma])
y = FusedMaskedRMSNormLayer()((x, mask))
```

The layer also accepts `{"x": x, "mask": mask}`, requires a statically known hidden dimension,
and serializes epsilon. SavedModel graphs contain the native op: import this package (thereby
loading its library) before deserializing in a fresh process.

## Testing, verification, and benchmarking

`pytest -q -m 'not gpu'` covers float32/float64, odd sizes, masks, shape failures, static inferred
shapes, compiled gradients versus TensorFlow autodiff and finite differences, `tf.function`,
Keras, SavedModel, loader, CLI, and packaging. GPU tests skip unless both a CUDA build and
hardware exist; a skip is not validation.

```bash
tf-custom-op-lab verify --output artifacts/verification
tf-custom-op-lab benchmark --batch 32 --sequence 128 --hidden 768 --iterations 100 --device CPU --output artifacts/benchmark
tf-custom-op-lab saved-model-demo --output artifacts/saved_model
```

Reports contain environment, timing distribution, synchronization, and numerical errors. No
performance claim is made without measurements for the stated configuration.

## Validated environments and limitations

See [VALIDATION.md](VALIDATION.md) for results actually obtained. CUDA gradient gamma reduction
uses float32 atomics, so its final low bits are nondeterministic. Float16/bfloat16 are deliberately
not registered. Higher-order derivatives through the compiled gradient are not supplied. Linux
CUDA only; CPU wheels depend on TensorFlow's platform ABI. Roadmap: deterministic CUDA gamma
reduction, validated mixed precision, and published manylinux wheels. Apache-2.0 licensed.
