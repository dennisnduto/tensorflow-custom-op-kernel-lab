from __future__ import annotations

from functools import lru_cache
from importlib import resources
from pathlib import Path

import tensorflow as tf

from .errors import CustomOpLoadError


def library_path() -> Path:
    root = resources.files("tf_fused_rmsnorm")
    candidates = list(root.glob("_fused_masked_rmsnorm_ops.*"))
    candidates = [Path(p) for p in candidates if p.suffix in {".so", ".dylib", ".dll", ".pyd"}]
    if not candidates:
        raise CustomOpLoadError(
            "Native FusedMaskedRmsNorm library is missing. Install a platform wheel or rebuild "
            "from source with TensorFlow 2.21 and a C++17 compiler."
        )
    return candidates[0]


@lru_cache(maxsize=1)
def load_library():
    path = library_path()
    try:
        return tf.load_op_library(str(path))
    except (tf.errors.NotFoundError, tf.errors.InvalidArgumentError, OSError) as exc:
        raise CustomOpLoadError(
            f"Could not load {path}. The wheel may be incompatible with TensorFlow "
            f"{tf.__version__}, this platform, or its C++ ABI. Original error: {exc}"
        ) from exc
