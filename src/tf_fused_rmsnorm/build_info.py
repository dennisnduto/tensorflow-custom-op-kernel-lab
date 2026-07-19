from __future__ import annotations
import platform
import sys
import tensorflow as tf


def build_info():
    try:
        from . import build_metadata as meta
        native = {
            "tensorflow": meta.TF_VERSION,
            "cxx_abi": meta.CXX_ABI,
            "build_type": meta.BUILD_TYPE,
            "compiler": meta.COMPILER,
            "cuda_enabled": meta.CUDA_ENABLED,
            "cuda_compiler": meta.CUDA_COMPILER,
            "cuda_architectures": meta.CUDA_ARCHITECTURES,
            "cuda_version": meta.CUDA_VERSION,
            "cudnn_version": meta.CUDNN_VERSION,
            "python": meta.PYTHON,
            "platform": meta.PLATFORM,
        }
    except ImportError:
        native = {"available": False}
    return {
        "package_version": "0.1.0",
        "python": sys.version.split()[0],
        "runtime_tensorflow": tf.__version__,
        "runtime_compile_flags": tf.sysconfig.get_compile_flags(),
        "runtime_link_flags": tf.sysconfig.get_link_flags(),
        "tensorflow_build_info": tf.sysconfig.get_build_info(),
        "platform": platform.platform(),
        "native": native,
    }


def doctor():
    from .loader import library_path, load_library
    report = build_info()
    report["physical_devices"] = [d.name for d in tf.config.list_physical_devices()]
    report["logical_devices"] = [d.name for d in tf.config.list_logical_devices()]
    try:
        report["library_path"] = str(library_path())
        load_library()
        report["operation_loadable"] = True
        report["cpu_kernel"] = True
        report["gpu_kernel_compiled"] = bool(report.get("native", {}).get("cuda_enabled", False))
    except Exception as exc:  # diagnostic API intentionally returns structured failure
        report["operation_loadable"] = False
        report["load_error"] = str(exc)
    return report
