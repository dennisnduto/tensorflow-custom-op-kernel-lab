import json

import tensorflow as tf


def cmake_list(values):
    return ";".join(value.replace(";", r"\;") for value in values)


compile_flags = tf.sysconfig.get_compile_flags()
link_flags = tf.sysconfig.get_link_flags()
info = tf.sysconfig.get_build_info()
abi = next((f.split("=", 1)[1] for f in compile_flags if "_GLIBCXX_USE_CXX11_ABI=" in f), "unknown")
print(f'set(TF_VERSION "{tf.__version__}")')
print(f'set(TF_COMPILE_FLAGS "{cmake_list(compile_flags)}")')
print(f'set(TF_LINK_FLAGS "{cmake_list(link_flags)}")')
print(f'set(TF_CXX11_ABI "{abi}")')
print(f'set(TF_IS_CUDA_BUILD "{str(bool(info.get("is_cuda_build", False))).upper()}")')
print(f'set(TF_CUDA_VERSION "{info.get("cuda_version", "unavailable")}")')
print(f'set(TF_CUDNN_VERSION "{info.get("cudnn_version", "unavailable")}")')
print(f'set(TF_BUILD_INFO_JSON [==[{json.dumps(info, sort_keys=True)}]==])')
