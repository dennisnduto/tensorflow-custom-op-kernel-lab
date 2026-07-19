# ABI and packaging
The PEP 517 build calls TensorFlow in the build interpreter and consumes its sysconfig compile and
link flags, including the C++ ABI selection. scikit-build-core installs the shared object beside
Python sources, so resource lookup works after wheel installation without global path mutation.
