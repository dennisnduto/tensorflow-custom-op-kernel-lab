// Optional TensorFlow-source-tree test. Python graph tests exercise the same shape function
// when building against the pip package, where TensorFlow's C++ test libraries are not shipped.
#include "tensorflow/core/framework/shape_inference_testutil.h"
#include "tensorflow/core/platform/test.h"
// Kept as a source-tree integration hook; see tests/test_shapes.py for the supported test path.
