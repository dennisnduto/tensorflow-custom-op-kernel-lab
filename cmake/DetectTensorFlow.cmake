execute_process(
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/detect_tensorflow.py"
  RESULT_VARIABLE TF_DETECT_RESULT
  OUTPUT_FILE "${CMAKE_CURRENT_BINARY_DIR}/TensorFlowConfig.generated.cmake"
  ERROR_VARIABLE TF_DETECT_ERROR)
if(NOT TF_DETECT_RESULT EQUAL 0)
  message(FATAL_ERROR "TensorFlow discovery failed: ${TF_DETECT_ERROR}")
endif()
include("${CMAKE_CURRENT_BINARY_DIR}/TensorFlowConfig.generated.cmake")
message(STATUS "TensorFlow ${TF_VERSION}; ABI=${TF_CXX11_ABI}; CUDA=${TF_IS_CUDA_BUILD}")
