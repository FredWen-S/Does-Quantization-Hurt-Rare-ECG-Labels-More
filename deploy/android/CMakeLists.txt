cmake_minimum_required(VERSION 3.22)
project(ecg_bench CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ORT_DIR: the unpacked onnxruntime-android AAR (headers/ and jni/arm64-v8a/libonnxruntime.so)
set(ORT_DIR "" CACHE PATH "unpacked onnxruntime-android AAR")
if(NOT EXISTS "${ORT_DIR}/headers/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "set ORT_DIR to the unpacked onnxruntime-android AAR")
endif()

add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
  IMPORTED_LOCATION "${ORT_DIR}/jni/${ANDROID_ABI}/libonnxruntime.so"
  INTERFACE_INCLUDE_DIRECTORIES "${ORT_DIR}/headers")

add_executable(ecg_bench ecg_bench.cpp)
target_compile_options(ecg_bench PRIVATE -O2 -Wall)
target_link_libraries(ecg_bench PRIVATE onnxruntime)
# look for libonnxruntime.so next to the binary (no LD_LIBRARY_PATH needed)
set_target_properties(ecg_bench PROPERTIES LINK_FLAGS "-Wl,-rpath,\$ORIGIN")
