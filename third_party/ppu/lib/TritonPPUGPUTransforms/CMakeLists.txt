add_triton_library(TritonPPUGPUTransforms
  AcceleratePPUMatmul.cpp
  AIULowering.cpp
  Utility.cpp
  PPUWGMMAPipeline.cpp
  ProxyFenceInsertion.cpp
  FenceInsertion.cpp
  TMALowering.cpp
  PlanCTA.cpp
  OptimizeDescriptorEncoding.cpp
  HoistTransposed8BitUnpermute.cpp
  EarlyAsyncCopy.cpp
  ../Dialect/TritonPPUGPU/Transforms/TMAUtilities.cpp

  DEPENDS
  TritonPPUGPUTransformsIncGen
  TritonGPUIR
)

target_include_directories(TritonPPUGPUTransforms PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_include_directories(TritonPPUGPUTransforms PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/../../include)
