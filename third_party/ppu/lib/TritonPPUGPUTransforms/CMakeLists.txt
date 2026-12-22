add_triton_library(TritonPPUGPUTransforms
  AcceleratePPUMatmul.cpp
  AIULowering.cpp
  OptimizeNativeFp8DotB.cpp
  PPUReorderInstructions.cpp
  Utility.cpp
  PlanCTA.cpp
  OptimizeDescriptorEncoding.cpp
  PPUWGMMAPipeline.cpp
  ProxyFenceInsertion.cpp
  FenceInsertion.cpp
  TMALowering.cpp

  DEPENDS
  TritonPPUGPUTransformsIncGen
  TritonPPUGPUTableGen
  TritonGPUIR

  LINK_LIBS PUBLIC
  TritonAnalysis
)

target_include_directories(TritonPPUGPUTransforms PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_include_directories(TritonPPUGPUTransforms PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/../../include)
