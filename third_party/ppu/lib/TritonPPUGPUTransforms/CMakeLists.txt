add_triton_library(TritonPPUGPUTransforms
  AcceleratePPUMatmul.cpp
  AIULowering.cpp
  OptimizeNativeFp8DotB.cpp
  ConSanPPU.cpp
  PPUReorderInstructions.cpp
  PlanCTA.cpp
  OptimizeDescriptorEncoding.cpp
  ProxyFenceInsertion.cpp
  FenceInsertion.cpp
  TMALowering.cpp

  DEPENDS
  TritonPPUGPUTransformsIncGen
  TritonGPUIR
  TritonInstrumentIR
  TritonInstrumentTransforms

  LINK_LIBS PUBLIC
  TritonIR
  TritonGPUIR
  TritonAnalysis
  TritonInstrumentTransforms
  TritonInstrumentIR
)

target_include_directories(TritonPPUGPUTransforms PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_include_directories(TritonPPUGPUTransforms PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/../../include)

# Only the planner inspects LLVM reader plans. Keep the conversion dependency
# out of users of TritonPPUGPUTransforms such as triton-llvm-opt.
add_triton_library(TritonPPUAIULayoutPlanner
  AIULayoutPlanner.cpp

  DEPENDS
  TritonPPUGPUTransformsIncGen

  LINK_LIBS PUBLIC
  TritonPPUGPUToLLVM
  TritonGPUTransforms
)
