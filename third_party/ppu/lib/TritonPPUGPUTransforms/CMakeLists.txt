add_triton_library(TritonPPUGPUTransforms
  AcceleratePPUMatmul.cpp
  AIULowering.cpp
  OptimizeNativeFp8DotB.cpp
  ConSanPPU.cpp
  ClusterBarrierInsertion.cpp
  HoistMBarrierLifecycle.cpp
  MBarrierUtilities.cpp
  PPUReorderInstructions.cpp
  AssignCGALayouts.cpp
  OptimizeCTALocality.cpp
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
  MLIRSCFUtils
)

target_include_directories(TritonPPUGPUTransforms PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_include_directories(TritonPPUGPUTransforms PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/../../include)
