add_triton_library(PPUWSTransforms
  LowerAref.cpp
  LowerWarpGroup.cpp
  InsertAref.cpp
  Utilities.cpp
  AssignStagePhase.cpp

  DEPENDS
  PPUWSTransformsIncGen

  LINK_LIBS PUBLIC
  TritonIR
  TritonGPUIR
  TritonPPUGPUIR
  PPUWSIR
  MLIRTransformUtils
)
