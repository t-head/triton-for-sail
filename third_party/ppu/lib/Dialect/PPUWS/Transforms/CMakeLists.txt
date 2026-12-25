add_triton_library(PPUWSTransforms
  LowerWarpGroup.cpp

  DEPENDS
  PPUWSTransformsIncGen

  LINK_LIBS PUBLIC
  TritonIR
  TritonGPUIR
  PPUWSIR
  MLIRTransformUtils
)
