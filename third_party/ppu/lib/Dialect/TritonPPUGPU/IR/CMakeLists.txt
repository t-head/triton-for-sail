add_triton_library(TritonPPUGPUIR
  Dialect.cpp
  Ops.cpp
  ../Transforms/TMAUtilities.cpp

  DEPENDS
  TritonPPUGPUTableGen
  TritonPPUGPUAttrDefsIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRLLVMDialect
  TritonIR
  TritonGPUIR
  TritonPPUGPUTransforms
)
