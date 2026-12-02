add_triton_library(TritonPPUGPUIR
  Dialect.cpp
  Ops.cpp

  DEPENDS
  TritonPPUGPUTableGen
  TritonPPUGPUAttrDefsIncGen

  LINK_LIBS PUBLIC
  MLIRLLVMDialect
  TritonIR
  TritonGPUIR
  TritonPPUGPUTransforms
)
