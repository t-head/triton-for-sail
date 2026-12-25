add_triton_library(TritonPPUGPUIR
  Dialect.cpp
  PPUMmaSmemAttrs.cpp
  Ops.cpp
  ../Transforms/TMAUtilities.cpp
  ../../../TritonPPUGPUTransforms/Utility.cpp

  DEPENDS
  TritonPPUGPUTableGen
  TritonPPUGPUAttrDefsIncGen
  TritonPPUGPUOpInterfacesIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRLLVMDialect
  TritonIR
  TritonGPUIR
)
