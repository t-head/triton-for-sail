add_triton_library(PPUWSIR
  Dialect.cpp
  Ops.cpp

  DEPENDS
  PPUWSTableGen
  PPUWSAttrDefsIncGen

  LINK_LIBS PUBLIC
  TritonIR
  TritonGPUIR
)
