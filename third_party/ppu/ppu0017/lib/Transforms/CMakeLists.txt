add_triton_library(PPU0017Transforms
  WarpSpecialization.cpp
  WarpSpecialization/CodePartitionUtility.cpp
  WarpSpecialization/TaskIdPropagation.cpp
  WarpSpecialization/Utility.cpp
  WarpSpecialization/WSBuffer.cpp
  WarpSpecialization/WSCodePartition.cpp
  WarpSpecialization/WSDataPartition.cpp
  WarpSpecialization/WSLowerMem.cpp
  WarpSpecialization/WSLowerToken.cpp
  WarpSpecialization/WSSpecialize.cpp
  WarpSpecialization/WSTaskIdPropagate.cpp
  WarpSpecialization/WSTaskPartition.cpp

  DEPENDS
  PPU0017TransformsIncGen
  PPUWSTableGen
  PPUWSAttrDefsIncGen

  LINK_LIBS PUBLIC
  PPUWSIR
  TritonIR
  TritonGPUIR
  TritonPPUGPUIR
  MLIRTransformUtils
  MLIRNVVMDialect
)
