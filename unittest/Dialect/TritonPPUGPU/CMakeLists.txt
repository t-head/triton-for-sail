add_triton_ut(
  NAME PPUMmaSmemAttrsTest
  SRCS PPUMmaSmemAttrsTest.cpp
  LIBS
    TritonAnalysis
    TritonGPUIR
    TritonPPUGPUIR
    TritonGPUTransforms
    TritonNvidiaGPUTransforms
    TritonPPUGPUTransforms
)
