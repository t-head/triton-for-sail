/*
 * Copyright (c) 2026 T-Head Semiconductor Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef TRITONGPU_PASSES
#define TRITONGPU_PASSES

include "mlir/Pass/PassBase.td"


def TritonPPUGPUAccelerateMatmul : Pass<"tritonppugpu-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "ppu accelerate matmul";

  let description = [{
    Optimize the input/output layout of `dot` instruction to make them compatible hardware accelerators
    (e.g., PPU tensor cores)
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::ppu_gpu::TritonPPUGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonPPUAIULoweringPass : Pass<"tritonppu-aiu-lowering", "mlir::ModuleOp"> {
  let summary = "ppu aiu lowering";

  let description = [{
    Accelerate data movement from global memory to shared memory
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::ppu_gpu::TritonPPUGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonPPUGPUProxyFenceInsertion : Pass<"triton-ppu-gpu-proxy-fence-insertion", "mlir::ModuleOp"> {
  let summary = "Insert fences across generic and async proxy";

  let description = [{
    This pass is to insert memory fences to ensure that memory operations are
    properly ordered across generic and async operations.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::ppu_gpu::TritonPPUGPUDialect"];

  let options = [
    Option<"computeCapability", "compute-capability",
           "int32_t", /*default*/"90",
           "device compute capability">
  ];
}

def TritonPPUGPUHoistMBarrierLifecyclePass : Pass<"triton-ppu-gpu-hoist-mbarrier-lifecycle", "mlir::ModuleOp"> {
  let summary = "Hoist cross-CTA mbarrier lifecycles to function scope";

  let description = [{
    This pass moves cross-CTA mbarrier initialization to the beginning of the
    function and invalidation to function exits so cluster-visible mbarrier init
    fences can be inserted outside loops.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect"
  ];

  let options = [
    Option<"computeCapability", "compute-capability",
           "int32_t", /*default*/"90",
           "device compute capability">
  ];
}

def TritonPPUGPUReorderInstructions: Pass<"tritonppugpu-reorder-instructions", "mlir::ModuleOp"> {
  let summary = "Reorder instructions";

  let description = "This pass reorder instructions so as to (1) decrease register pressure (e.g., by moving "
                    "conversions from shared memory before their first use) and (2) be more friendly to LLVM "
                    "instruction scheduler.";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonPPUGPUOptimizeNativeFp8DotB : Pass<"tritonppugpu-optimize-native-fp8-dot-b", "mlir::ModuleOp"> {
  let summary = "Use native FP8 shared-K layout for loop-hoisted PPU0015 dot B operands";

  let description = [{
    Repack loop-invariant native FP8 B operands of PPU MMA v2 dots into a
    K-major swizzled shared layout so the dot operand can be loaded with
    native 8-bit ldmatrix instead of a transposed layout conversion.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonPPUGPUAssignCGALayoutsPass : Pass<"triton-ppu-gpu-assign-cga-layouts", "mlir::ModuleOp"> {
  let summary = "Assign CGA layouts";

  let description = [{
    This pass computes and assigns optimized CGA layouts to anchor ops such as DotOp and ReduceOp
    operations.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect"
  ];
}

def TritonPPUGPUOptimizeCTALocalityPass : Pass<"triton-ppu-gpu-optimize-cta-locality", "mlir::ModuleOp"> {
  let summary = "Optimize CTA locality";

  let description = [{
    This pass removes cross-CTA layout conversions by making their source and destination the same CGA layout.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect"
  ];
}

def TritonPPUGPUOptimizeDescriptorEncodingPass : Pass<"triton-ppu-gpu-optimize-descriptor-encoding", "mlir::ModuleOp"> {
  let summary = "Set encodings on tensor descriptor types";

  let description = [{
    Set shared memory encoding on tensor descriptors, which decides the swizzling mode and message size of the tma descriptor.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect"
  ];
}

def TritonPPUGPUFenceInsertion : Pass<"triton-ppu-gpu-fence-insertion", "mlir::ModuleOp"> {
  let summary = "Insert fences across generic and async proxy.";

  let description = [{
    This pass is to insert memory fences to ensure that memory operations are
    properly ordered across generic and async operations.
    This pass inserts fences at optimized location.
    There is a pass later to handle all the functional requirements
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect"
  ];
  let options = [
    Option<"computeCapability", "compute-capability", "int32_t", "90",
           "device compute capability">
  ];
}

def TritonPPUGPUTMALoweringPass : Pass<"triton-ppu-gpu-tma-lowering", "mlir::ModuleOp"> {
  let summary = "lower to TMA load/store operations";

  let description = [{
    Lower Triton descriptor load to TMA load/store operations in TritonPPUGPUDialect.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect"
  ];
}

#endif
