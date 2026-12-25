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

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect"
  ];

  let options = [
    Option<"computeCapability", "compute-capability",
           "int32_t", /*default*/"90",
           "device compute capability">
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

def TritonPPUGPUTMALoweringPass : Pass<"triton-ppu-tma-lowering", "mlir::ModuleOp"> {
  let summary = "lower to TMA load/store operations";
  let description = [{
    Lower Triton descriptor load to TMA load/store operations in TritonPPUGPUDialect.
  }];
  let dependentDialects = ["mlir::triton::ppu_gpu::TritonPPUGPUDialect"];
}

def TritonPPUGPUPlanCTAPass : Pass<"triton-ppu-gpu-plan-cta", "mlir::ModuleOp"> {
  let summary = "plan CTA";
  let description = [{
    This pass computes and applies "optimized" CTA tilings to DotOp, ReduceOp
    and StoreLikeOps operations.
  }];
  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect"
  ];
}

def TritonPPUGPUOptimizeDescriptorEncodingPass : Pass<"triton-ppu-optimize-descriptor-encoding", "mlir::ModuleOp"> {
  let summary = "Set encodings on tensor descriptor types";
  let description = [{
    Set shared memory encoding on tensor descriptors, which decides the swizzling mode and message size of the tma descriptor.
  }];
  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect",
    "mlir::triton::TritonDialect"
  ];
}

def TritonPPUGPUHoistTransposed8BitUnpermutePass : Pass<"triton-ppu-hoist-transposed-8bit-unpermute", "mlir::ModuleOp"> {
  let summary = "Hoist transposed 8-bit ldmatrix row un-permutation out of K-loops";
  let description = [{
    When a transposed 8-bit `ttg.local_load` (opIdx = 0) feeds a `dot` /
    `warp_group_dot` accumulator carried through an `scf.for` loop whose
    in-loop operations are invariant under M-dimension row permutation, mark
    the `local_load` to skip in-loop `unpermuteNonK` shuffles and insert a
    single `ttpg.unpermute_mma_rows` at the loop exit.
  }];
  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect",
    "mlir::triton::TritonDialect"
  ];
}

def TritonPPUGPUEarlyAsyncCopyPass : Pass<"triton-ppu-early-async-copy", "mlir::ModuleOp"> {
  let summary = "Hoist per-buffer async_copy_global_to_local ops earlier in pipelined loops";
  let description = [{
    In multi-operand pipelined `scf.for` loops, software pipelining places all
    next-iteration `ttg.async_copy_global_to_local` operations at the bottom of
    the loop body. When a multi-buffered shared-memory allocation finishes its
    last read earlier in the loop body, this pass hoists its
    `async_copy_global_to_local` (along with its paired `async_commit_group`
    and minimal safe backward slice) to overlap global memory latency with
    remaining dots or reductions while preserving shared-memory, global-memory,
    barrier, and `async_wait` ordering.
  }];
  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::ppu_gpu::TritonPPUGPUDialect",
    "mlir::triton::TritonDialect"
  ];
}

#endif
