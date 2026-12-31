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

#ifndef PPU_TRANSFORMS_PASSES
#define PPU_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def PPUGPUWarpSpecialization
    : Pass<"ppugpu-warp-specialization", "mlir::ModuleOp"> {
  let summary = "Automatic Warp specialization for PPU GPU";

  let description = [{
    This pass automatically partitions user-defined kernels into
    warp-specialized kernels, enabling finer-grained scheduling
    and improved utilization of hardware resources. Warp specialization
    requires all loads in the selected loops to use TMA. Loops containing
    regular pointer loads are left to the standard software pipeline.
    Multi-CTA kernels also use the standard software pipeline because
    producer-consumer token lowering currently supports only one CTA.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::NVVM::NVVMDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::ppu_gpu::TritonPPUGPUDialect",
                           "mlir::triton::ppuws::PPUWSDialect"];
  let options = [Option<"numStages", "num-stages", "int32_t", /*default*/ "0",
                        "number of buffers for warp specialization">,
                 Option<"dumpIntermediateSteps", "dump-intermediate-steps",
                        "bool", /*default*/ "false",
                        "Dump intermediate steps">];
}

def PPUGPUTestWSTaskPartition
    : Pass<"ppugpu-test-ws-task-partition", "mlir::ModuleOp"> {
  let summary = "test warp specialization task partition";

  let description = "This pass computes a warp schedule partition by annoating "
                    "anchor operations with async task ids";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];
  let options = [Option<"numWarpGroups", "num-warp-groups", "int32_t",
                        /*default*/ "0",
                        "number of warp groups for warp specialization">];
}

def PPUGPUTestWSTaskIdPropagate
    : Pass<"ppugpu-test-taskid-propagate", "mlir::ModuleOp"> {
  let summary = "test warp specialization task id propagation";

  let description = [{
    This pass propagates the `async_task_id` annotation to the dependencies
    of any op that has it set.  This has the functional effect of partitioning
    the graph into multiple async tasks, based on the initial annotation.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];

  let options = [Option<"numWarpGroups", "num-warp-groups", "int32_t",
                        /*default*/ "0",
                        "number of warp groups for warp specialization">];
}

def PPUGPUTestWSDataPartition
    : Pass<"ppugpu-test-ws-data-partition", "mlir::ModuleOp"> {
  let summary = "test warp specialization data partition";

  let description = "This pass partitions operations into multiple "
                    "suboperations which operate on smaller data shapes";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];
  let options = [Option<"numWarpGroups", "num-warp-groups", "int32_t",
                        /*default*/ "0",
                        "number of warp groups for warp specialization">];
}

def PPUGPUTestWSCodePartition
    : Pass<"ppugpu-test-ws-code-partition", "mlir::ModuleOp"> {
  let summary = "test warp specialization code partition";

  let description =
      "This pass generates warp specialized code baed on task id attributes.";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::ppu_gpu::TritonPPUGPUDialect",
                           "mlir::triton::ppuws::PPUWSDialect"];
  let options = [Option<"numBuffers", "num-buffers", "int32_t", /*default*/ "0",
                        "number of buffering for producer-consumer">,
                 Option<"numWarpGroups", "num-warp-groups", "int32_t",
                        /*default*/ "0",
                        "number of warp groups for warp specialization">,
                 Option<"requestedRegisters", "requested-registers", "int32_t",
                        /*default*/ "232",
                        "number of register requested for computation group">];
}

#endif // PPU_TRANSFORMS_PASSES
