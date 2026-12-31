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

#include "WarpSpecialization/CodePartitionUtility.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "ppu/include/Dialect/PPUWS/IR/Dialect.h"
#include "ppu/ppu0017/include/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Tools/Sys/Dump.h"

#define DEBUG_TYPE "ppugpu-warp-specialization"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir {
namespace ppu {
void doTaskPartition(triton::FuncOp &funcOp, unsigned numWarpGroups);
int doTaskIdPropagate(triton::FuncOp &funcOp);
bool doDataPartition(triton::FuncOp &funcOp, unsigned numConsumerGroups);
void doCodePartition(triton::FuncOp &funcOp, unsigned numBuffers);
void doTokenLowering(triton::FuncOp &funcOp, unsigned numConsumerGroups);
} // namespace ppu

#define GEN_PASS_DEF_PPUGPUWARPSPECIALIZATION
#include "ppu/ppu0017/include/Transforms/Passes.h.inc"

class PPUGPUWarpSpecializationPass
    : public impl::PPUGPUWarpSpecializationBase<PPUGPUWarpSpecializationPass> {
public:
  using impl::PPUGPUWarpSpecializationBase<
      PPUGPUWarpSpecializationPass>::PPUGPUWarpSpecializationBase;

  void runOnFuncOp(triton::FuncOp funcOp) {
    auto moduleOp = funcOp->getParentOfType<ModuleOp>();
    // Keep the regular pipeline for multi-CTA kernels; remote-CTA token
    // lowering is not supported.
    if (mlir::triton::gpu::TritonGPUDialect::getNumCTAs(moduleOp) != 1)
      return;

    SmallVector<scf::ForOp> loops;
    funcOp->walk([&](scf::ForOp forOp) {
      if (forOp->hasAttr(mlir::triton::kWarpSpecializeAttrName) &&
          triton::getNumStagesOrDefault(forOp, numStages) > 1)
        loops.push_back(forOp);
    });
    if (loops.empty())
      return;

    for (scf::ForOp loop : loops) {
      bool hasRegularLoad =
          loop->walk([&](triton::LoadOp) { return WalkResult::interrupt(); })
              .wasInterrupted();
      if (hasRegularLoad)
        return;
    }

    int numWarps = mlir::triton::gpu::lookupNumWarps(funcOp);
    if (numWarps != 4)
      return;

    // Skip warpspec only if an scf.if with an else block contains producer or
    // channel-producing ops (loads/dots). Pure consumer arithmetic inside
    // if/else (e.g., causal masking or conditional rescale) has no channels.
    bool hasChannelElse = false;
    funcOp->walk([&](scf::IfOp ifOp) {
      if (!ifOp.elseBlock())
        return;
      bool hasChanOp =
          ifOp->walk([&](Operation *nested) {
                if (isa<triton::LoadOp, triton::DescriptorLoadOp,
                        triton::ppu_gpu::WarpGroupDotOp,
                        triton::ppu_gpu::WarpGroupDotScaledOp>(nested))
                  return WalkResult::interrupt();
                return WalkResult::advance();
              })
              .wasInterrupted();
      if (hasChanOp)
        hasChannelElse = true;
    });
    if (hasChannelElse)
      return;

    OpBuilder builder(funcOp);
    // Scaled dots cannot be partitioned across consumer warp groups.
    bool hasScaledDot =
        funcOp
            ->walk([&](Operation *op) {
              if (isa<triton::ppu_gpu::WarpGroupDotScaledOp>(op))
                return WalkResult::interrupt();
              return WalkResult::advance();
            })
            .wasInterrupted();
    unsigned numWarpGroups = hasScaledDot ? 2 : 3;
    // FIXME: skip data partitioning with on-host TMA.
    bool success = false;
    for (; numWarpGroups >= 2; numWarpGroups--) {
      auto snapshot = cast<triton::FuncOp>(funcOp->clone());
      auto restoreSnapshot = [&]() {
        funcOp->setAttrs(snapshot->getAttrs());
        funcOp.getBody().takeBody(snapshot.getBody());
        snapshot->destroy();
      };
      // Partition key ops into multiple async tasks.
      ppu::doTaskPartition(funcOp, numWarpGroups);
      if (dumpIntermediateSteps) {
        ::mlir::triton::tools::mlirDumpsOrDbgs()
            << "// -----// WarpSpec internal IR Dump After: doTaskPartition\n"
            << moduleOp << "\n\n\n";
      }
      // Propagate taskId.
      int retCode = ppu::doTaskIdPropagate(funcOp);
      if (retCode == -1) {
        restoreSnapshot();
        continue;
      }
      if (dumpIntermediateSteps) {
        ::mlir::triton::tools::mlirDumpsOrDbgs()
            << "// -----// WarpSpec internal IR Dump After: doTaskIdPropagate\n"
            << moduleOp << "\n\n\n";
      }

      // Partition ops into parallel sub ops.
      if (ppu::doDataPartition(funcOp, numWarpGroups - 1)) {
        if (dumpIntermediateSteps) {
          ::mlir::triton::tools::mlirDumpsOrDbgs()
              << "// -----// WarpSpec internal IR Dump After: doDataPartition\n"
              << moduleOp << "\n\n\n";
        }
        success = true;
        snapshot->destroy();
        break;
      }
      restoreSnapshot();
    }
    if (!success) {
      mlir::emitError(
          getOperation()->getLoc(),
          "failed to partition the function into warp-specialized code");
      return signalPassFailure();
    }

    ppu::doCodePartition(funcOp, numStages);
    if (dumpIntermediateSteps) {
      ::mlir::triton::tools::mlirDumpsOrDbgs()
          << "// -----// WarpSpec internal IR Dump After: doCodePartition\n"
          << moduleOp << "\n\n\n";
    }
    ppu::doTokenLowering(funcOp, numWarpGroups - 1);
    ppu::invalidateWarpSpecializeBarriers(funcOp);
    // Clear num_stages to disable SWP.
    funcOp->walk([&](scf::ForOp forOp) {
      forOp->setAttr(mlir::triton::kNumStagesAttrName,
                     builder.getI32IntegerAttr(0));
    });
  }

  void runOnOperation() override {
    if (numStages <= 1)
      return;

    getOperation()->walk([&](triton::FuncOp funcOp) { runOnFuncOp(funcOp); });
  }
};

} // namespace mlir
