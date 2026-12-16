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

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "ppu/ppu0017/include/Transforms/Passes.h"
#include "ppu/include/Dialect/PPUWS/IR/Dialect.h"
#include "third_party/ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"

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
    SmallVector<scf::ForOp> loops;
    funcOp->walk([&](scf::ForOp forOp) {
      if (forOp->hasAttr(mlir::triton::kWarpSpecializeAttrName))
        loops.push_back(forOp);
    });
    if (loops.empty())
      return;

    int numWarps = mlir::triton::gpu::lookupNumWarps(funcOp);
    auto moduleOp = funcOp->getParentOfType<ModuleOp>();
    if (numWarps != 4 ||
        mlir::triton::gpu::TritonGPUDialect::getNumCTAs(moduleOp) != 1)
      return;

    for (auto forOp : loops) {
      int64_t loopNumStages = numStages;
      if (auto attr = forOp->getAttrOfType<IntegerAttr>(
              mlir::triton::kNumStagesAttrName))
        loopNumStages = attr.getInt();
      if (loopNumStages <= 0)
        return;
      // Pointer loads use the regular software pipeline instead of WS.
      bool hasRegularLoad =
          forOp->walk([&](triton::LoadOp) {
                    return WalkResult::interrupt();
                  })
              .wasInterrupted();
      if (hasRegularLoad)
        return;
    }

    // FIXME: skip warpspec if there is else block. Need to improve
    // CodePartitioning to correctly handle channels in else block.
    bool hasElse = false;
    funcOp->walk([&](scf::IfOp ifOp) {
      if (ifOp.elseBlock()) {
        for (Operation &op : ifOp.elseBlock()->getOperations()) {
          hasElse = true;
        }
      }
    });
    if (hasElse)
      return;

    OpBuilder builder(funcOp);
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
        llvm::dbgs()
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
        llvm::dbgs()
            << "// -----// WarpSpec internal IR Dump After: doTaskIdPropagate\n"
            << moduleOp << "\n\n\n";
      }

      // Partition ops into parallel sub ops.
      if (ppu::doDataPartition(funcOp, numWarpGroups - 1)) {
        if (dumpIntermediateSteps) {
          llvm::dbgs()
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
      funcOp.emitError("warp specialization failed: no valid partition "
                       "configuration found for 2 or 3 warp groups");
      signalPassFailure();
      return;
    }

    ppu::doCodePartition(funcOp, numStages);
    if (dumpIntermediateSteps) {
      llvm::dbgs()
          << "// -----// WarpSpec internal IR Dump After: doCodePartition\n"
          << moduleOp << "\n\n\n";
    }
    ppu::doTokenLowering(funcOp, numWarpGroups - 1);
    // Clear num_stages to disable SWP.
    funcOp->walk([&](scf::ForOp forOp) {
      if (!forOp->getParentOfType<mlir::triton::gpu::WarpSpecializeOp>())
        return;
      forOp->setAttr(mlir::triton::kNumStagesAttrName,
                     builder.getI32IntegerAttr(0));
    });
  }

  void runOnOperation() override {
    getOperation()->walk([&](triton::FuncOp funcOp) { runOnFuncOp(funcOp); });
  }
};

} // namespace mlir
