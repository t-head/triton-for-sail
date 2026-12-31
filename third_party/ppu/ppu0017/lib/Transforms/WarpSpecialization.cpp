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
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "ppu/include/Dialect/PPUWS/IR/Dialect.h"
#include "ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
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

// Pipeline consumer-side WarpGroupDot / WarpGroupDotScaled inside
// WarpSpecializePartitionsOp with kNumMmaInFlight = 1:
//   - Mark dot isAsync = true
//   - Wait pendings = 1 right after dot (overlaps previous WGMMA with next
//     iteration's barrier waits and scale loads/converts)
//   - Delay empty-barrier ArriveBarrierOps by 1 iteration (predicated by
//     hasPrev) and emit final pendings = 0 wait + release after the loop.
static void pipelineConsumerWGMMA(triton::FuncOp funcOp, int numStages) {
  if (numStages < 3)
    return;
  namespace ttpg = mlir::triton::ppu_gpu;
  namespace ttg = mlir::triton::gpu;

  SmallVector<scf::ForOp> candidateLoops;
  funcOp->walk([&](ttg::WarpSpecializePartitionsOp partOp) {
    for (Region &region : partOp.getPartitionRegions()) {
      region.walk([&](scf::ForOp forOp) { candidateLoops.push_back(forOp); });
    }
  });

  for (scf::ForOp forOp : candidateLoops) {
    Block *body = forOp.getBody();
    SmallVector<Operation *> dots;
    for (Operation &op : *body) {
      if (isa<ttpg::WarpGroupDotOp, ttpg::WarpGroupDotScaledOp>(&op))
        dots.push_back(&op);
    }
    if (dots.size() != 1)
      continue;
    Operation *dotOp = dots[0];
    bool isAsync = false;
    Value accIn, dotOut;
    if (auto d = dyn_cast<ttpg::WarpGroupDotOp>(dotOp)) {
      isAsync = d.getIsAsync();
      accIn = d.getC();
      dotOut = d.getD();
    } else if (auto d = dyn_cast<ttpg::WarpGroupDotScaledOp>(dotOp)) {
      isAsync = d.getIsAsync();
      accIn = d.getC();
      dotOut = d.getD();
    }
    if (isAsync)
      continue;

    auto accArg = dyn_cast<BlockArgument>(accIn);
    if (!accArg || accArg.getOwner() != body)
      continue;
    unsigned accIterIdx = accArg.getArgNumber() - forOp.getNumInductionVars();
    auto yieldOp = cast<scf::YieldOp>(body->getTerminator());
    if (yieldOp.getOperand(accIterIdx) != dotOut || !dotOut.hasOneUse())
      continue;

    // Collect ArriveBarrierOps after dotOp sharing a common MemDescIndexOp idx.
    SmallVector<ttpg::ArriveBarrierOp> arriveOps;
    Value commonIdx;
    bool validArrives = true;
    bool afterDot = false;
    for (Operation &op : *body) {
      if (&op == dotOp) {
        afterDot = true;
        continue;
      }
      if (!afterDot)
        continue;
      if (auto arr = dyn_cast<ttpg::ArriveBarrierOp>(&op)) {
        if (arr.getPred()) {
          validArrives = false;
          break;
        }
        auto idxOp = dyn_cast_or_null<ttg::MemDescIndexOp>(
            arr.getAlloc().getDefiningOp());
        if (!idxOp) {
          validArrives = false;
          break;
        }
        auto ringTy = cast<ttg::MemDescType>(idxOp.getSrc().getType());
        if (ringTy.getShape()[0] < 2) {
          validArrives = false;
          break;
        }
        if (!commonIdx) {
          commonIdx = idxOp.getIndex();
        } else {
          // Before CSE, two channels may compute identical bufferIdx via
          // distinct SSA values; accept if barrier ring sizes match.
          auto t0 = cast<ttg::MemDescType>(
              cast<ttg::MemDescIndexOp>(arriveOps[0].getAlloc().getDefiningOp())
                  .getSrc()
                  .getType());
          auto ti = cast<ttg::MemDescType>(idxOp.getSrc().getType());
          if (t0.getShape()[0] != ti.getShape()[0]) {
            validArrives = false;
            break;
          }
        }
        arriveOps.push_back(arr);
      }
    }
    if (!validArrives || arriveOps.empty() || !commonIdx)
      continue;

    // Record (barrierAlloc, singleBarType, count) for post-loop final release.
    struct BarReleaseInfo {
      Value alloc;
      Type viewType;
      uint32_t count;
      Location loc;
      Attribute taskIdAttr;
      Attribute clusterArriveAttr;
    };
    SmallVector<BarReleaseInfo> releaseInfos;
    for (auto arr : arriveOps) {
      auto idxOp = cast<ttg::MemDescIndexOp>(arr.getAlloc().getDefiningOp());
      releaseInfos.push_back({idxOp.getSrc(), arr.getAlloc().getType(),
                              arr.getCount(), arr.getLoc(),
                              arr->getAttr("async_task_id"),
                              arr->getAttr("ppu.cluster_arrive")});
    }

    // Rebuild scf.for with 2 extra iter_args: (prevIdx: i32, hasPrev: i1).
    OpBuilder b(forOp);
    Location loc = forOp.getLoc();
    Value c0 = arith::ConstantIntOp::create(b, loc, 0, 32);
    Value cFalse = arith::ConstantIntOp::create(b, loc, 0, 1);
    Value cTrue = arith::ConstantIntOp::create(b, loc, 1, 1);

    SmallVector<Value> newInitArgs(forOp.getInitArgs().begin(),
                                   forOp.getInitArgs().end());
    unsigned prevIdxPos = newInitArgs.size();
    unsigned hasPrevPos = newInitArgs.size() + 1;
    newInitArgs.push_back(c0);
    newInitArgs.push_back(cFalse);

    auto newForOp =
        scf::ForOp::create(b, loc, forOp.getLowerBound(), forOp.getUpperBound(),
                           forOp.getStep(), newInitArgs);
    newForOp->setAttrs(forOp->getAttrs());
    // Move original body into newForOp and append 2 new region iter_args.
    Block *newBody = newForOp.getBody();
    newBody->erase();
    newForOp.getRegion().takeBody(forOp.getRegion());
    newBody = newForOp.getBody();
    Value prevIdxArg = newBody->addArgument(b.getI32Type(), loc);
    Value hasPrevArg = newBody->addArgument(b.getI1Type(), loc);

    // Replace old loop results with newForOp results.
    for (unsigned i = 0; i < forOp.getNumResults(); ++i)
      forOp.getResult(i).replaceAllUsesWith(newForOp.getResult(i));
    forOp.erase();

    // Mark dot async and insert pendings=1 wait right after it.
    if (auto d = dyn_cast<ttpg::WarpGroupDotOp>(dotOp))
      d.setIsAsync(true);
    else if (auto d = dyn_cast<ttpg::WarpGroupDotScaledOp>(dotOp))
      d.setIsAsync(true);

    b.setInsertionPointAfter(dotOp);
    auto waitInLoop = ttpg::WarpGroupDotWaitOp::create(
        b, dotOp->getLoc(), ValueRange{dotOut}, /*pendings=*/1,
        /*warpGroupLocal=*/true);
    if (auto attr = dotOp->getAttr("async_task_id"))
      waitInLoop->setAttr("async_task_id", attr);
    yieldOp->setOperand(accIterIdx, waitInLoop.getResult(0));

    // Rewrite each ArriveBarrierOp inside the loop to release prevIdx
    // predicated by hasPrev.
    for (auto arr : arriveOps) {
      auto oldIdxOp = cast<ttg::MemDescIndexOp>(arr.getAlloc().getDefiningOp());
      b.setInsertionPoint(arr);
      auto prevView =
          ttg::MemDescIndexOp::create(b, arr.getLoc(), arr.getAlloc().getType(),
                                      oldIdxOp.getSrc(), prevIdxArg);
      auto newArr = ttpg::ArriveBarrierOp::create(b, arr.getLoc(), prevView,
                                                  arr.getCount(), hasPrevArg);
      if (auto attr = arr->getAttr("async_task_id")) {
        prevView->setAttr("async_task_id", attr);
        newArr->setAttr("async_task_id", attr);
      }
      if (auto attr = arr->getAttr("ppu.cluster_arrive"))
        newArr->setAttr("ppu.cluster_arrive", attr);
      arr.erase();
      if (oldIdxOp->use_empty())
        oldIdxOp.erase();
    }

    // Yield (commonIdx, cTrue) for (prevIdx, hasPrev).
    yieldOp->insertOperands(yieldOp.getNumOperands(), {commonIdx, cTrue});

    // After the loop: wait pendings=0 on final acc, then release final prevIdx.
    b.setInsertionPointAfter(newForOp);
    Value loopAccRes = newForOp.getResult(accIterIdx);
    auto finalWait = ttpg::WarpGroupDotWaitOp::create(
        b, loc, ValueRange{loopAccRes}, /*pendings=*/0,
        /*warpGroupLocal=*/true);
    if (auto attr = dotOp->getAttr("async_task_id"))
      finalWait->setAttr("async_task_id", attr);
    loopAccRes.replaceAllUsesExcept(finalWait.getResult(0), finalWait);

    Value lastPrevIdx = newForOp.getResult(prevIdxPos);
    Value lastHasPrev = newForOp.getResult(hasPrevPos);
    for (const auto &info : releaseInfos) {
      auto lastView = ttg::MemDescIndexOp::create(b, info.loc, info.viewType,
                                                  info.alloc, lastPrevIdx);
      auto lastArr = ttpg::ArriveBarrierOp::create(b, info.loc, lastView,
                                                   info.count, lastHasPrev);
      if (info.taskIdAttr) {
        lastView->setAttr("async_task_id", info.taskIdAttr);
        lastArr->setAttr("async_task_id", info.taskIdAttr);
      }
      if (info.clusterArriveAttr)
        lastArr->setAttr("ppu.cluster_arrive", info.clusterArriveAttr);
    }
  }
}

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
    int numCTAs = mlir::triton::gpu::TritonGPUDialect::getNumCTAs(moduleOp);
    if (numCTAs < 1 || (numCTAs & (numCTAs - 1)) != 0)
      return;

    SmallVector<scf::ForOp> loops;
    funcOp->walk([&](scf::ForOp forOp) {
      if (forOp->hasAttr(mlir::triton::kWarpSpecializeAttrName) &&
          triton::getNumStagesOrDefault(forOp, numStages) > 1)
        loops.push_back(forOp);
    });
    if (loops.empty())
      return;

    bool hasScaledDot =
        funcOp
            ->walk([&](Operation *op) {
              if (isa<triton::ppu_gpu::WarpGroupDotScaledOp>(op))
                return WalkResult::interrupt();
              return WalkResult::advance();
            })
            .wasInterrupted();

    for (scf::ForOp loop : loops) {
      if (!hasScaledDot) {
        bool hasRegularLoad =
            loop->walk([&](triton::LoadOp) { return WalkResult::interrupt(); })
                .wasInterrupted();
        if (hasRegularLoad)
          return;
      } else {
        // For scaled dots, allow consumer-side scale LoadOps in the K-loop,
        // but bail out if a regular LoadOp feeds A or B operands.
        bool hasABRegularLoad = false;
        BackwardSliceOptions sliceOpt;
        sliceOpt.omitBlockArguments = true;
        sliceOpt.inclusive = true;
        loop->walk([&](triton::ppu_gpu::WarpGroupDotScaledOp dotOp) {
          SetVector<Operation *> slice;
          (void)getBackwardSlice(dotOp.getA(), &slice, sliceOpt);
          (void)getBackwardSlice(dotOp.getB(), &slice, sliceOpt);
          for (Operation *dep : slice) {
            if (isa<triton::LoadOp>(dep) && loop->isAncestor(dep))
              hasABRegularLoad = true;
          }
        });
        if (hasABRegularLoad)
          return;
      }
    }

    int numWarps = mlir::triton::gpu::lookupNumWarps(funcOp);
    if (numWarps != 4)
      return;

    // FIXME: skip warpspec if there is else block. Need to improve
    // CodePartitioning to correctly handle channels in else block.
    bool hasElse = false;
    funcOp->walk([&](scf::IfOp ifOp) {
      if (ifOp.elseBlock())
        hasElse = true;
    });
    if (hasElse)
      return;

    OpBuilder builder(funcOp);
    unsigned numWarpGroups = 3;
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
    pipelineConsumerWGMMA(funcOp, numStages);
    if (numCTAs > 1) {
      funcOp.walk([&](triton::ReturnOp retOp) {
        OpBuilder b(retOp);
        mlir::triton::ppu_gpu::ClusterBarrierOp::create(b, retOp.getLoc());
      });
    }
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
