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

#include "TritonPPUGPUTransforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/Support/Debug.h"

//===----------------------------------------------------------------------===//
//
// This pass works after all other passes, inserting fences to ensure that
// memory operations are properly ordered across generic and async proxy.
//
//===----------------------------------------------------------------------===//

namespace ttg = mlir::triton::gpu;

namespace mlir {
#define GEN_PASS_DEF_TRITONPPUGPUFENCEINSERTION
#include "TritonPPUGPUTransforms/Passes.h.inc"
} // namespace mlir

namespace mlir {
namespace triton {
namespace ppu_gpu {

// Unroll single-dot async WarpGroupDotScaledOp K-loops by 2 so that PPU0017
// scale VGPRs can ping-pong across two disjoint register sets (required for
// race-free hardware overlap with `llvm.wgmma.pipeline` and wait_group(1)).
static void unrollAsyncScaledWGMMALoops(ModuleOp mod) {
  SmallVector<scf::ForOp> candidates;
  mod.walk([&](scf::ForOp forOp) {
    // Only unroll inside warp-specialized consumer partitions (which have
    // dedicated setmaxnreg headroom for 2-buffer scale VGPR ping-pong).
    if (!forOp->getParentOfType<ttg::WarpSpecializePartitionsOp>())
      return;
    // Only consider innermost loops with no nested scf.for.
    bool hasNestedFor = false;
    forOp.getBody()->walk([&](scf::ForOp nested) { hasNestedFor = true; });
    if (hasNestedFor)
      return;
    int scaledAsyncDots = 0;
    int wait1Count = 0;
    int wait0Count = 0;
    bool exceedsRegBudget = false;
    for (Operation &op : *forOp.getBody()) {
      if (auto dot = dyn_cast<WarpGroupDotScaledOp>(&op)) {
        if (dot.getIsAsync()) {
          scaledAsyncDots++;
          auto dTy = cast<RankedTensorType>(dot.getD().getType());
          if (ttg::getTotalElemsPerThread(dTy) > 128)
            exceedsRegBudget = true;
          // ppu-llc wgmma-interleave-pipeline reliably tracks scale VGPR
          // lifetimes when each warpgroup issues a single M-tile x N-tile
          // WGMMA sequence per step (numRepM == 1 && numRepN == 1).
          if (auto mma = dyn_cast<ttg::PPUMmaEncodingAttr>(dTy.getEncoding())) {
            auto shapePerCTA = ttg::getShapePerCTA(dTy);
            auto instrShape = mma.getInstrShape();
            auto warpsPerCTA = mma.getWarpsPerCTA();
            int64_t mmaM = instrShape[0] * warpsPerCTA[0];
            int64_t mmaN = instrShape[1] * warpsPerCTA[1];
            if (shapePerCTA[0] != mmaM || shapePerCTA[1] != mmaN)
              exceedsRegBudget = true;
          }
        }
      } else if (auto w = dyn_cast<WarpGroupDotWaitOp>(&op)) {
        if (w.getPendings() == 1)
          wait1Count++;
        else if (w.getPendings() == 0)
          wait0Count++;
      }
    }
    if (scaledAsyncDots == 1 && wait1Count >= 1 && wait0Count == 0 &&
        !exceedsRegBudget) {
      candidates.push_back(forOp);
    }
  });
  for (scf::ForOp forOp : candidates) {
    (void)mlir::loopUnrollByFactor(forOp, /*unrollFactor=*/2);
  }
}

struct FenceInsertionPass
    : public ::mlir::impl::TritonPPUGPUFenceInsertionBase<FenceInsertionPass> {

public:
  using ::mlir::impl::TritonPPUGPUFenceInsertionBase<
      FenceInsertionPass>::TritonPPUGPUFenceInsertionBase;
  // TODO: support more general patterns to insert fences. eg. any op(generic)
  // to shared in use-def chain which refers by async proxy. We have generic(
  // convertlayout with sts/stmatix) + fence + async(wgmma) up to now
  void runOnOperation() override {
    // Only insert fences for compute capability 9.0
    if (computeCapability < 90)
      return;
    ModuleOp mod = getOperation();
    mod.walk([&](DotOpInterface dotOp) {
      Value a = dotOp.getA();
      Value b = dotOp.getB();
      SmallVector<Operation *> copyRegToSharedOpsA = findCopyRegToSharedOps(a);
      SmallVector<Operation *> copyRegToSharedOpsB = findCopyRegToSharedOps(b);
      if (copyRegToSharedOpsA.empty() && copyRegToSharedOpsB.empty())
        return WalkResult::advance();

      OpBuilder builder(dotOp);
      auto fence = FenceAsyncSharedOp::create(builder, dotOp.getLoc(),
                                              /*bCluster=*/false);
      // If there is all the dependencies are outside of the loop try to hoist
      // the fence.
      while (auto loopOp = fence->getParentOfType<LoopLikeOpInterface>()) {
        if (!copyRegToSharedOpsA.empty() &&
            llvm::any_of(copyRegToSharedOpsA,
                         [&](Operation *op) { return loopOp->isAncestor(op); }))
          break;
        if (!copyRegToSharedOpsB.empty() &&
            llvm::any_of(copyRegToSharedOpsB,
                         [&](Operation *op) { return loopOp->isAncestor(op); }))
          break;
        loopOp.moveOutOfLoop(fence);
      }

      // If the previous op is already a fence, this one isn't needed.
      if (auto lastFence =
              dyn_cast_or_null<FenceAsyncSharedOp>(fence->getPrevNode())) {
        if (lastFence.getBCluster() == fence.getBCluster())
          fence.erase();
      }

      return WalkResult::advance();
    });
    unrollAsyncScaledWGMMALoops(mod);
  }

private:
  // Return true if the operand depends on a copy from register to shared.
  SmallVector<Operation *> findCopyRegToSharedOps(Value operand) {
    DenseSet<Value> visited;
    llvm::SetVector<Operation *> result;
    findCopyRegToSharedOps(operand, visited, result);
    return result.takeVector();
  }

  void findCopyRegToSharedOps(Value operand, DenseSet<Value> &visited,
                              llvm::SetVector<Operation *> &result) {
    // If the value has already been visited we can safely return false as we
    // would early return when true.
    if (visited.count(operand))
      return;
    visited.insert(operand);
    if (!isa<triton::gpu::MemDescType>(operand.getType()))
      return;

    auto op = operand.getDefiningOp();
    if (op) {
      // reach an alloc copying from register, we need a fence.
      if (auto localAlloc = dyn_cast<ttg::LocalAllocOp>(op)) {
        if (localAlloc.getSrc()) {
          result.insert(op);
        }
        // Check if there are local_store ops that write to that buffer.
        for (auto user : localAlloc.getResult().getUsers()) {
          while (user->hasOneUse() &&
                 user->hasTrait<OpTrait::MemDescViewTrait>()) {
            user = *user->getUsers().begin();
          }
          if (isa<ttg::LocalStoreOp>(user)) {
            result.insert(user);
            return;
          }
        }
      }
      // if it is not an alloc, iterate over the operands.
      for (auto v : op->getOperands()) {
        findCopyRegToSharedOps(v, visited, result);
      }
      return;
    }

    // reach BlockArgument
    BlockArgument arg = cast<BlockArgument>(operand);
    unsigned argNum = arg.getArgNumber();
    Operation *argOwner = arg.getOwner()->getParentOp();
    // look through ForOp iter argument
    if (auto forOp = dyn_cast<scf::ForOp>(argOwner)) {
      assert(argNum != 0 && "induction var cannot be memdesc type");
      --argNum;
      // prologue
      findCopyRegToSharedOps(forOp.getInitArgs()[argNum], visited, result);
      // yield
      auto yieldOp = forOp.getBody()->getTerminator();
      Value v = yieldOp->getOperand(argNum);
      findCopyRegToSharedOps(v, visited, result);
      return;
    }

    // look through `ttg.warp_specialize`.
    if (auto wsOp = dyn_cast<ttg::WarpSpecializePartitionsOp>(argOwner)) {
      findCopyRegToSharedOps(wsOp.getExplicitCaptures()[argNum], visited,
                             result);
      return;
    }

    // Conservatively return true for other ops
    result.insert(argOwner);
  }
};

} // namespace ppu_gpu
} // namespace triton
} // namespace mlir
