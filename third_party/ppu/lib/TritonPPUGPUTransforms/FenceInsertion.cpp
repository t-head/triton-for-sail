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
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/SetVector.h"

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

namespace {

bool strictlyDominatesBlock(Operation *op, Block *block) {
  for (Operation *anc = block->getParentOp(); anc != nullptr;
       anc = anc->getParentOp()) {
    if (anc->getBlock() == op->getBlock())
      return op->isBeforeInBlock(anc);
  }
  return false;
}

bool strictlyPrecedesInExecution(Operation *depOp, Operation *fenceOp) {
  Block *fenceBlock = fenceOp->getBlock();
  for (Operation *cur = depOp; cur != nullptr; cur = cur->getParentOp()) {
    if (cur->getBlock() == fenceBlock)
      return cur->isBeforeInBlock(fenceOp);
  }
  return strictlyDominatesBlock(depOp, fenceBlock);
}

bool isKnownSafeMemDescConsumer(Operation *op) {
  return isa<DotOpInterface, ttg::LocalLoadOp, ttg::LocalDeallocOp,
             ttg::AsyncCopyGlobalToLocalOp, AsyncTMACopyGlobalToLocalOp,
             AsyncTMAGatherOp, AsyncAIUCopyGlobalToLocalOp, FenceAsyncSharedOp,
             triton::ReturnOp>(op);
}

bool isKnownNoGenericSharedWrite(Operation *op) {
  if (isKnownSafeMemDescConsumer(op) || isa<WarpGroupDotWaitOp>(op))
    return true;
  if (auto alloc = dyn_cast<ttg::LocalAllocOp>(op))
    return !alloc.getSrc();
  return op->getNumRegions() == 0 && isMemoryEffectFree(op);
}

bool mayWriteSharedMemory(Operation *op) {
  return op
      ->walk([](Operation *nested) {
        if (nested->getNumRegions() == 0) {
          if (!isKnownNoGenericSharedWrite(nested))
            return WalkResult::interrupt();
          return WalkResult::advance();
        }
        if (!nested->hasTrait<OpTrait::HasRecursiveMemoryEffects>() &&
            !isMemoryEffectFree(nested) &&
            !isa<ttg::WarpSpecializeOp, ttg::WarpSpecializePartitionsOp,
                 ttg::MaskOp>(nested))
          return WalkResult::interrupt();
        return WalkResult::advance();
      })
      .wasInterrupted();
}

FenceAsyncSharedOp findCoveringFence(Operation *anchorOp,
                                     ArrayRef<Operation *> copyOps,
                                     bool needCluster, bool hasOpaqueOrigin) {
  for (Operation *cur = anchorOp->getPrevNode(); cur != nullptr;
       cur = cur->getPrevNode()) {
    if (auto fence = dyn_cast<FenceAsyncSharedOp>(cur)) {
      if (needCluster && !fence.getBCluster())
        continue;
      if (llvm::all_of(copyOps, [&](Operation *depOp) {
            return strictlyPrecedesInExecution(depOp, fence);
          }))
        return fence;
      continue;
    }
    if (hasOpaqueOrigin && mayWriteSharedMemory(cur))
      return nullptr;
  }
  return nullptr;
}

// Transitively collect all generic-proxy writes (and conservative unknown
// side-effecting consumers) reachable from a memdesc value.
void collectMemDescWrites(Value root, DenseSet<Value> &visitedWrites,
                          llvm::SetVector<Operation *> &result,
                          bool &hasOpaqueOrigin) {
  SmallVector<Value> worklist;
  auto enqueue = [&](Value v) {
    if (isa<ttg::MemDescType>(v.getType()) && visitedWrites.insert(v).second)
      worklist.push_back(v);
  };
  enqueue(root);

  while (!worklist.empty()) {
    Value val = worklist.pop_back_val();
    for (OpOperand &use : val.getUses()) {
      Operation *user = use.getOwner();
      if (isa<ttg::LocalStoreOp>(user)) {
        result.insert(user);
        continue;
      }
      if (user->hasTrait<OpTrait::MemDescViewTrait>() ||
          isa<arith::SelectOp>(user)) {
        for (Value res : user->getResults())
          enqueue(res);
        continue;
      }
      if (auto waitOp = dyn_cast<WarpGroupDotWaitOp>(user)) {
        enqueue(waitOp.getResult(use.getOperandNumber()));
        continue;
      }
      if (auto branch = dyn_cast<BranchOpInterface>(user)) {
        for (auto [succIdx, succ] : llvm::enumerate(branch->getSuccessors())) {
          SuccessorOperands succOps = branch.getSuccessorOperands(succIdx);
          unsigned produced = succOps.getProducedOperandCount();
          for (auto [opIdx, opnd] :
               llvm::enumerate(succOps.getForwardedOperands())) {
            if (opnd == val)
              enqueue(succ->getArgument(produced + opIdx));
          }
        }
        if (!isMemoryEffectFree(user)) {
          hasOpaqueOrigin = true;
          result.insert(user);
        }
        continue;
      }
      if (auto forOp = dyn_cast<scf::ForOp>(user)) {
        if (use.getOperandNumber() >= forOp.getNumControlOperands()) {
          unsigned idx = use.getOperandNumber() - forOp.getNumControlOperands();
          enqueue(forOp.getRegionIterArg(idx));
          enqueue(forOp.getResult(idx));
        } else {
          hasOpaqueOrigin = true;
          result.insert(user);
        }
        continue;
      }
      if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
        unsigned idx = use.getOperandNumber();
        Operation *parent = yieldOp->getParentOp();
        if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
          enqueue(forOp.getRegionIterArg(idx));
          enqueue(forOp.getResult(idx));
        } else if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
          enqueue(ifOp.getResult(idx));
        } else {
          if (parent) {
            for (Value res : parent->getResults())
              enqueue(res);
          }
          hasOpaqueOrigin = true;
          result.insert(parent);
        }
        continue;
      }
      if (auto wsOp = dyn_cast<ttg::WarpSpecializePartitionsOp>(user)) {
        unsigned idx = use.getOperandNumber();
        for (Region &region : wsOp.getPartitionRegions()) {
          if (idx < region.getNumArguments())
            enqueue(region.getArgument(idx));
        }
        continue;
      }
      if (isa<ttg::WarpYieldOp>(user)) {
        if (auto wsOp = dyn_cast<ttg::WarpSpecializeOp>(user->getParentOp()))
          enqueue(wsOp.getResult(use.getOperandNumber()));
        else {
          hasOpaqueOrigin = true;
          result.insert(user->getParentOp());
        }
        continue;
      }
      for (Value res : user->getResults())
        enqueue(res);
      if (isKnownSafeMemDescConsumer(user))
        continue;
      hasOpaqueOrigin = true;
      result.insert(user);
    }
  }
}

} // namespace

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
      DenseSet<Value> visitedOrigins;
      DenseSet<Value> visitedWrites;
      llvm::SetVector<Operation *> copyOps;
      bool hasOpaqueOrigin = false;
      findCopyRegToSharedOps(dotOp.getA(), visitedOrigins, visitedWrites,
                             copyOps, hasOpaqueOrigin);
      findCopyRegToSharedOps(dotOp.getB(), visitedOrigins, visitedWrites,
                             copyOps, hasOpaqueOrigin);
      if (copyOps.empty())
        return WalkResult::advance();

      // If all dependencies are outside enclosing loops (and an opaque alias
      // cannot collide with an in-loop generic shared-memory write), hoist the
      // fence point out of those loops.
      Operation *anchorOp = dotOp;
      while (auto loopOp = anchorOp->getParentOfType<LoopLikeOpInterface>()) {
        if (llvm::any_of(copyOps,
                         [&](Operation *op) { return loopOp->isAncestor(op); }))
          break;
        if (hasOpaqueOrigin && mayWriteSharedMemory(loopOp))
          break;
        anchorOp = loopOp;
      }

      constexpr bool bCluster = false;
      if (auto prevFence =
              dyn_cast_or_null<FenceAsyncSharedOp>(anchorOp->getPrevNode())) {
        if (prevFence.getBCluster() || !bCluster)
          return WalkResult::advance();
      }

      if (findCoveringFence(anchorOp, copyOps.getArrayRef(),
                            /*needCluster=*/bCluster, hasOpaqueOrigin))
        return WalkResult::advance();

      OpBuilder builder(anchorOp);
      FenceAsyncSharedOp::create(builder, dotOp.getLoc(), bCluster);
      return WalkResult::advance();
    });
  }

private:
  void findCopyRegToSharedOps(Value operand, DenseSet<Value> &visitedOrigins,
                              DenseSet<Value> &visitedWrites,
                              llvm::SetVector<Operation *> &result,
                              bool &hasOpaqueOrigin) {
    if (!isa<ttg::MemDescType>(operand.getType()) ||
        !visitedOrigins.insert(operand).second)
      return;

    if (Operation *op = operand.getDefiningOp()) {
      if (auto localAlloc = dyn_cast<ttg::LocalAllocOp>(op)) {
        if (localAlloc.getSrc())
          result.insert(op);
        collectMemDescWrites(localAlloc.getResult(), visitedWrites, result,
                             hasOpaqueOrigin);
        return;
      }
      if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        unsigned resIdx = cast<OpResult>(operand).getResultNumber();
        auto thenYield =
            dyn_cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
        auto elseYield =
            ifOp.elseBlock()
                ? dyn_cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator())
                : nullptr;
        if (thenYield && elseYield) {
          findCopyRegToSharedOps(thenYield.getOperand(resIdx), visitedOrigins,
                                 visitedWrites, result, hasOpaqueOrigin);
          findCopyRegToSharedOps(elseYield.getOperand(resIdx), visitedOrigins,
                                 visitedWrites, result, hasOpaqueOrigin);
        } else {
          hasOpaqueOrigin = true;
          result.insert(op);
        }
        collectMemDescWrites(operand, visitedWrites, result, hasOpaqueOrigin);
        return;
      }
      if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        unsigned resIdx = cast<OpResult>(operand).getResultNumber();
        findCopyRegToSharedOps(forOp.getInitArgs()[resIdx], visitedOrigins,
                               visitedWrites, result, hasOpaqueOrigin);
        findCopyRegToSharedOps(
            forOp.getBody()->getTerminator()->getOperand(resIdx),
            visitedOrigins, visitedWrites, result, hasOpaqueOrigin);
        collectMemDescWrites(operand, visitedWrites, result, hasOpaqueOrigin);
        return;
      }
      if (op->hasTrait<OpTrait::MemDescViewTrait>() ||
          isa<arith::SelectOp>(op)) {
        for (Value v : op->getOperands())
          findCopyRegToSharedOps(v, visitedOrigins, visitedWrites, result,
                                 hasOpaqueOrigin);
        collectMemDescWrites(operand, visitedWrites, result, hasOpaqueOrigin);
        return;
      }
      if (auto wsOp = dyn_cast<ttg::WarpSpecializeOp>(op)) {
        unsigned resIdx = cast<OpResult>(operand).getResultNumber();
        bool foundYield = false;
        for (Block &block : wsOp.getDefaultRegion()) {
          if (block.empty())
            continue;
          if (auto yieldOp =
                  dyn_cast<ttg::WarpYieldOp>(block.getTerminator())) {
            foundYield = true;
            findCopyRegToSharedOps(yieldOp.getOperand(resIdx), visitedOrigins,
                                   visitedWrites, result, hasOpaqueOrigin);
          }
        }
        if (!foundYield) {
          hasOpaqueOrigin = true;
          result.insert(op);
        }
        collectMemDescWrites(operand, visitedWrites, result, hasOpaqueOrigin);
        return;
      }
      if (auto waitOp = dyn_cast<WarpGroupDotWaitOp>(op)) {
        unsigned resIdx = cast<OpResult>(operand).getResultNumber();
        findCopyRegToSharedOps(waitOp.getOperand(resIdx), visitedOrigins,
                               visitedWrites, result, hasOpaqueOrigin);
        collectMemDescWrites(operand, visitedWrites, result, hasOpaqueOrigin);
        return;
      }
      hasOpaqueOrigin = true;
      for (Value v : op->getOperands())
        findCopyRegToSharedOps(v, visitedOrigins, visitedWrites, result,
                               hasOpaqueOrigin);
      result.insert(op);
      collectMemDescWrites(operand, visitedWrites, result, hasOpaqueOrigin);
      return;
    }

    // BlockArgument
    BlockArgument arg = cast<BlockArgument>(operand);
    unsigned argNum = arg.getArgNumber();
    Operation *argOwner = arg.getOwner()->getParentOp();
    if (auto forOp = dyn_cast<scf::ForOp>(argOwner)) {
      if (argNum >= 1) {
        --argNum;
        findCopyRegToSharedOps(forOp.getInitArgs()[argNum], visitedOrigins,
                               visitedWrites, result, hasOpaqueOrigin);
        findCopyRegToSharedOps(
            forOp.getBody()->getTerminator()->getOperand(argNum),
            visitedOrigins, visitedWrites, result, hasOpaqueOrigin);
      } else {
        hasOpaqueOrigin = true;
        result.insert(argOwner);
      }
      collectMemDescWrites(operand, visitedWrites, result, hasOpaqueOrigin);
      return;
    }
    // Only partition entry arguments correspond to explicit captures.
    // A CFG join can have different operands and more arguments.
    if (auto wsOp = dyn_cast<ttg::WarpSpecializePartitionsOp>(argOwner);
        wsOp && arg.getOwner()->isEntryBlock()) {
      findCopyRegToSharedOps(wsOp.getExplicitCaptures()[argNum], visitedOrigins,
                             visitedWrites, result, hasOpaqueOrigin);
      collectMemDescWrites(operand, visitedWrites, result, hasOpaqueOrigin);
      return;
    }
    hasOpaqueOrigin = true;
    collectMemDescWrites(operand, visitedWrites, result, hasOpaqueOrigin);
    result.insert(argOwner);
  }
};

} // namespace ppu_gpu
} // namespace triton
} // namespace mlir
