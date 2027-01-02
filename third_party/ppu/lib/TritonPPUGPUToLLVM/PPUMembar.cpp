#include "PPUMembar.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/CallInterfaces.h"

namespace mlir::triton::ppu {

template <typename Transform>
static void transformAccesses(MembarInfo &info, Transform transform) {
  for (auto *block : {&info.pending, &info.entryBlockInfo}) {
    decltype(block->accesses) transformed;
    for (auto access : block->accesses) {
      transform(access);
      transformed.insert(access);
    }
    block->accesses = std::move(transformed);
  }
}

static void invalidateIterationInfo(MembarInfo &info) {
  transformAccesses(info,
                    [](membar::SMemAccess &access) { access.relative = {}; });
}

static void insertBarrier(Operation *op, OpBuilder &builder, MembarInfo &info) {
  builder.setInsertionPoint(op);
  triton::gpu::BarrierOp::create(builder, op->getLoc(),
                                 triton::gpu::AddrSpace::Local);
  info.sync();
}

void MembarAnalysis::updateSuccessor(Operation *terminator, Block *successor,
                                     MembarInfo *membarInfo) {
  if (shared.getBufferIndexAnalysis().isBackedgeSuccessor(terminator,
                                                          successor))
    invalidateIterationInfo(*membarInfo);
}

void MembarAnalysis::updateExitState(MembarInfo *membarInfo) {
  invalidateIterationInfo(*membarInfo);
}

void MembarAnalysis::update(Operation *op, MembarInfo *membarInfo,
                            FuncMapT *funcMap, OpBuilder *builder) {
  namespace mb = triton::membar;
  using mb::ThreadEffects;
  auto &pending = membarInfo->pending;
  auto syncIfNeeded = [&](const auto &effects) {
    auto joins = effects.threads.joins;
    if (isa<cf::CondBranchOp, scf::IfOp>(op) &&
        op->getOperand(0).getDefiningOp<triton::gpu::ThreadPredicateOp>())
      joins |= ThreadEffects::Completions | ThreadEffects::BeforeNotify;
    if ((pending.threads.pending & joins) ||
        pending.isIntersected(effects, filter, allocation))
      insertBarrier(op, *builder, *membarInfo);
  };
  if (shared.getBufferIndexAnalysis().entersLoop(op) &&
      (pending.threads.pending & ThreadEffects::GlobalCompletion))
    insertBarrier(op, *builder, *membarInfo);

  if (auto call = dyn_cast<CallOpInterface>(op)) {
    auto callee = cast<FunctionOpInterface>(call.resolveCallable());
    MembarInfo summary = funcMap->at(callee);
    transformAccesses(summary, [&](mb::SMemAccess &access) {
      access.footprint =
          regions.translateToCallsite(access.footprint, call, callee);
    });
    syncIfNeeded(summary.entryBlockInfo);
    membarInfo->applyCallSummary(summary);
    return;
  }

  mb::FixedSync fixed;
  auto data = shared.describe(op, fixed, triton::getMemoryAccesses(op));
  if (op->hasTrait<OpTrait::ReturnLike>() &&
      isa<FunctionOpInterface>(op->getParentOp()))
    data.threads.joins |= ThreadEffects::Completions;
  if (fixed.before == mb::fullBarrier)
    membarInfo->sync();
  syncIfNeeded(data);
  if (!membarInfo->allPathsFromEntrySynced) {
    auto &prefix = membarInfo->entryBlockInfo;
    prefix.accesses.insert(data.accesses.begin(), data.accesses.end());
    prefix.threads.joins |= data.threads.joins;
  }
  if (fixed.inside == mb::fullBarrier)
    membarInfo->sync();
  pending.threads.pending |= data.threads.pending;
  for (const auto &access : data.accesses)
    if (access.exit != mb::SMemAccess::None)
      pending.accesses.insert(access);
  if (fixed.after == mb::fullBarrier)
    membarInfo->sync();
}

} // namespace mlir::triton::ppu
