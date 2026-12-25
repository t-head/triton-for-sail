#include "TritonPPUGPUTransforms/Passes.h"
#include "third_party/ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Function.h"
#include "triton/Analysis/MemoryFrontier.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include <cstdint>

namespace mlir {
#define GEN_PASS_DEF_TRITONPPUGPUPROXYFENCEINSERTION
#include "TritonPPUGPUTransforms/Passes.h.inc"
} // namespace mlir

namespace mlir::triton::ppu_gpu {
namespace {

enum : uint8_t { kCTAScope = 1 };

bool isAsyncProxyWrite(Operation *op) {
  return isa<AsyncTMACopyGlobalToLocalOp, AsyncTMAGatherOp>(op);
}

bool isAsyncProxyRead(Operation *op) {
  return isa<WarpGroupDotOp, WarpGroupDotScaledOp, AsyncTMACopyLocalToGlobalOp,
             AsyncTMAScatterOp, AsyncTMAReduceOp>(op);
}

bool isAsyncProxyAccess(Operation *op, Value value) {
  if (auto load = dyn_cast<AsyncTMACopyGlobalToLocalOp>(op))
    return value == load.getResult();
  if (auto gather = dyn_cast<AsyncTMAGatherOp>(op))
    return value == gather.getResult();
  if (auto store = dyn_cast<AsyncTMACopyLocalToGlobalOp>(op))
    return value == store.getSrc();
  if (auto scatter = dyn_cast<AsyncTMAScatterOp>(op))
    return value == scatter.getSrc();
  if (auto reduce = dyn_cast<AsyncTMAReduceOp>(op))
    return value == reduce.getSrc();
  if (auto mma = dyn_cast<WarpGroupDotOp>(op))
    return value == mma.getA() || value == mma.getB();
  if (auto mma = dyn_cast<WarpGroupDotScaledOp>(op))
    return value == mma.getA() || value == mma.getB();
  return false;
}

using BufferAccess = const BufferRegionFootprint *;

struct ProxyBlockInfo {
  using Frontier = ScopedMemoryFrontier<uint8_t>;

  Frontier generic;
  Frontier async;
  uint8_t entryGenericFenced = 0;

  ProxyBlockInfo &join(const ProxyBlockInfo &other) {
    generic.join(other.generic);
    async.join(other.async);
    entryGenericFenced &= other.entryGenericFenced;
    return *this;
  }

  bool operator==(const ProxyBlockInfo &other) const {
    return std::tie(generic, async, entryGenericFenced) ==
           std::tie(other.generic, other.async, other.entryGenericFenced);
  }

  void fenceGeneric() {
    generic.eraseScopes(kCTAScope);
    entryGenericFenced |= kCTAScope;
  }
};

struct ProxyFenceFunctionAnalysis
    : public PostOrderFunctionAnalysis<ProxyBlockInfo> {
  using FuncMapT = PostOrderFunctionAnalysis<ProxyBlockInfo>::FuncMapT;

  explicit ProxyFenceFunctionAnalysis(BufferRegionAnalysis &regions)
      : regions(regions) {}

  void applyEffects(Operation *op, const ProxyBlockInfo &effects,
                    ProxyBlockInfo &state, OpBuilder &builder) {
    if (state.generic.hasHazard(effects.async, kCTAScope)) {
      builder.setInsertionPoint(op);
      FenceAsyncSharedOp::create(builder, op->getLoc(), /*bCluster=*/false);
      state.fenceGeneric();
    }

    state.async.join(effects.async, kCTAScope & ~state.entryGenericFenced);
    if (isa<CallOpInterface>(op) && effects.entryGenericFenced)
      state.fenceGeneric();
    state.generic.join(effects.generic);
  }

  void update(Operation *op, ProxyBlockInfo *state, FuncMapT *funcMap,
              OpBuilder *builder) override {
    if (isa<FenceAsyncSharedOp>(op)) {
      state->fenceGeneric();
      return;
    }

    if (auto call = dyn_cast<CallOpInterface>(op)) {
      auto effects = getCallSummary(
          call, *funcMap,
          [&](ProxyBlockInfo &effects, FunctionOpInterface callee) {
            for (auto *frontier : {&effects.generic, &effects.async})
              frontier->transformAccesses([&](BufferAccess access) {
                return regions.translateToCallsite(access, call, callee);
              });
          });
      if (effects)
        applyEffects(op, *effects, *state, *builder);
      return;
    }

    ProxyBlockInfo effects;
    for (const MemoryAccess &access : getMemoryAccesses(op)) {
      if (!access.isShared() || access.isShared(gpu::SharedKind::Barrier))
        continue;

      bool async = (isAsyncProxyWrite(op) || isAsyncProxyRead(op)) &&
                   isAsyncProxyAccess(op, access.value);
      ProxyBlockInfo::Frontier &frontier =
          async ? effects.async : effects.generic;
      BufferAccess footprint = regions.getFootprint(access.value);
      if (access.isRead)
        frontier.addRead(footprint, kCTAScope);
      if (access.isWrite)
        frontier.addWrite(footprint, kCTAScope);
    }

    if (op->hasAttr("allocation.size")) {
      BufferAccess scratch = regions.getScratchFootprint(op);
      effects.generic.addRead(scratch, kCTAScope);
      effects.generic.addWrite(scratch, kCTAScope);
    }
    applyEffects(op, effects, *state, *builder);
  }

  BufferRegionAnalysis &regions;
};

} // namespace

struct ProxyFenceInsertionPass
    : public ::mlir::impl::TritonPPUGPUProxyFenceInsertionBase<
          ProxyFenceInsertionPass> {
  using ::mlir::impl::TritonPPUGPUProxyFenceInsertionBase<
      ProxyFenceInsertionPass>::TritonPPUGPUProxyFenceInsertionBase;

  void runOnOperation() override {
    if (computeCapability < 90)
      return;

    ModuleOp module = getOperation();
    bool hasAsyncProxyAccess = false;
    module.walk([&](Operation *op) {
      hasAsyncProxyAccess |= isAsyncProxyWrite(op) || isAsyncProxyRead(op);
    });
    if (!hasAsyncProxyAccess)
      return;

    auto solver = createDataFlowSolver();
    auto *regions = solver->load<BufferRegionAnalysis>();
    if (failed(solver->initializeAndRun(module)))
      return signalPassFailure();

    ProxyFenceFunctionAnalysis::runModule(module, [&](FunctionOpInterface) {
      return ProxyFenceFunctionAnalysis(*regions);
    });
  }
};

} // namespace mlir::triton::ppu_gpu
