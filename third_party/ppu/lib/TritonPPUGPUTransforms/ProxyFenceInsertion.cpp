#include "TritonPPUGPUTransforms/Passes.h"
#include "third_party/ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/CallGraph.h"
#include "triton/Analysis/Membar/AsyncFenceModel.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Membar/Solver.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include <array>

namespace mlir {
#define GEN_PASS_DEF_TRITONPPUGPUPROXYFENCEINSERTION
#include "TritonPPUGPUTransforms/Passes.h.inc"
} // namespace mlir

namespace mlir::triton::ppu_gpu {

struct ProxyFenceInsertionPass
    : public ::mlir::impl::TritonPPUGPUProxyFenceInsertionBase<
          ProxyFenceInsertionPass> {
  using ::mlir::impl::TritonPPUGPUProxyFenceInsertionBase<
      ProxyFenceInsertionPass>::TritonPPUGPUProxyFenceInsertionBase;

  void runOnOperation() override {
    if (computeCapability < 90)
      return;

    ModuleOp module = getOperation();
    if (!module
             .walk([](Operation *op) {
               return hasSharedAccess(op, gpu::SharedKind::Async)
                          ? WalkResult::interrupt()
                          : WalkResult::advance();
             })
             .wasInterrupted())
      return;

    auto solver = createDataFlowSolver();
    auto *regions = solver->load<BufferRegionAnalysis>();
    if (failed(solver->initializeAndRun(module)))
      return signalPassFailure();

    membar::AsyncFenceModel model(*regions);
    membar::MembarCFGBuilder builder(model, module);
    const std::array actions{membar::SyncKind::ClusterProxyFence,
                             membar::SyncKind::CTAProxyFence};
    CallGraph<int> calls(module);
    for (auto function : calls.getRoots()) {
      auto cfg =
          builder.build(function.getFunctionBody(), /*expandWarpRoles=*/true);
      auto required = model.discoverDemands(cfg);
      auto cut = membar::solveMembarCut(cfg, required, actions);
      if (!cut) {
        function.emitError("synchronization demand has no legal cut");
        return signalPassFailure();
      }
      for (unsigned id : cut->sites.set_bits()) {
        const auto &node = cfg.nodes[id / actions.size()];
        Operation *before = node.op;
        membar::SyncKind action = actions[id % actions.size()];
        OpBuilder opBuilder(before);
        FenceAsyncSharedOp::create(opBuilder, before->getLoc(),
                                   action ==
                                       membar::SyncKind::ClusterProxyFence);
      }
    }
  }
};

} // namespace mlir::triton::ppu_gpu
