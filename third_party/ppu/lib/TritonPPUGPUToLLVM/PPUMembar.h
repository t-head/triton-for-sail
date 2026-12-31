#ifndef TRITON_THIRD_PARTY_PPU_LIB_TRITONPPUGPUTOLLVM_PPUMEMBAR_H_
#define TRITON_THIRD_PARTY_PPU_LIB_TRITONPPUGPUTOLLVM_PPUMEMBAR_H_

#include "triton/Analysis/Function.h"
#include "triton/Analysis/Membar/SmemModel.h"
#include <set>
#include <utility>

namespace mlir::triton::ppu {

struct BlockInfo {
  std::set<membar::SMemAccess> accesses;
  membar::ThreadEffects threads;

  void join(const BlockInfo &other) {
    accesses.insert(other.accesses.begin(), other.accesses.end());
    threads.merge(other.threads);
  }

  template <typename Effects>
  bool isIntersected(const Effects &other, const MembarFilterFn &filter,
                     Allocation &allocation) const {
    for (const auto &a : accesses)
      for (const auto &b : other.accesses)
        if (a.conflict(b, filter, allocation) == membar::Conflict::Always)
          return true;
    return false;
  }
  bool operator==(const BlockInfo &) const = default;
};

struct MembarInfo {
  BlockInfo pending;
  BlockInfo entryBlockInfo;
  bool allPathsFromEntrySynced = false;

  MembarInfo &join(const MembarInfo &other) {
    pending.join(other.pending);
    entryBlockInfo.join(other.entryBlockInfo);
    allPathsFromEntrySynced &= other.allPathsFromEntrySynced;
    return *this;
  }

  void sync() {
    pending = {};
    allPathsFromEntrySynced = true;
  }

  void applyCallSummary(const MembarInfo &callee) {
    if (!allPathsFromEntrySynced)
      entryBlockInfo.join(callee.entryBlockInfo);
    if (callee.allPathsFromEntrySynced)
      sync();
    pending.join(callee.pending);
  }

  bool operator==(const MembarInfo &) const = default;
};

class MembarAnalysis : public triton::PostOrderFunctionAnalysis<MembarInfo> {
public:
  MembarAnalysis(Allocation &allocation, MembarFilterFn filter,
                 triton::BufferRegionAnalysis &regions)
      : allocation(allocation), regions(regions), filter(std::move(filter)),
        shared(allocation, regions,
               triton::membar::SMemModel::Mode::AllEffects) {}

private:
  void updateSuccessor(Operation *terminator, Block *successor,
                       MembarInfo *membarInfo) override;

  void updateExitState(MembarInfo *membarInfo) override;

  void update(Operation *operation, MembarInfo *membarInfo, FuncMapT *funcMap,
              OpBuilder *builder) override;

  Allocation &allocation;
  BufferRegionAnalysis &regions;
  MembarFilterFn filter;
  triton::membar::SMemModel shared;
};

class ModuleMembarAnalysis {
public:
  ModuleMembarAnalysis(ModuleAllocation &moduleAllocation,
                       MembarFilterFn filter = nullptr)
      : moduleAllocation(moduleAllocation), filter(std::move(filter)) {}

  void run() {
    auto solver = createDataFlowSolver();
    auto *regions = solver->load<triton::BufferRegionAnalysis>(
        triton::BufferRegionAnalysis::Mode::AllMemory, &moduleAllocation);
    if (failed(solver->initializeAndRun(moduleAllocation.getModuleOp())))
      llvm::report_fatal_error("failed to analyze allocated buffer regions");
    run(*regions);
  }

  void run(triton::BufferRegionAnalysis &regions) {
    MembarAnalysis::runModule(
        moduleAllocation.getModuleOp(), [&](FunctionOpInterface function) {
          auto &allocation = *moduleAllocation.getFuncData(function);
          return MembarAnalysis(allocation, filter, regions);
        });
  }

private:
  ModuleAllocation &moduleAllocation;
  MembarFilterFn filter;
};

} // namespace mlir::triton::ppu

#endif // TRITON_THIRD_PARTY_PPU_LIB_TRITONPPUGPUTOLLVM_PPUMEMBAR_H_
