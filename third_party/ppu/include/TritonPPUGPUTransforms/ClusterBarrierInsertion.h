#ifndef TRITON_PPUGPU_TRANSFORMS_CLUSTERBARRIERINSERTION_H_
#define TRITON_PPUGPU_TRANSFORMS_CLUSTERBARRIERINSERTION_H_

#include "mlir/Support/LogicalResult.h"
#include "triton/Analysis/Allocation.h"

namespace mlir {
namespace triton {
namespace ppu_gpu {

/// Inserts cluster barriers (cluster_barrier) using the provided
/// shared-memory allocation analysis.
void runClusterBarrierInsertion(ModuleAllocation &moduleAllocation,
                                int computeCapability);

/// Inserts the mbarrier-init sequencing ops
/// (fence_mbarrier_init_release_cluster + cluster_barrier(relaxed=true))
/// for cross-CTA mbarriers using the provided allocation analysis.
LogicalResult
runCrossCTAMBarrierInitSyncInsertion(ModuleAllocation &moduleAllocation,
                                     int computeCapability);

} // namespace ppu_gpu
} // namespace triton
} // namespace mlir

#endif // TRITON_PPUGPU_TRANSFORMS_CLUSTERBARRIERINSERTION_H_
