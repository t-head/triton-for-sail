#ifndef TRITON_PPU_SHARED_READER_PLAN_H
#define TRITON_PPU_SHARED_READER_PLAN_H

#include "mlir/IR/Types.h"
#include <cstdint>
#include <optional>

namespace mlir::triton::ppu {

// Type-only analysis. No device compilation, instruction emission or IR edits.
struct SharedReaderInfo {
  unsigned alignment;
  unsigned packets;
  unsigned actions;
  bool routed;
  bool enabled;
  unsigned regions = 0;
  unsigned envelope = 0;
};

std::optional<SharedReaderInfo>
inspectSharedReaderPlan(Type source, Type target, uint64_t affineMaskBytes,
                        int32_t readerPlan, bool includeFootprint = false);

} // namespace mlir::triton::ppu
#endif
