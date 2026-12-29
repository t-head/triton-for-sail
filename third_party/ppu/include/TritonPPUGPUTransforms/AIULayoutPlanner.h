#ifndef TRITON_PPU_AIU_LAYOUT_PLANNER_H
#define TRITON_PPU_AIU_LAYOUT_PLANNER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>

namespace mlir {
class MLIRContext;
class Operation;

namespace triton::ppu {

// Layout IDs are local to one enumeration. Multiple writer schedules can
// implement a single physical mapping. No schedule is attached to the reader.
struct AIUWriterCandidate {
  unsigned code;
  unsigned layoutID;
  unsigned activeWarps;
  unsigned copyRounds;
  unsigned interleavedBits;
  bool isDefault;
};

llvm::SmallVector<AIUWriterCandidate>
enumerateAIUWriters(MLIRContext *ctx, unsigned numWarps,
                    llvm::ArrayRef<int64_t> shape, unsigned bits,
                    llvm::ArrayRef<int32_t> order);

struct RankedAIUWriter {
  AIUWriterCandidate writer;
  uint64_t writeCost;
  uint64_t readCost;
};

// Returns an empty list when the consumer or the baseline cannot be
// modelled. The pass and the inspection API use this same ordering.
llvm::SmallVector<RankedAIUWriter> rankAIUWriters(Operation *load,
                                                  int32_t readerPlan);
} // namespace triton::ppu
} // namespace mlir

#endif
