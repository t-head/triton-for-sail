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

#include "Dialect/TritonPPUGPU/IR/Dialect.h"
#include "TritonPPUGPUTransforms/Passes.h"
#include "TritonPPUGPUTransforms/Utility.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Conversion/MLIRTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/DecomposeScaledBlocked.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/StrUtil.h"
#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

namespace mlir {
namespace triton {
namespace gpu {

namespace {

// M8MMA selection: determine whether to use m8n16k16 (M8MMA) attribute
// Defined before PPUMmaVersionToInstrShape so it can be called internally.
static bool shouldUseM8MMA(const ArrayRef<int64_t> shape, int numWarps,
                           int versionMajor) {
  // Only use M8MMA in majorVersion == 1
  if (versionMajor != 1)
    return false;
  // default to use m16n16k16
  bool useM8MMA = false;
  SmallVector<unsigned> warp(2, 1);
  unsigned M = 16;
  unsigned N = 16;

  do {
    if (warp[0] * warp[1] >= numWarps)
      break;
    if (shape[0] / M / warp[0] >= shape[1] / N / warp[1]) {
      if (warp[0] < shape[0] / M) {
        warp[0] *= 2;
      } else
        warp[1] *= 2;
    } else {
      warp[1] *= 2;
    }
  } while (true);

  // Use M8MMA when shape cannot be fully covered by m16mma tiles
  if ((shape[0] < M * warp[0]) || (shape[1] < N * warp[1])) {
    useM8MMA = true;
  }

  if (mlir::triton::tools::getBoolEnv("FORCE_USE_M16MMA")) {
    useM8MMA = false;
  } else if (mlir::triton::tools::getBoolEnv("FORCE_USE_M8MMA")) {
    useM8MMA = true;
  }

  return useM8MMA;
}

// N8MMA selection: determine whether to use m16n8k* (N8MMA) attribute.
// Mirrors shouldUseM8MMA, but shrinks the N dimension instead of M: when the
// result tensor cannot fill the n16 tiles of every warp, half of each mma is
// wasted, so a narrower instruction keeps the lanes busy.
static bool shouldUseN8MMA(const ArrayRef<int64_t> shape, int numWarps,
                           int versionMajor) {
  // Only use N8MMA in majorVersion == 3 (PPU1.7)
  if (versionMajor != 3)
    return false;
  // default to use m16n16k16
  bool useN8MMA = false;
  auto rank = shape.size();
  unsigned M = 16;
  unsigned N = 16;

  // warpsPerTileMmaV2 assigns every warp to the batch dim for rank 3, so a
  // single warp owns the whole N dimension there.
  SmallVector<unsigned> warp(2, 1);
  if (rank == 2) {
    do {
      if (warp[0] * warp[1] >= numWarps)
        break;
      if (shape[0] / M / warp[0] >= shape[1] / N / warp[1]) {
        if (warp[0] < shape[0] / M) {
          warp[0] *= 2;
        } else
          warp[1] *= 2;
      } else {
        warp[1] *= 2;
      }
    } while (true);
  }

  // Use N8MMA when the N dimension cannot be fully covered by n16mma tiles
  if (shape[rank - 1] < N * warp[1]) {
    useN8MMA = true;
  }

  if (mlir::triton::tools::getBoolEnv("FORCE_USE_N16MMA")) {
    useN8MMA = false;
  } else if (mlir::triton::tools::getBoolEnv("FORCE_USE_N8MMA")) {
    useN8MMA = true;
  }

  return useN8MMA;
}

SmallVector<unsigned, 3>
PPUMmaVersionToInstrShape(int version, const ArrayRef<int64_t> &shape,
                          Type eltType, int numWarps, bool allowN8 = true) {
  if (version == 1 || version == 2 || version == 3) {
    auto rank = shape.size();
    SmallVector<unsigned, 3> ret(rank, 1);
    // Decide N dimension: use N8MMA when the shape leaves the n16mma tiles
    // partially unused. fp64 only has the m8n16 instruction, so it is excluded.
    if (allowN8 && !eltType.isF64() &&
        shouldUseN8MMA(shape, numWarps, version)) {
      ret[rank - 1] = 8;
    } else {
      ret[rank - 1] = 16;
    }
    // Decide M dimension: use M8MMA when shape cannot be fully covered by
    // m16mma tiles
    if (version == 1 && shouldUseM8MMA(shape, numWarps, 1)) {
      ret[rank - 2] = 8;
    } else {
      ret[rank - 2] = 16;
    }
    return ret;
  } else if (version == 4) {
    unsigned k = 256 / eltType.getIntOrFloatBitWidth();
    if (shape[0] % 64 != 0 || shape[1] % 8 != 0) {
      assert(false && "type not supported");
      return {0, 0, 0};
    }
    SmallVector<unsigned> validN;

    // MMAv3 with larger instruction shape is preferred.
    if (llvm::isa<Float8E5M2Type, Float8E4M3FNType, Float8E4M3FNUZType>(
            eltType) ||
        eltType.isF16() || eltType.isBF16() || eltType.isF32()) {
      validN.assign({256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176,
                     168, 160, 152, 144, 136, 128, 120, 112, 104, 96,  88,
                     80,  72,  64,  56,  48,  40,  32,  24,  16,  8});
    }

    if (eltType.isInteger(8)) {
      validN.assign({224, 208, 192, 176, 160, 144, 128, 112, 96, 80, 64, 48, 32,
                     24, 16, 8});
    }

    unsigned m = 16;
    unsigned mWarps = std::max<unsigned>(shape[0] / m, 1);
    unsigned nWarps = std::max<unsigned>(numWarps / mWarps, 1);
    unsigned maxN = std::max<unsigned>(shape[1] / nWarps, 8);
    for (auto n : validN) {
      if (shape[1] % n == 0 && n <= maxN) {
        return {m, n, k};
      }
    }

    assert(false && "type not supported");
    return {0, 0, 0};
  } else { // TODOjiali
    assert(false && "version not supported");
    return {0, 0};
  }
}

// Get the highest version supported for the hardware and the dot.
// Returns versionMajor (1 or 2). useM8MMA is determined internally by
// instrShape.
static int getMMAVersionSafe(int computeCapability, DotOp op) {
  // List supported mma version in order of preference.
  SmallVector<int> versionsSupported;
  if (computeCapability == 80) {
    versionsSupported = {1};
  } else if (computeCapability == 89) {
    versionsSupported = {2};
  } else if (computeCapability == 90) {
    versionsSupported = {4, 3};
  } else {
    assert(false && "computeCapability not supported");
  }
  for (int baseVersion : versionsSupported) {
    if (supportPPUMMA<DotOp>(op, baseVersion, computeCapability))
      return baseVersion;
  }
  return 0;
}

// Get the highest version supported for the hardware and the dot.
static int getScaledMMAVersionSafe(int computeCapability, DotScaledOp op) {
  // Native scaled MMA on PPU1.7 requires K>=64 for FP4 and K>=32 for FP8.
  // Decompose small-K tiles into ordinary BF16 dots to avoid incomplete MMA
  // operands and scale vectors.
  if (computeCapability == 90) {
    auto isSmallK = [](ScaleDotElemType elemType, int64_t physicalK,
                       bool kPack) {
      if (elemType == ScaleDotElemType::E2M1)
        return physicalK * (kPack ? 2 : 1) < 64;
      // FP8 is not packed: logical K equals physical K even when kPack=true.
      if (elemType == ScaleDotElemType::E4M3 ||
          elemType == ScaleDotElemType::E5M2)
        return physicalK < 32;
      return false;
    };
    auto aShape = op.getA().getType().getShape();
    auto bShape = op.getB().getType().getShape();
    if (isSmallK(op.getAElemType(), aShape.back(), op.getLhsKPack()) ||
        isSmallK(op.getBElemType(), bShape[bShape.size() - 2],
                 op.getRhsKPack()))
      return 0;
  }
  // List supported mma version in order of preference.
  SmallVector<int> versionsSupported;
  if (computeCapability == 90)
    versionsSupported = {4, 3};
  for (int baseVersion : versionsSupported) {
    if (supportPPUMMA<DotScaledOp>(op, baseVersion, computeCapability))
      return baseVersion;
  }
  return 0;
}

SmallVector<unsigned, 2> warpsPerTileMmaV1(DotOpInterface dotOp,
                                           const ArrayRef<int64_t> shape,
                                           int numWarps) {
  auto rank = shape.size();
  // Early exit for batched matmul
  if (rank == 3)
    return {(unsigned)numWarps, 1, 1};

  auto filter = [&dotOp](Operation *op) {
    return op->getParentRegion() == dotOp->getParentRegion() &&
           !isa<TransOp>(op);
  };
  auto slices = mlir::getSlice(dotOp, {filter}, {filter});
  bool hasChainedDot = false;
  for (Operation *op : slices) {
    if (isa<DotOp>(op) && (op != dotOp)) {
      auto chainedDot = cast<DotOp>(op);
      auto resTy = chainedDot.getResult().getType();
      if (resTy.getRank() != rank) {
        continue;
      }
      if (auto mmaEncoding =
              dyn_cast<PPUMmaEncodingAttr>(resTy.getEncoding())) {
        // return getWarpsPerCTA(mmaEncoding);
        return to_vector(mmaEncoding.getWarpsPerCTA());
      }
      hasChainedDot = true;
    }
  }
  if (hasChainedDot) {
    int64_t MaxWarpM = 16 * numWarps;
    if (MaxWarpM <= shape[0]) {
      return {(unsigned)numWarps, 1};
    }
  }

  assert(rank == 2);
  SmallVector<int64_t> shapePerWarp = {16, 16};
  SmallVector<int64_t> warps = {1, 1};
  // Compute repM and repN
  SmallVector<int64_t> reps = {ceil(shape[0], shapePerWarp[0]),
                               ceil(shape[1], shapePerWarp[1])};
  // The formula for the number of registers given the reps is
  // repM * 4 * repK + repN * 2 * repK + regsC
  // where regsC = repM * repN * 4, which does not depend on the warp shape
  //
  // As such, to minimize the register pressure, we need to balance
  // repM and repN. We then untie towards M, as the lhs tile has 4 elements,
  // and the rhs tile has just 2.
  while (product(warps) < numWarps) {
    if (reps[0] >= reps[1]) {
      warps[0] *= 2;
      // Too many warps for this mma (repM == repN == 1).
      // We allocate the remaining warps to the left (arbitrary choice)
      if (reps[0] != 1) {
        reps[0] /= 2;
      }
    } else {
      warps[1] *= 2;
      reps[1] /= 2;
    }
  }
  return {(unsigned)warps[0], (unsigned)warps[1]};
}

// PPUv1 M8MMA (m8n16k16) warp tile computation
SmallVector<unsigned, 2> warpsPerTileMmaV1m8(DotOpInterface dotOp,
                                             const ArrayRef<int64_t> shape,
                                             int numWarps) {
  auto rank = shape.size();
  // Early exit for batched matmul
  if (rank == 3)
    return {(unsigned)numWarps, 1, 1};

  auto filter = [&dotOp](Operation *op) {
    return op->getParentRegion() == dotOp->getParentRegion() &&
           !isa<TransOp>(op);
  };
  auto slices = mlir::getSlice(dotOp, {filter}, {filter});
  // bool hasChainedDot = false;
  // for (Operation *op : slices) {
  //   if (isa<DotOp>(op) && (op != dotOp)) {
  //     auto chainedDot = cast<DotOp>(op);
  //     auto resTy = chainedDot.getResult().getType();
  //     if (resTy.getRank() != rank) {
  //       continue;
  //     }
  //     if (auto mmaEncoding =
  //             dyn_cast<PPUMmaEncodingAttr>(resTy.getEncoding())) {
  //       return to_vector(mmaEncoding.getWarpsPerCTA());
  //     }
  //     hasChainedDot = true;
  //   }
  // }
  // if (hasChainedDot) {
  //   int64_t MaxWarpM = 8 * numWarps;
  //   if (MaxWarpM <= shape[0]) {
  //     return {(unsigned)numWarps, 1};
  //   }
  // }

  SmallVector<unsigned, 2> ret(rank, 1);
  SmallVector<int64_t> shapePerWarp(rank, 1);
  shapePerWarp[rank - 1] = 16;
  shapePerWarp[rank - 2] = 8;

  // TODO (@daadaada): double-check.
  // original logic in
  // https://github.com/triton-lang/triton/blob/master/lib/codegen/analysis/layout.cc#L252
  // seems buggy for shape = [32, 16] ?
  do {
    if (ret[0] * ret[1] >= numWarps)
      break;
    if (shape[0] / (shapePerWarp[0] * 2) / ret[0] >=
        shape[1] / shapePerWarp[1] / ret[1]) {
      if (ret[0] < shape[0] / shapePerWarp[0]) {
        ret[0] *= 2;
      } else
        ret[1] *= 2;
    } else {
      ret[1] *= 2;
    }
  } while (true);
  return ret;
}

SmallVector<unsigned> warpsPerTileMmaV2(DotOpInterface dotOp,
                                        const ArrayRef<int64_t> shape,
                                        int numWarps, unsigned instrN = 16) {
  auto rank = shape.size();
  // Early exit for batched matmul
  if (rank == 3)
    return {(unsigned)numWarps, 1, 1};

  auto filter = [&dotOp](Operation *op) {
    return op->getParentRegion() == dotOp->getParentRegion() &&
           !isa<TransOp>(op);
  };
  auto slices = mlir::getSlice(dotOp, {filter}, {filter});
  bool hasChainedDot = false;

  for (Operation *op : slices) {
    if (isa<DotOp>(op) && (op != dotOp)) {
      auto chainedDot = cast<DotOp>(op);
      auto resTy = chainedDot.getResult().getType();
      if (resTy.getRank() != rank) {
        continue;
      }
      if (auto mmaEncoding =
              dyn_cast<PPUMmaEncodingAttr>(resTy.getEncoding())) {
        return to_vector(mmaEncoding.getWarpsPerCTA());
      }
      hasChainedDot = true;
    }
  }
  if (hasChainedDot) {
    // PPUMmaV2 don't need chained dot optimization, but we still prefer to
    // assign warps to one axis to facilitate use cases like flash attention,
    // allowing reductions within the same warp.
    int64_t MaxWarpM = 16 * numWarps;
    if (MaxWarpM <= shape[0]) {
      return {(unsigned)numWarps, 1};
    }
  }

  SmallVector<unsigned> ret(rank, 1);
  SmallVector<int64_t> shapePerWarp(rank, 1);
  shapePerWarp[rank - 1] = instrN;
  shapePerWarp[rank - 2] = 16;
  // TODO (@daadaada): double-check.
  // original logic in
  // https://github.com/triton-lang/triton/blob/master/lib/codegen/analysis/layout.cc#L252
  // seems buggy for shape = [32, 16] ?
  do {
    if (ret[0] * ret[1] >= numWarps)
      break;
    if (shape[0] / shapePerWarp[0] / ret[0] >=
        shape[1] / shapePerWarp[1] / ret[1]) {
      if (ret[0] < shape[0] / shapePerWarp[0]) {
        ret[0] *= 2;
      } else
        ret[1] *= 2;
    } else {
      ret[1] *= 2;
    }
  } while (true);
  return ret;
}

SmallVector<unsigned, 2>
warpsPerTileMmaV4(DotOpInterface dotOp, const ArrayRef<int64_t> shape,
                  int numWarps, const SmallVector<unsigned, 3> &instrShape) {
  SetVector<Operation *> slices;
  mlir::getForwardSlice(dotOp.getD(), &slices);
  // Contains a chained dot. We prefer to assign warps to one axis
  // to facilitate use cases like flash attention, allowing reductions within
  // the same warp.
  if (llvm::find_if(slices, [](Operation *op) {
        return isa<mlir::triton::DotOpInterface>(op);
      }) != slices.end())
    return {(unsigned)numWarps, 1};

  // For MMAv3, the smallest indivisible unit of warp shape is (4, 1).
  SmallVector<unsigned, 2> ret = {4, 1};
  SmallVector<int64_t, 2> shapePerWarp = {16, instrShape[1]};
  do {
    if (ret[0] * ret[1] >= numWarps)
      break;
    if (shape[0] > shapePerWarp[0] * ret[0]) {
      ret[0] *= 2;
    } else {
      ret[1] *= 2;
    }
  } while (true);
  return ret;
}

// Returns a shared memory allocation that can be used by a dotMMA op for the
// given value.
static Value
getSharedMemoryMMAOperand(Value v, mlir::PatternRewriter &rewriter, int opIdx,
                          bool allowTranspose, bool isMMAv5Fp4Padded = false,
                          bool forceTranspose = false,
                          Operation *op = nullptr /*only for diagnostic*/) {
  OpBuilder::InsertionGuard g(rewriter);
  Value arg = v;
  while (auto cvtOp = arg.getDefiningOp<ConvertLayoutOp>())
    arg = cvtOp.getSrc();
  auto argType = cast<RankedTensorType>(arg.getType());
  assert(argType.getEncoding() && "unexpected tensor type");
  auto order = getOrderForMemory(argType);

  // If the MMA op doesn't support transpose pick the layout expected by the MMA
  // op.
  llvm::SmallVector<unsigned> newOrder = order;
  if (!allowTranspose) {
    if (opIdx == 1) {
      newOrder = {0, 1};
    } else {
      newOrder = {1, 0};
    }
    if (forceTranspose)
      std::swap(newOrder[0], newOrder[1]);
  }

  if (newOrder != order && op) {
    op->emitWarning("Warning: Forcing a different order [")
        << newOrder[0] << ", " << newOrder[1]
        << "] on SMEM than the register order for the operand " << opIdx
        << ". Registers will be transposed before SMEM store and the pipelined "
           "load for this operand will be disabled, so poor performance is "
           "expected. Recommendation: consider transposing the operand in "
           "global "
           "memory to remove the need to transpose the tensor in registers.";
  }

  Attribute SharedMemorySpace =
      SharedMemorySpaceAttr::get(argType.getContext());
  auto CTALayout = getCTALayout(argType.getEncoding());
  auto newLayout = NVMMASharedEncodingAttr::get(
      argType.getContext(), argType.getShape(), newOrder, CTALayout,
      argType.getElementType(), isMMAv5Fp4Padded);
  auto newType = MemDescType::get(argType.getShape(), argType.getElementType(),
                                  newLayout, SharedMemorySpace);
  rewriter.setInsertionPointAfterValue(arg);
  return LocalAllocOp::create(rewriter, arg.getLoc(), newType, arg);
}

static LocalAllocOp
getSharedMemoryScale(Value arg, mlir::PatternRewriter &rewriter, Location loc) {
  OpBuilder::InsertionGuard g(rewriter);
  auto argType = cast<RankedTensorType>(arg.getType());
  assert(argType.getEncoding() && "unexpected tensor type");
  auto newOrder = getOrderForMemory(argType);

  Attribute SharedMemorySpace =
      SharedMemorySpaceAttr::get(argType.getContext());
  auto CTALayout = getCTALayout(argType.getEncoding());
  // No swizzling for scale for now
  auto newLayout = NVMMASharedEncodingAttr::get(
      argType.getContext(), /*swizzlingByteWidth=*/0,
      /*transposed=*/false,
      /*elementBitWidth=*/argType.getElementType().getIntOrFloatBitWidth(),
      /*fp4Padded=*/false, CTALayout);
  auto newType = MemDescType::get(argType.getShape(), argType.getElementType(),
                                  newLayout, SharedMemorySpace);
  rewriter.setInsertionPointAfterValue(arg);
  return LocalAllocOp::create(rewriter, loc, newType, arg);
}

SmallVector<unsigned, 3>
getWarpsPerTile(DotOpInterface dotOp, const ArrayRef<int64_t> shape,
                int version, int numWarps,
                const SmallVector<unsigned, 3> &instrShape) {
  switch (version) {
  case 1: {
    // Check if using M8MMA (m8n16k16) based on instrShape
    auto rank = shape.size();
    bool useM8MMA =
        instrShape.size() >= 2 && instrShape[instrShape.size() - 2] == 8;
    if (useM8MMA)
      return warpsPerTileMmaV1m8(dotOp, shape, numWarps);
    return warpsPerTileMmaV1(dotOp, shape, numWarps);
  }
  case 2:
  case 3:
    // N8MMA (m16n8) halves the per-warp N tile, so the warp split must be
    // computed against the actual instruction N.
    return warpsPerTileMmaV2(dotOp, shape, numWarps,
                             instrShape.empty() ? 16 : instrShape.back());
  case 4:
    return warpsPerTileMmaV4(dotOp, shape, numWarps, instrShape);
  default:
    assert(false && "not supported version");
    return {0, 0};
  }
}

static bool bwdFilter(Operation *op) {
  return (op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op)) ||
         isView(op) ||
         isa<AIULoadOp, Fp4ToFpOp, LoadOp, DescriptorLoadOp, BroadcastOp,
             ConvertLayoutOp>(op);
}

// Finds the bitwidth with which the value x is loaded
static int computeOrigBitWidth(Value x) {
  SetVector<Operation *> slice;
  mlir::BackwardSliceOptions opt;
  opt.omitBlockArguments = true;
  opt.filter = bwdFilter;
  (void)getBackwardSlice(x, &slice, opt);

  // TODO: This heuristic may be a bit too coarse and may need improving
  // If the chain contains a fp4 to fp16/bf16 conversion, then the original
  // bitwidth is 4.
  if (llvm::any_of(slice, [](Operation *op) { return isa<Fp4ToFpOp>(op); }))
    return 4;

  int origBitWidth = getElementTypeOrSelf(x).getIntOrFloatBitWidth();
  for (auto op : slice) {
    if (isa<LoadOp, DescriptorLoadOp, AIULoadOp>(op)) {
      if (auto tensorTy =
              dyn_cast<RankedTensorType>(op->getResultTypes().front())) {
        origBitWidth =
            std::min<int>(origBitWidth, tensorTy.getElementTypeBitWidth());
      }
    }
  }

  // If JoinOp occurred at least once, in backward layout propagation,
  // the kWidth will be split in half as we pass through the JoinOp.
  // Hence we divide origBitWidth by 2 here to compensate for that and
  // improve our load width.
  // This won't be optimal if there is a tree of multiple JoinOps, which
  // would require counting the max number of JoinOp's along any path.
  //
  // In the future we might want to do something like trying a large kWidth,
  // run layout backpropagation and see what's the contiguity that you
  // get at the loads that feed into it.
  if (llvm::any_of(slice, [](Operation *op) { return isa<JoinOp>(op); }))
    origBitWidth /= 2;

  return origBitWidth;
}

namespace {

// Common MMA encoding creation
struct MMAEncodingResult {
  PPUMmaEncodingAttr mmaEnc;
  RankedTensorType newRetType;
  Value newAcc;
  int versionMajor;
  int versionMinor;
};

// Unified implementation for DotOpInterface
static MMAEncodingResult createMMAEncodingForDot(DotOpInterface dotOp,
                                                 PatternRewriter &rewriter,
                                                 int computeCapability,
                                                 int versionMajor) {
  auto oldRetType = cast<RankedTensorType>(dotOp.getD().getType());
  auto oldAType = cast<RankedTensorType>(dotOp.getA().getType());
  auto oldBType = cast<RankedTensorType>(dotOp.getB().getType());

  int numWarps = lookupNumWarps(dotOp);

  int versionMinor = 0;
  if (!(versionMajor == 1 || versionMajor == 2 || versionMajor == 3 ||
        versionMajor == 4)) {
    return {nullptr, RankedTensorType(), Value(), versionMajor, versionMinor};
  }

  auto CTALayout = getCTALayout(oldRetType.getEncoding());
  auto retShapePerCTA = getShapePerCTA(oldRetType);
  auto instrShape = PPUMmaVersionToInstrShape(
      versionMajor, retShapePerCTA, oldAType.getElementType(), numWarps);
  auto warpsPerTile = getWarpsPerTile(dotOp, retShapePerCTA, versionMajor,
                                      numWarps, instrShape);

  PPUMmaEncodingAttr mmaEnc;
  if (versionMajor == 1) {
    unsigned vecSize = 1;
    if (oldRetType.getElementType().isF16()) {
      if (oldAType.getElementType().isF16() &&
          oldBType.getElementType().isF16())
        vecSize = 2;
    }
    mmaEnc = PPUMmaEncodingAttr::get(oldRetType.getContext(), versionMajor,
                                     versionMinor, warpsPerTile, CTALayout,
                                     instrShape, vecSize);
  } else if (versionMajor == 2 || versionMajor == 3 || versionMajor == 4) {
    mmaEnc = PPUMmaEncodingAttr::get(oldRetType.getContext(), versionMajor,
                                     versionMinor, warpsPerTile, CTALayout,
                                     instrShape);
  }

  auto newRetType = oldRetType.cloneWithEncoding(mmaEnc);

  auto oldAcc = dotOp->getOperand(2);
  auto newAcc =
      ConvertLayoutOp::create(rewriter, oldAcc.getLoc(), newRetType, oldAcc);

  return {mmaEnc, newRetType, newAcc, versionMajor, versionMinor};
}

// Common operand conversion
static Value convertDotOperandForMMA(Value v, int opIdx, int bitwidth,
                                     RankedTensorType newRetType,
                                     PatternRewriter &rewriter) {
  auto vType = cast<RankedTensorType>(v.getType());
  auto minType = bitwidth > 0 ? rewriter.getIntegerType(bitwidth) : v.getType();
  auto newVEncoding = DotOperandEncodingAttr::get(
      v.getContext(), opIdx, newRetType.getEncoding(), minType);
  auto newVType = vType.cloneWithEncoding(newVEncoding);
  return ConvertLayoutOp::create(rewriter, v.getLoc(), newVType, v);
}

} // namespace

class BlockedToMMA : public mlir::OpRewritePattern<DotOp> {
  int computeCapability;
  mutable llvm::DenseMap<Operation *, unsigned> dotOpInstNs;

public:
  BlockedToMMA(mlir::MLIRContext *context, int computeCapability, int benefit)
      : OpRewritePattern<DotOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    if (computeCapability < 70)
      return failure();
    if (computeCapability < 80) {
      dotOp.emitRemark()
          << "Dot op using MMA for compute capability " << computeCapability
          << " has been deprecated. It falls back to the FMA path.";
      return failure();
    }
    // TODO: Check data-types and SM compatibility
    auto retType = dotOp.getType();
    if (!retType.getEncoding() ||
        mlir::isa<PPUMmaEncodingAttr>(retType.getEncoding()))
      return failure();

    Value a = dotOp.getA();
    Value b = dotOp.getB();
    auto oldAType = cast<RankedTensorType>(a.getType());
    auto oldBType = cast<RankedTensorType>(b.getType());
    auto oldRetType = cast<RankedTensorType>(dotOp.getType());

    // Enable F64 MMA only on SM80/SM90 with high performance F64 tensorcore.
    // Otherwise, fallback to F64 FMA for better performance.
    if (oldAType.getElementType().isF64() ||
        oldBType.getElementType().isF64() ||
        oldRetType.getElementType().isF64()) {
      return failure();
    }

    auto mmaVersion = getMMAVersionSafe(computeCapability, dotOp);
    auto mmaResult =
        createMMAEncodingForDot(dotOp, rewriter, computeCapability, mmaVersion);
    if (!(mmaResult.versionMajor >= 1 && mmaResult.versionMajor <= 4))
      return failure();

    Operation *newDot = nullptr;
    bool aFromLoad = comesFromLoadOrBlockArg(a);
    bool bFromLoad = comesFromLoadOrBlockArg(b);

    if (mmaResult.versionMajor == 4) {
      auto eltType = cast<RankedTensorType>(a.getType()).getElementType();
      bool allowTranspose = eltType.isF16() || eltType.isBF16();
      if (!aFromLoad) {
        int bitwidth = getElementTypeOrSelf(a).getIntOrFloatBitWidth();
        a = convertDotOperandForMMA(a, 0, bitwidth, mmaResult.newRetType,
                                    rewriter);
      } else {
        a = getSharedMemoryMMAOperand(a, rewriter, 0, allowTranspose,
                                      /*isMMAv5Fp4Padded=*/false,
                                      /*forceTranspose=*/false, dotOp);
      }
      b = getSharedMemoryMMAOperand(b, rewriter, 1, allowTranspose,
                                    /*isMMAv5Fp4Padded=*/false,
                                    /*forceTranspose=*/false, dotOp);

      newDot = triton::ppu_gpu::WarpGroupDotOp::create(
          rewriter, dotOp.getLoc(), mmaResult.newRetType, a, b,
          mmaResult.newAcc, nullptr, dotOp.getInputPrecision(),
          dotOp.getMaxNumImpreciseAcc(), false);
    } else {
      int minBitwidth =
          std::min(computeOrigBitWidth(a), computeOrigBitWidth(b));
      a = convertDotOperandForMMA(a, 0, minBitwidth, mmaResult.newRetType,
                                  rewriter);
      b = convertDotOperandForMMA(b, 1, minBitwidth, mmaResult.newRetType,
                                  rewriter);
      newDot = DotOp::create(rewriter, dotOp.getLoc(), mmaResult.newRetType, a,
                             b, mmaResult.newAcc, dotOp.getInputPrecision(),
                             dotOp.getMaxNumImpreciseAcc());
    }

    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(),
                                                 newDot->getResult(0));
    return success();
  }
};

static bool canUseTwoCTAs(triton::DotOp dotOp) {
  RankedTensorType retType = dotOp.getType();
  auto retShapePerCTA = getShapePerCTA(retType);
  // TODO: we could support 2 CTAs matmul with numCTAs > 2.
  SmallVector<unsigned> splitNum = getCTASplitNum(retType.getEncoding());
  if (splitNum.size() != 2 || splitNum[0] != 2 || splitNum[1] != 1)
    return false;
  int m = retShapePerCTA[0];
  int n = retShapePerCTA[1];
  // minimum size supported by 2CTAs mmav5.
  if (m < 64 || n < 32)
    return false;
  Value b = dotOp.getB();
  // Skip convert layouts.
  while (auto cvtOp = b.getDefiningOp<ConvertLayoutOp>())
    b = cvtOp.getSrc();
  return llvm::isa_and_nonnull<triton::LoadOp, triton::DescriptorLoadOp,
                               triton::DescriptorGatherOp>(b.getDefiningOp());
}

static DistributedEncodingTrait
replaceCTALayout(DistributedEncodingTrait layout,
                 const triton::gpu::CTAEncodingAttr &newCTALayout) {
  if (auto blockedLayout = mlir::dyn_cast<BlockedEncodingAttr>(layout)) {
    return BlockedEncodingAttr::get(
        layout.getContext(), blockedLayout.getSizePerThread(),
        blockedLayout.getThreadsPerWarp(), blockedLayout.getWarpsPerCTA(),
        blockedLayout.getOrder(), newCTALayout);
  } else if (auto sliceLayout = mlir::dyn_cast<SliceEncodingAttr>(layout)) {
    return SliceEncodingAttr::get(
        layout.getContext(), sliceLayout.getDim(),
        replaceCTALayout(sliceLayout.getParent(), newCTALayout));
  } else {
    llvm::report_fatal_error("not implemented");
    return layout;
  }
}

static Value splitBOperand(Value b, mlir::PatternRewriter &rewriter) {
  OpBuilder::InsertionGuard g(rewriter);
  MLIRContext *ctx = b.getContext();
  while (auto cvtOp = b.getDefiningOp<ConvertLayoutOp>())
    b = cvtOp.getSrc();
  auto loadOp = b.getDefiningOp();
  assert((isa<triton::LoadOp, triton::DescriptorLoadOp,
              triton::DescriptorGatherOp>(loadOp)) &&
         "expected LoadOp");
  RankedTensorType bType = cast<RankedTensorType>(b.getType());
  auto currentLayout = cast<DistributedEncodingTrait>(bType.getEncoding());
  auto kBlock = StringAttr::get(ctx, "block");
  auto dims = standardOutDimNames(ctx, 2);
  auto newCTALayout =
      CTAEncodingAttr::get(ctx, LinearLayout({{kBlock, {{0, 1}}}}, dims));
  Attribute newLayout = replaceCTALayout(currentLayout, newCTALayout);
  rewriter.setInsertionPoint(loadOp);
  for (OpOperand &operand : loadOp->getOpOperands()) {
    auto tensorType = dyn_cast<RankedTensorType>(operand.get().getType());
    if (!tensorType)
      continue;
    Value newOperand = ConvertLayoutOp::create(
        rewriter, operand.get().getLoc(),
        tensorType.cloneWithEncoding(newLayout), operand.get());
    loadOp->setOperand(operand.getOperandNumber(), newOperand);
  }
  loadOp->getResult(0).setType(bType.cloneWithEncoding(newLayout));
  Value newB = loadOp->getResult(0);
  rewriter.setInsertionPointAfter(loadOp);
  auto cvt = ConvertLayoutOp::create(rewriter, b.getLoc(), bType, newB);
  rewriter.replaceAllUsesExcept(newB, cvt.getResult(), cvt);
  return newB;
}

class BlockedToMMAv5 : public mlir::OpRewritePattern<DotOp> {
  int computeCapability;

public:
  BlockedToMMAv5(mlir::MLIRContext *context, int computeCapability, int benefit)
      : OpRewritePattern<DotOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    RankedTensorType oldRetType = dotOp.getType();
    if (!oldRetType.getEncoding() ||
        mlir::isa<PPUMmaEncodingAttr>(oldRetType.getEncoding()))
      return failure();

    // get MMA encoding for the given number of warps
    auto retShapePerCTA = getShapePerCTA(oldRetType);
    int numWarps = lookupNumWarps(dotOp);
    auto CTALayout = getCTALayout(oldRetType.getEncoding());

    int versionMajor = getMMAVersionSafe(computeCapability, dotOp);
    if (versionMajor != 5)
      return failure();
    Location loc = dotOp.getLoc();
    // operands
    Value a = dotOp.getA();
    Value b = dotOp.getB();
    if (std::min(computeOrigBitWidth(a), computeOrigBitWidth(b)) >= 32 &&
        dotOp.getInputPrecision() != InputPrecision::TF32)
      return failure();
    auto oldAType = dotOp.getA().getType();
    auto oldBType = dotOp.getB().getType();
    bool useTwoCTAs = canUseTwoCTAs(dotOp);
    if (useTwoCTAs) {
      b = splitBOperand(b, rewriter);
    }
    // TF32 transpose is only supported with 128 swizzle mode with 32B
    // atomicity. As we currently don't support this layout we disallow
    // transpose for TF32 inputs.
    bool allowTranspose = !dotOp.getA().getType().getElementType().isF32();
    a = getSharedMemoryMMAOperand(a, rewriter, 0, allowTranspose);
    b = getSharedMemoryMMAOperand(b, rewriter, 1, allowTranspose);
    MLIRContext *context = dotOp->getContext();
    auto instrShape = PPUMmaVersionToInstrShape(
        versionMajor, retShapePerCTA, oldAType.getElementType(), numWarps);
    auto CTASplitNum = CTALayout.getCTASplitNum();
    auto bitwidth = oldRetType.getElementType().getIntOrFloatBitWidth();
    unsigned colStride = 32 / bitwidth;
    Attribute accEncoding = triton::nvidia_gpu::TensorMemoryEncodingAttr::get(
        context, instrShape[0], instrShape[1], colStride, CTASplitNum[0],
        CTASplitNum[1], useTwoCTAs);
    Attribute tensorMemorySpace =
        triton::nvidia_gpu::TensorMemorySpaceAttr::get(context);
    MemDescType accMemDescType =
        MemDescType::get(oldRetType.getShape(), oldRetType.getElementType(),
                         accEncoding, tensorMemorySpace,
                         /*mutableMemory=*/true);
    auto newDistributedEncoding = nvidia_gpu::getDefaultLayoutForTmemLdSt(
        accMemDescType, numWarps, CTALayout);
    auto newAccType = oldRetType.cloneWithEncoding(newDistributedEncoding);
    Value cvtAcc =
        ConvertLayoutOp::create(rewriter, loc, newAccType, dotOp.getOperand(2));
    auto tokType = rewriter.getType<AsyncTokenType>();
    auto acc = triton::nvidia_gpu::TMEMAllocOp::create(
        rewriter, loc, accMemDescType, tokType, cvtAcc);
    auto vTrue = arith::ConstantIntOp::create(rewriter, dotOp.getLoc(), 1, 1);
    auto mma = triton::nvidia_gpu::TCGen5MMAOp::create(
        rewriter, loc, tokType, a, b, acc, acc.getToken(), /*useD=*/vTrue,
        /*pred=*/vTrue);
    mma.setTwoCtas(useTwoCTAs);

    auto ld = triton::nvidia_gpu::TMEMLoadOp::create(
        rewriter, loc, newAccType, tokType, acc, /*dep=*/mma.getToken());
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, oldRetType, ld);
    return success();
  }
};

Value addSmemStageToScaleLoad(Value scale, mlir::PatternRewriter &rewriter) {
  /*
    Rewrite load(scale) -> local_load(local_alloc(load(scale))).
    This function does not add anything to the final IR when num_stages > 1,
    but it makes it easy to apply TMEM copy rewriting later.

    Since scales are stored in TMEM for MMAv5 scaled dot, loading of scales do
    not needs to be put into SMEM. But in practice, the software pipeliner puts
    loading of scales into multi-buffered SMEM. At that point, the SMEM
    allocation created here is eliminated.
   */
  OpBuilder::InsertionGuard g(rewriter);
  auto op = scale.getDefiningOp();
  Operation *loadConsumer = nullptr;

  if (!op)
    return scale;

  while (!isa<LoadOp, DescriptorLoadOp>(op)) {
    if (auto reshape = dyn_cast<ReshapeOp>(op)) {
      op = reshape.getSrc().getDefiningOp();
      loadConsumer = reshape;
    } else if (auto trans = dyn_cast<TransOp>(op)) {
      op = trans.getSrc().getDefiningOp();
      loadConsumer = trans;
    } else if (auto cvt = dyn_cast<ConvertLayoutOp>(op)) {
      op = cvt.getSrc().getDefiningOp();
      loadConsumer = cvt;
    } else {
      // Unrecognized pattern, bail out. In practice, this implies that MMA
      // pipelining will not apply to the scaled dot op, since scales will not
      // be in passed through SMEM to tc_gen5_mma_scaled.
      return scale;
    }
  }

  auto scaleAfterLoad = op->getResult(0);
  auto scaleSmemAlloc =
      getSharedMemoryScale(scaleAfterLoad, rewriter, op->getLoc());

  rewriter.setInsertionPointAfterValue(scaleSmemAlloc);
  auto localLoad = LocalLoadOp::create(
      rewriter, op->getLoc(), scaleAfterLoad.getType(), scaleSmemAlloc);

  rewriter.replaceAllUsesExcept(scaleAfterLoad, localLoad.getResult(),
                                scaleSmemAlloc);

  if (loadConsumer) {
    return scale;
  } else {
    return localLoad;
  }
}

/// Rewrite pattern: lower blocked-layout DotScaledOp to WarpGroupDotScaledOp.
/// Requires CC >= 90 and MMA version 4.
class ScaledBlockedToWGMMA
    : public mlir::OpRewritePattern<triton::DotScaledOp> {
  int computeCapability;

public:
  ScaledBlockedToWGMMA(mlir::MLIRContext *context, int computeCapability,
                       int benefit)
      : mlir::OpRewritePattern<triton::DotScaledOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotScaledOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    // Only target CC90 (ppu1.7) with WGMMA support
    if (computeCapability < 90 || computeCapability >= 100)
      return failure();

    RankedTensorType oldRetType = dotOp.getType();
    if (!oldRetType.getEncoding() ||
        mlir::isa<PPUMmaEncodingAttr>(oldRetType.getEncoding()))
      return failure();

    // Both scales are required for block-scaled wgmma
    if (!dotOp.getAScale() || !dotOp.getBScale())
      return failure();

    Value a = dotOp.getA();
    Value b = dotOp.getB();

    // Reject mixed FP8/FP4 precision — hardware requires uniform element type
    auto aElemType = dotOp.getAElemType();
    auto bElemType = dotOp.getBElemType();
    auto isFP8 = [](ScaleDotElemType t) -> bool {
      return t == ScaleDotElemType::E4M3 || t == ScaleDotElemType::E5M2;
    };
    auto isFP4 = [](ScaleDotElemType t) -> bool {
      return t == ScaleDotElemType::E2M1;
    };
    if ((isFP8(aElemType) && isFP4(bElemType)) ||
        (isFP4(aElemType) && isFP8(bElemType)))
      return failure();

    // Determine MMA version and create encoding
    auto mmaVersion = getScaledMMAVersionSafe(computeCapability, dotOp);
    // Check WGMMA support before creating layout conversions for this match.
    if (mmaVersion != 4)
      return failure();
    auto mmaResult =
        createMMAEncodingForDot(dotOp, rewriter, computeCapability, mmaVersion);

    auto eltType = cast<RankedTensorType>(a.getType()).getElementType();
    bool allowTranspose = eltType.isF16() || eltType.isBF16();

    // Materialize A/B into shared memory for wgmma consumption
    a = getSharedMemoryMMAOperand(a, rewriter, 0, allowTranspose,
                                  /*isMMAv5Fp4Padded=*/false,
                                  /*forceTranspose=*/false, dotOp);
    b = getSharedMemoryMMAOperand(b, rewriter, 1, allowTranspose,
                                  /*isMMAv5Fp4Padded=*/false,
                                  /*forceTranspose=*/false, dotOp);

    Location loc = dotOp.getLoc();
    const auto mmaWarps = mmaResult.mmaEnc.getWarpsPerCTA();

    // Convert scale tensors from Blocked layout to Linear layout (register
    // format)
    auto convertScale = [&](Value scale, int opIdx) -> Value {
      auto ty = cast<RankedTensorType>(scale.getType());
      SmallVector<int64_t> shape = llvm::to_vector(ty.getShape());
      MLIRContext *ctx = ty.getContext();
      auto blocked = cast<triton::gpu::BlockedEncodingAttr>(ty.getEncoding());

      auto ll = triton::gpu::getPPUv17WgmmaDotScaledLayout(
          ctx, shape, opIdx, mmaWarps, blocked.getCTALayout(),
          mmaResult.mmaEnc);
      auto newEnc = triton::gpu::LinearEncodingAttr::get(ctx, std::move(ll));
      auto newTy = RankedTensorType::get(shape, ty.getElementType(), newEnc);
      return ConvertLayoutOp::create(rewriter, scale.getLoc(), newTy, scale);
    };
    Value aScale = convertScale(dotOp.getAScale(), /*opIdx=*/0);
    Value bScale = convertScale(dotOp.getBScale(), /*opIdx=*/1);

    // Create the WarpGroupDotScaledOp and wrap in ConvertLayout to restore
    // the original result encoding
    auto newDot = triton::ppu_gpu::WarpGroupDotScaledOp::create(
        rewriter, loc, mmaResult.newRetType, a, b, mmaResult.newAcc, aScale,
        bScale, dotOp.getAElemType(), dotOp.getBElemType(),
        /*useC=*/nullptr, /*maxNumImpreciseAcc=*/0, /*isAsync=*/false);

    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(),
                                                 newDot);
    return success();
  }
};

class ScaledBlockedToMMA : public mlir::OpRewritePattern<triton::DotScaledOp> {
  int computeCapability;

public:
  ScaledBlockedToMMA(mlir::MLIRContext *context, int computeCapability,
                     int benefit)
      : mlir::OpRewritePattern<triton::DotScaledOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotScaledOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    // only support ppu1.7
    if (computeCapability != 90)
      return failure();

    auto numCTAs = lookupNumCTAs(rewriter);
    if (numCTAs != 1) {
      return failure();
    }
    // Skip if any scale is missing. This pattern requires both scales.
    if (!dotOp.getAScale() || !dotOp.getBScale())
      return failure();

    auto aScaleType = dotOp.getAScale().getType();
    auto bScaleType = dotOp.getBScale().getType();

    if (mlir::isa<LinearEncodingAttr>(aScaleType.getEncoding()) ||
        mlir::isa<LinearEncodingAttr>(bScaleType.getEncoding())) {
      return failure();
    }
    auto aElemType = dotOp.getAElemType();
    auto bElemType = dotOp.getBElemType();
    auto isFP8 = [&](ScaleDotElemType elemType) -> bool {
      return elemType == ScaleDotElemType::E4M3 ||
             elemType == ScaleDotElemType::E5M2;
    };
    auto isFP4 = [&](ScaleDotElemType elemType) -> bool {
      return elemType == ScaleDotElemType::E2M1;
    };
    // mixed precision is not supported
    if (isFP8(aElemType) && isFP4(bElemType) ||
        isFP4(aElemType) && isFP8(bElemType)) {
      return failure();
    }

    auto scaleElemType = dotOp.getAScale().getType().getElementType();
    if (scaleElemType != dotOp.getBScale().getType().getElementType()) {
      return failure();
    }

    // Common MMA encoding creation
    auto mmaVersion = getScaledMMAVersionSafe(computeCapability, dotOp);
    // Leave unsupported scaled dots for decomposition before creating layouts.
    if (mmaVersion == 0)
      return failure();
    auto mmaResult =
        createMMAEncodingForDot(dotOp, rewriter, computeCapability, mmaVersion);

    // Operand processing
    Value a = dotOp.getA();
    Value b = dotOp.getB();
    auto oldAType = cast<RankedTensorType>(a.getType());
    auto oldBType = cast<RankedTensorType>(b.getType());

    Operation *newDot = nullptr;

    // ScaledBlockedToMMA logic
    int bitwidthA = oldAType.getElementType().getIntOrFloatBitWidth();
    int bitwidthB = oldBType.getElementType().getIntOrFloatBitWidth();
    int minBitwidth = std::min(bitwidthA, bitwidthB);

    Value newA = convertDotOperandForMMA(a, 0, minBitwidth,
                                         mmaResult.newRetType, rewriter);
    Value newB = convertDotOperandForMMA(b, 1, minBitwidth,
                                         mmaResult.newRetType, rewriter);
    const auto mmaWarps = mmaResult.mmaEnc.getWarpsPerCTA(); // [wM, wN]
    // Convert scales to Linear layout
    auto convertScale = [&](Value scale, int opIdx) -> Value {
      auto ty = cast<RankedTensorType>(scale.getType());
      SmallVector<int64_t> shape = llvm::to_vector(ty.getShape());
      MLIRContext *ctx = ty.getContext();
      auto blocked = cast<triton::gpu::BlockedEncodingAttr>(ty.getEncoding());

      auto ll = triton::gpu::getPPUv17DotScaledScaleLayout(
          ctx, shape, opIdx, mmaWarps, blocked.getCTALayout(),
          mmaResult.mmaEnc.getInstrShape().back());
      auto newEnc = triton::gpu::LinearEncodingAttr::get(ctx, std::move(ll));
      auto newTy = RankedTensorType::get(shape, ty.getElementType(), newEnc);
      return ConvertLayoutOp::create(rewriter, scale.getLoc(), newTy, scale);
    };
    Value aScale = convertScale(dotOp.getAScale(), /*opIdx=*/0);
    Value bScale = convertScale(dotOp.getBScale(), /*opIdx=*/1);

    newDot = triton::DotScaledOp::create(
        rewriter, dotOp.getLoc(), mmaResult.newRetType, newA, newB,
        mmaResult.newAcc, aScale, bScale, dotOp.getAElemType(),
        dotOp.getBElemType(), dotOp.getFastMath(), dotOp.getLhsKPack(),
        dotOp.getRhsKPack());
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(),
                                                 newDot->getResult(0));
    return success();
  }
};

class ScaledBlockedToMMAv2 : public mlir::OpRewritePattern<DotScaledOp> {
  int computeCapability;
  mutable llvm::DenseMap<Operation *, unsigned> dotOpInstNs;

public:
  ScaledBlockedToMMAv2(mlir::MLIRContext *context, int computeCapability,
                       int benefit)
      : OpRewritePattern<DotScaledOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotScaledOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    // currently only support ppu0015 m16n16k64 mma
    if (computeCapability != 89)
      return failure();

    // TODO: Check data-types and SM compatibility
    if (!dotOp.getType().getEncoding() ||
        mlir::isa<PPUMmaEncodingAttr>(dotOp.getType().getEncoding()))
      return failure();

    // currently only support lhs&rhs kpack on ppu0015
    // TODO: support non kpack
    if (!dotOp.getLhsKPack() || !dotOp.getRhsKPack())
      return failure();

    // ppu0015 only support fp4 scaled dot
    if (dotOp.getAElemType() != ScaleDotElemType::E2M1 ||
        dotOp.getBElemType() != ScaleDotElemType::E2M1)
      return failure();

    if (!dotOp.getAScale() || !dotOp.getBScale())
      return failure();

    auto oldRetType = cast<RankedTensorType>(dotOp.getType());
    auto retShapePerCTA = getShapePerCTA(oldRetType);
    int numWarps = lookupNumWarps(dotOp);

    auto a = dotOp.getA();
    auto b = dotOp.getB();
    auto aScale = dotOp.getAScale();
    auto bScale = dotOp.getBScale();
    auto oldAType = cast<RankedTensorType>(a.getType());
    auto oldBType = cast<RankedTensorType>(b.getType());

    auto aScaleOrder = getOrder(aScale.getType());
    auto bScaleOrder = getOrder(bScale.getType());
    // ascale, bscale row major
    if (aScaleOrder[aScaleOrder.size() - 1] != 0 ||
        bScaleOrder[bScaleOrder.size() - 1] != 0)
      return failure();

    // get MMA encoding for the given number of warps
    auto CTALayout = getCTALayout(oldRetType.getEncoding());
    int versionMajor = 2;
    int versionMinor = 0;
    auto instrShape = PPUMmaVersionToInstrShape(
        versionMajor, retShapePerCTA, oldAType.getElementType(), numWarps);

    auto warpsPerTile = getWarpsPerTile(dotOp, retShapePerCTA, versionMajor,
                                        numWarps, instrShape);
    PPUMmaEncodingAttr mmaEnc = PPUMmaEncodingAttr::get(
        oldRetType.getContext(), versionMajor, versionMinor, warpsPerTile,
        CTALayout, instrShape);
    auto newRetType = RankedTensorType::get(
        oldRetType.getShape(), oldRetType.getElementType(), mmaEnc);
    // convert accumulator
    auto oldAcc = dotOp.getOperand(2);
    auto newAcc =
        ConvertLayoutOp::create(rewriter, oldAcc.getLoc(), newRetType, oldAcc);

    auto getDotOperand = [&](Value v, int opIdx, int bitwidth) {
      auto minType =
          bitwidth > 0 ? rewriter.getIntegerType(bitwidth) : v.getType();
      auto vType = cast<RankedTensorType>(v.getType());
      auto newVEncoding = DotOperandEncodingAttr::get(
          v.getContext(), opIdx, newRetType.getEncoding(), minType);
      auto newVType = RankedTensorType::get(
          vType.getShape(), vType.getElementType(), newVEncoding);
      return ConvertLayoutOp::create(rewriter, v.getLoc(), newVType, v);
    };

    // convert operands
    int minBitwidth = std::min(computeOrigBitWidth(a), computeOrigBitWidth(b));

    a = getDotOperand(a, 0, minBitwidth);
    b = getDotOperand(b, 1, minBitwidth);
    ScaleDotElemType aElemType = dotOp.getAElemType();
    ScaleDotElemType bElemType = dotOp.getBElemType();

    MLIRContext *ctx = dotOp.getContext();

    auto aShape = cast<RankedTensorType>(a.getType()).getShape();
    auto bShape = cast<RankedTensorType>(b.getType()).getShape();

    int m = aShape[0];
    int k = aShape[1];
    int n = aShape[1];
    if (m < 16 || n < 16 || k < 32)
      return failure();

    auto aEncLL = LinearLayout::empty();
    auto bEncLL = LinearLayout::empty();

    StringAttr kReg = StringAttr::get(ctx, "register");
    StringAttr kLane = StringAttr::get(ctx, "lane");
    StringAttr kWarp = StringAttr::get(ctx, "warp");
    StringAttr kBlock = StringAttr::get(ctx, "block");

    // fp4 kwidth is 32 / 4 = 8
    unsigned kwidth = 8;
    auto convertInputLayout = [&](unsigned opIdx) {
      auto newEnc = DotOperandEncodingAttr::get(ctx, opIdx, mmaEnc, kwidth / 2);

      (opIdx == 0 ? aEncLL : bEncLL) *=
          newEnc.toLinearLayout(opIdx == 0 ? aShape : bShape);
    };
    convertInputLayout(0);
    convertInputLayout(1);

    std::vector<std::vector<int>> basesLane = {
        {0, 0}, {0, 0}, {1, 0}, {2, 0}, {4, 0}};
    std::vector<std::vector<int>> basesReg = {{0, 1}, {8, 0}};
    StringAttr kOuter = StringAttr::get(ctx, "dim0");
    StringAttr kInner = StringAttr::get(ctx, "dim1");

    auto convertScale = [&](LinearLayout &dotLL,
                            TypedValue<RankedTensorType> &scale,
                            unsigned OpIdx) {
      auto shape = cast<RankedTensorType>(scale.getType()).getShape();

      basesLane[0] = {16 * int(warpsPerTile[OpIdx]) < shape[0]
                          ? 16 * int(warpsPerTile[OpIdx])
                          : 0,
                      0};
      basesLane[1] = {32 * int(warpsPerTile[OpIdx]) < shape[0]
                          ? 32 * int(warpsPerTile[OpIdx])
                          : 0,
                      0};
      LinearLayout::BasesT scaleBases = dotLL.getBases();
      auto &warpBases = scaleBases[kWarp];

      if (OpIdx == 1) {
        for (auto &basis : warpBases) {
          std::reverse(basis.begin(), basis.end());
        }
      }

      auto newLL = LinearLayout({{kReg, basesReg},
                                 {kLane, basesLane},
                                 {kWarp, warpBases},
                                 {kBlock, {}}},
                                {kOuter, kInner});

      // Adjust register-level layout to fill the shape
      SmallVector<int, 2> repOrder = {1, 0};
      auto dotOperandShape = scale.getType().getShape();
      SmallVector<StringAttr> standardOutDims =
          standardOutDimNames(ctx, dotOperandShape.size());
      for (auto d : repOrder) {
        auto outDim = standardOutDims[d];
        auto dimSize = newLL.getOutDimSize(outDim);
        newLL *= LinearLayout::identity1D(dotOperandShape[d] / dimSize, kReg,
                                          outDim);
      }
      Attribute newScaleEncoding = LinearEncodingAttr::get(ctx, newLL);

      auto newScaleType = RankedTensorType::get(
          scale.getType().getShape(), scale.getType().getElementType(),
          newScaleEncoding);
      auto newScale = ConvertLayoutOp::create(rewriter, scale.getLoc(),
                                              newScaleType, scale);
      return newScale;
    };

    auto newAScale = convertScale(aEncLL, aScale, 0);
    auto newBScale = convertScale(bEncLL, bScale, 1);

    DotScaledOp newScaledDot = triton::DotScaledOp::create(
        rewriter, dotOp.getLoc(), newRetType, a, b, newAcc, newAScale,
        newBScale, aElemType, bElemType, dotOp.getFastMath());
    // convert dot instruction
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(),
                                                 newScaledDot->getResult(0));
    return success();
  }
};
} // namespace

static Value promoteOperand(OpBuilder &builder, Location loc, Value operand,
                            Type promotedType) {
  Type tensorPromotedType = cast<RankedTensorType>(operand.getType())
                                .cloneWith(std::nullopt, promotedType);
  Type operandElType =
      cast<RankedTensorType>(operand.getType()).getElementType();
  if (type::isFloat8(operandElType)) {
    return FpToFpOp::create(builder, loc, tensorPromotedType, operand);
  } else if (type::isInt(operandElType)) {
    // ppu1.7
    return arith::ExtSIOp::create(builder, loc, tensorPromotedType, operand);
  }
  return arith::ExtFOp::create(builder, loc, tensorPromotedType, operand);
}

// promote operands of dot op if the existing combination is not natively
// supported.
static void decomposeMixedModeDotOp(ModuleOp mod, int computeCapability) {
  mod.walk([=](DotOp dotOp) -> void {
    auto D = dotOp.getD();
    OpBuilder builder(dotOp);
    Type AElType = dotOp.getA().getType().getElementType();
    Type promoteType;
    PPUMmaEncodingAttr mmaLayout =
        dyn_cast<PPUMmaEncodingAttr>(D.getType().getEncoding());
    if (mmaLayout) {
      bool isNativeFP8 = llvm::isa<Float8E5M2Type, Float8E4M3FNType>(AElType);
      // promote to f16 unless there's hardware support for fp8 operands
      if (!isNativeFP8 || (isNativeFP8 && (mmaLayout.getVersionMajor() == 2 ||
                                           mmaLayout.getVersionMajor() == 3 ||
                                           mmaLayout.getVersionMajor() == 4)))
        return;
      promoteType = builder.getF16Type();
    } else {
      // FMA case.
      Type AElType = dotOp.getA().getType().getElementType();
      Type DElType = D.getType().getElementType();
      if (AElType == DElType)
        return;
      promoteType = DElType;
    }
    Location loc = dotOp.getLoc();
    Value promotedA = promoteOperand(builder, loc, dotOp.getA(), promoteType);
    Value promotedB = promoteOperand(builder, loc, dotOp.getB(), promoteType);
    dotOp.setOperand(0, promotedA);
    dotOp.setOperand(1, promotedB);
  });
}

// Transpose scaled_dot ops that have a scale on lhs.
static void transposeDotOp(DotScaledOp dotOp) {
  OpBuilder builder(dotOp);
  Value lhs = dotOp.getA();
  std::array<int, 2> transOrder = {1, 0};
  Value lhsTransposed = TransOp::create(builder, lhs.getLoc(), lhs, transOrder);
  Value rhs = dotOp.getB();
  Value rhsTransposed = TransOp::create(builder, rhs.getLoc(), rhs, transOrder);
  Value c = dotOp.getC();
  Value cTransposed = TransOp::create(builder, c.getLoc(), c, transOrder);
  Value result = DotScaledOp::create(
      builder, dotOp.getLoc(), cTransposed.getType(), rhsTransposed,
      lhsTransposed, cTransposed, dotOp.getBScale(), dotOp.getAScale(),
      dotOp.getBElemType(), dotOp.getAElemType(), dotOp.getFastMath());
  Operation *transposedResult =
      TransOp::create(builder, result.getLoc(), result, transOrder);
  dotOp.replaceAllUsesWith(transposedResult);
  dotOp.erase();
}

static void transposeDots(ModuleOp m) {
  // TODO: extend to regular dot when it is profitable. For instance when we may
  // want to use rhs from register for mmav3.
  SmallVector<DotScaledOp> toTranspose;
  m.walk([&](DotScaledOp dotOp) -> void {
    if (dotOp.getAScale() == nullptr && dotOp.getBScale() != nullptr)
      toTranspose.push_back(dotOp);
  });
  for (DotScaledOp dotOp : toTranspose) {
    transposeDotOp(dotOp);
  }
}

} // namespace gpu
} // namespace triton

#define GEN_PASS_DEF_TRITONPPUGPUACCELERATEMATMUL
#include "TritonPPUGPUTransforms/Passes.h.inc"

class TritonPPUGPUAccelerateMatmulPass
    : public impl::TritonPPUGPUAccelerateMatmulBase<
          TritonPPUGPUAccelerateMatmulPass> {
public:
  using impl::TritonPPUGPUAccelerateMatmulBase<
      TritonPPUGPUAccelerateMatmulPass>::TritonPPUGPUAccelerateMatmulBase;

  void runOnOperation() override {
    mlir::MLIRContext *context = &getContext();
    mlir::ModuleOp m = getOperation();

    auto computeCapability = getPPUComputeCapability(m);
    // We could do this generically if we manage to improve the heuristics
    // reverted in these two PRs https://github.com/triton-lang/triton/pull/5834
    // https://github.com/triton-lang/triton/pull/5837
    mlir::triton::gpu::transposeDots(m);

    mlir::RewritePatternSet patterns(context);
    constexpr int benefitDefault = 1;
    constexpr int benefitSM120 = 10;
    constexpr int benefitScaledMMAv2 = 10;
    constexpr int benefitWGMMAScaled = 15;

    patterns.add<mlir::triton::gpu::BlockedToMMA>(context, computeCapability,
                                                  benefitDefault);
    patterns.add<mlir::triton::gpu::ScaledBlockedToMMA>(
        context, computeCapability, benefitSM120);
    patterns.add<mlir::triton::gpu::ScaledBlockedToWGMMA>(
        context, computeCapability, benefitWGMMAScaled);
    mlir::triton::gpu::populateDecomposeScaledBlockedPatterns(patterns,
                                                              benefitDefault);
    patterns.add<mlir::triton::gpu::ScaledBlockedToMMAv2>(
        context, computeCapability, benefitScaledMMAv2);

    if (applyPatternsGreedily(m, std::move(patterns)).failed()) {
      signalPassFailure();
    }
    // Now that we have picked the mma type, decompose dot that are not natively
    // supported.
    mlir::triton::gpu::decomposeMixedModeDotOp(m, computeCapability);
  }
};

} // namespace mlir
