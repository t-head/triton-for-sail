#ifndef TRITON_CONVERSION_TRANSFORMS_LLVM_UTILITY_H
#define TRITON_CONVERSION_TRANSFORMS_LLVM_UTILITY_H

/// Utility functions for PPU MMA (matrix multiply-accumulate) support checking.
///
/// Provides both a non-template overload for individual values and a template
/// overload for DotOp / DotScaledOp that validates full compatibility including
/// shape, layout, and element-type constraints per MMA version.

#include "Dialect/PPUGPU/IR/Dialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/Sys/GetEnv.hpp"
#include <type_traits>

namespace mlir {
namespace triton {
using namespace mlir::triton;

bool supportPPUMMA(Value value, int version);

template <typename Dot>
bool supportPPUMMA(Dot op, int version, int computeCapability) {
  auto aElemTy = op.getA().getType().getElementType();
  auto bElemTy = op.getB().getType().getElementType();
  if (version == 3) {
    if constexpr (std::is_same<Dot, DotOp>::value) {
      // integer mma is not supported on ppu1.7
      if (aElemTy.isInteger()) {
        return false;
      }
    }
  }
  if (version == 4) {
    if (triton::tools::getBoolEnv("DISABLE_MMA_V3"))
      return false;
    // integer wgmma is not supported on ppu1.7
    if constexpr (std::is_same<Dot, DotOp>::value) {
      if (aElemTy.isInteger())
        return false;
    }
    auto retType = op.getType();
    RankedTensorType typeA = op.getA().getType();
    int k = typeA.getShape().back();
    // If k size is smaller than the native mma size, we cannot use MMA.
    if (k < 256 / aElemTy.getIntOrFloatBitWidth())
      return false;
    auto retShapePerCTA = mlir::triton::gpu::getShapePerCTA(retType);
    auto rank = retShapePerCTA.size();
    int numWarps = mlir::triton::gpu::lookupNumWarps(op);
    // TODO(Keren): for now, fallback to MMAv2 if handling batch matmul.
    if (rank == 3)
      return false;
    if (!(numWarps % 4 == 0 && retShapePerCTA[rank - 2] % 64 == 0 &&
          retShapePerCTA[rank - 1] % 16 == 0 &&
          (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(aElemTy) ||
           aElemTy.isInteger(8) || aElemTy.isF16() || aElemTy.isBF16() ||
           aElemTy.isF32()))) {
      return false;
    }
    // We cannot use MMA_V3 if we need to accumulate in F32 within the MMA op.
    if constexpr (std::is_same<Dot, DotOp>::value) {
      if (op.getMaxNumImpreciseAcc() < 32 &&
          (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(aElemTy)) &&
          cast<RankedTensorType>(op.getType()).getElementType().isF32()) {
        return false;
      }
    }
  }
  if constexpr (std::is_same<Dot, DotOp>::value) {
    if (aElemTy.isF32() && bElemTy.isF32()) {
      if (op.getInputPrecision() == InputPrecision::IEEE)
        return triton::tools::getBoolEnv("PPU_ENABLE_FP32_MMA");
      return op.getInputPrecision() == InputPrecision::TF32;
    }
  }
  return supportPPUMMA(op.getA(), version) && supportPPUMMA(op.getB(), version);
}

} // namespace triton

} // namespace mlir
#endif
