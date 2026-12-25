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
#include "Dialect/TritonPPUGPU/Transforms/TMAUtilities.h"
#include "TritonPPUGPUTransforms/Utility.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LLVM.h"
#include "ppu/include/Dialect/TritonPPUGPU/IR/TritonPPUGPUOpInterfaces.cpp.inc"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/Support/ErrorHandling.h"

using namespace mlir::triton::gpu;

namespace mlir {
namespace triton {
namespace ppu_gpu {

// -- WarpGroupDotOp --
LogicalResult WarpGroupDotOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  // type is the same as the accumulator
  auto accTy = cast<RankedTensorType>(operands[2].getType());
  inferredReturnTypes.push_back(accTy);

  // verify encodings
  auto aEnc = cast<TensorOrMemDesc>(operands[0].getType()).getEncoding();
  auto bEnc = cast<MemDescType>(operands[1].getType()).getEncoding();
  auto retEnc = accTy.getEncoding();
  if (aEnc) {
    assert(bEnc);
    Dialect &dialect = aEnc.getDialect();
    auto interface = cast<DialectInferLayoutInterface>(&dialect);
    if (interface->inferDotOpEncoding(aEnc, 0, retEnc, location).failed())
      return failure();
    if (interface->inferDotOpEncoding(bEnc, 1, retEnc, location).failed())
      return failure();
  }
  return success();
}

LogicalResult WarpGroupDotOp::verify() {
  auto resTy = getD().getType();
  auto ppummaEnc = dyn_cast<PPUMmaEncodingAttr>(resTy.getEncoding());
  if (!ppummaEnc || !ppummaEnc.isPPU0017Wgmma())
    return emitOpError("WGMMA result must use the PPU0017 MMA layout");

  if (!isa<NVMMASharedEncodingAttr, DotOperandEncodingAttr,
           SharedLinearEncodingAttr>(getA().getType().getEncoding()))
    return emitOpError(
        "WGMMA A operand must have a supported shared or dot layout");
  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(
          getB().getType().getEncoding()))
    return emitOpError("WGMMA B operand must have a supported shared layout");

  auto numWarps = gpu::lookupNumWarps(getOperation());
  if (numWarps % 4)
    return emitOpError("WGMMA requires num_warps to be divisible by 4");

  auto retShapePerCTA = getShapePerCTA(resTy);
  int rank = retShapePerCTA.size();
  if (rank != 2)
    return emitOpError("WGMMA result shape must be 2D");
  if (retShapePerCTA[0] % 64 != 0)
    return emitOpError("WGMMA result M dimension must be divisible by 64");
  if (retShapePerCTA[1] % 8 != 0)
    return emitOpError("WGMMA result N dimension must be divisible by 8");

  // Verify MMA version is supported for operands.
  int mmaVersion = ppummaEnc.getVersionMajor();
  if (!supportPPUMMA(getA(), mmaVersion) || !supportPPUMMA(getB(), mmaVersion))
    return emitOpError("unsupported MMA version for the given operands");

  auto aElemTy = getA().getType().getElementType();
  if (getMaxNumImpreciseAcc() < 32 &&
      (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(aElemTy)) &&
      resTy.getElementType().isF32()) {
    return emitOpError("Cannot use F32 as the accumulator element type when "
                       "the max_num_imprecise_acc is less than 32");
  }

  if (auto aTensorTy = dyn_cast<RankedTensorType>(getA().getType())) {
    auto aDotOpEnc = cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
    unsigned kWidth = 32 / aTensorTy.getElementTypeBitWidth();
    if (aDotOpEnc.getKWidth() != kWidth) {
      return emitOpError("in-register LHS operand must have a kWidth of ")
             << kWidth << " but got " << aDotOpEnc.getKWidth();
    }
  }

  return success();
}

void WarpGroupDotOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  auto &a = getAMutable();
  auto &b = getBMutable();
  if (isa<MemDescType>(a.get().getType()))
    effects.push_back(makeShared<MemoryEffects::Read>(&a, SharedKind::Async));
  if (isa<MemDescType>(b.get().getType()))
    effects.push_back(makeShared<MemoryEffects::Read>(&b, SharedKind::Async));
}

bool WarpGroupDotOp::needsPartialAccumulator() {
  const auto &a = getA();
  const auto &d = getD();
  auto aTensorTy = cast<triton::gpu::TensorOrMemDesc>(a.getType());
  auto aElTy = cast<triton::gpu::TensorOrMemDesc>(a.getType()).getElementType();
  bool isFP8 = llvm::isa<Float8E5M2Type, Float8E4M3FNType, Float8E5M2FNUZType,
                         Float8E4M3FNUZType>(aElTy);
  bool accFP32 =
      cast<triton::gpu::TensorOrMemDesc>(d.getType()).getElementType().isF32();
  uint32_t maxNumImpreciseAcc = getMaxNumImpreciseAcc();
  return isFP8 && accFP32 && maxNumImpreciseAcc <= aTensorTy.getShape()[1];
}

// -- WarpGroupDotScaledOp --
LogicalResult WarpGroupDotScaledOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  // type is the same as the accumulator
  auto accTy = cast<RankedTensorType>(operands[2].getType());
  inferredReturnTypes.push_back(accTy);

  auto aEnc = cast<MemDescType>(operands[0].getType()).getEncoding();
  auto bEnc = cast<MemDescType>(operands[1].getType()).getEncoding();
  auto retEnc = accTy.getEncoding();
  if (aEnc) {
    assert(bEnc);
    Dialect &dialect = aEnc.getDialect();
    auto interface = cast<DialectInferLayoutInterface>(&dialect);
    if (interface->inferDotOpEncoding(aEnc, 0, retEnc, location).failed())
      return failure();
    if (interface->inferDotOpEncoding(bEnc, 1, retEnc, location).failed())
      return failure();
  }
  return success();
}

LogicalResult WarpGroupDotScaledOp::verify() {
  auto resTy = getD().getType();
  auto ppummaEnc = dyn_cast<PPUMmaEncodingAttr>(resTy.getEncoding());
  if (!ppummaEnc || !ppummaEnc.isPPU0017Wgmma())
    return emitOpError("WGMMA result must use the PPU0017 MMA layout");

  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(
          getA().getType().getEncoding()))
    return emitOpError(
        "WGMMA scaled A operand must have a supported shared layout");
  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(
          getB().getType().getEncoding()))
    return emitOpError(
        "WGMMA scaled B operand must have a supported shared layout");

  auto numWarps = gpu::lookupNumWarps(getOperation());
  if (numWarps % 4)
    return emitOpError("WGMMA requires num_warps to be divisible by 4");

  auto retShapePerCTA = getShapePerCTA(resTy);
  int rank = retShapePerCTA.size();
  if (rank != 2)
    return emitOpError("WGMMA result shape must be 2D");
  if (retShapePerCTA[0] % 64 != 0)
    return emitOpError("WGMMA result M dimension must be divisible by 64");
  if (retShapePerCTA[1] % 8 != 0)
    return emitOpError("WGMMA result N dimension must be divisible by 8");

  int mmaVersion = ppummaEnc.getVersionMajor();
  if (!supportPPUMMA(getA(), mmaVersion) || !supportPPUMMA(getB(), mmaVersion))
    return emitOpError("unsupported MMA version for the given operands");

  return success();
}

void WarpGroupDotScaledOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.push_back(
      makeShared<MemoryEffects::Read>(&getAMutable(), SharedKind::Async));
  effects.push_back(
      makeShared<MemoryEffects::Read>(&getBMutable(), SharedKind::Async));
}

bool WarpGroupDotScaledOp::needsPartialAccumulator() { return false; }

bool WarpGroupDotScaledOp::verifyDims() {
  auto aShape = this->getA().getType().getShape();
  auto bShape = this->getB().getType().getShape();

  auto aKdim = aShape[aShape.size() - 1];
  auto bKdim = bShape[aShape.size() - 2];
  // FP4 operands are packed, so the K dim in storage is halved
  if (this->getAType() == ScaleDotElemType::E2M1)
    aKdim *= 2;
  if (this->getBType() == ScaleDotElemType::E2M1)
    bKdim *= 2;

  return aKdim == bKdim;
}

// -- WarpGroupDotWaitOp --
LogicalResult WarpGroupDotWaitOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  for (Value operand : operands)
    inferredReturnTypes.push_back(operand.getType());
  return success();
}

LogicalResult WarpGroupDotWaitOp::verify() {
  if (getOperands().empty())
    return emitOpError("expected to be waiting on at least one dependency");
  return success();
}

// -- InitBarrierOp --
LogicalResult InitBarrierOp::verify() {
  if (getCount() < 1)
    return emitOpError("count must be greater than or equal to 1");
  auto barrierTy = cast<MemDescType>(getAlloc().getType());
  // We cannot place cluster barriers inside warp-specialize regions, and we
  // need to place a relaxed cluster barrier between barrier.init and the first
  // barrier use.
  bool crossCTA = barrierTy.getShape()[0] != gpu::lookupNumCTAs(getOperation());
  if (crossCTA &&
      getOperation()->getParentOfType<mlir::triton::gpu::WarpSpecializeOp>())
    return emitOpError("cannot be used inside `ttg.warp_specialize`");
  return success();
}

TypedValue<MemDescType> InitBarrierOp::getBarrier() { return getAlloc(); }

// -- InvalBarrierOp --
LogicalResult InvalBarrierOp::verify() { return success(); }

TypedValue<MemDescType> InvalBarrierOp::getBarrier() { return getAlloc(); }

// -- BarrierExpectOp --
LogicalResult BarrierExpectOp::verify() { return success(); }

TypedValue<MemDescType> BarrierExpectOp::getBarrier() { return getAlloc(); }

// -- WaitBarrierOp --
LogicalResult WaitBarrierOp::verify() { return success(); }

TypedValue<MemDescType> WaitBarrierOp::getBarrier() { return getAlloc(); }

// -- ArriveBarrierOp --
LogicalResult ArriveBarrierOp::verify() {
  if (getCount() < 1)
    return emitOpError("count must be greater than or equal to 1");
  return success();
}

TypedValue<MemDescType> ArriveBarrierOp::getBarrier() { return getAlloc(); }

bool AsyncTMAReduceOp::isSupportedReduceKind(DescriptorReduceKind kind,
                                             Type elementType) {
  bool isInt32 = elementType.isInteger(32);
  bool isInt32Or64 = isInt32 || elementType.isInteger(64);
  bool isNotSignedInt64 =
      elementType.isInteger(64) && !elementType.isSignedInteger();
  bool isF16OrBF16 = elementType.isF16() || elementType.isBF16();
  switch (kind) {
  case DescriptorReduceKind::ADD:
    return isInt32 || isNotSignedInt64 || elementType.isF32() || isF16OrBF16;
  case DescriptorReduceKind::MIN:
  case DescriptorReduceKind::MAX:
    return isInt32Or64 || isF16OrBF16;
  case DescriptorReduceKind::AND:
  case DescriptorReduceKind::OR:
  case DescriptorReduceKind::XOR:
    return isInt32Or64;
  case DescriptorReduceKind::INC:
  case DescriptorReduceKind::DEC:
    return false;
  }
  llvm_unreachable("unknown descriptor reduce kind");
}

LogicalResult AsyncTMAReduceOp::verify() {
  Type elementType = getDesc().getType().getElementType();
  if (!isSupportedReduceKind(getKind(), elementType))
    return emitOpError("unsupported reduce kind ")
           << stringifyDescriptorReduceKind(getKind()) << " for element type "
           << elementType;
  return success();
}

// -- AsyncTMACopyGlobalToLocalOp --
LogicalResult AsyncTMACopyGlobalToLocalOp::verify() {
  if (getCoord().size() < 1 || getCoord().size() > 5)
    return emitOpError("TMA copies must have between 1 and 5 coordinates");
  if (!getResult().getType().getMutableMemory())
    return emitOpError("Cannot store into immutable memory");
  if (!isa<NVMMASharedEncodingAttr>(getResult().getType().getEncoding()))
    return emitOpError("TMA result must have NVMMA shared layout");
  if (getMulticast() && !hasCGABroadcast(getResult().getType()))
    return emitOpError(
        "multicast requires the shared layout to broadcast across CTAs");
  return success();
}

// -- AsyncTMAGatherOp --
LogicalResult AsyncTMAGatherOp::verify() {

  triton::gpu::MemDescType resultType = getResult().getType();
  if (!resultType.getMutableMemory())
    return emitOpError("cannot store into immutable memory");
  return triton::verifyGatherScatterOp(
      *this, getDesc().getType().getSignlessBlockType(), resultType,
      getXOffsets().getType());
}

// -- AsyncTMAScatter --
LogicalResult AsyncTMAScatterOp::verify() {
  return triton::verifyGatherScatterOp(
      *this, getDesc().getType().getSignlessBlockType(), getSrc().getType(),
      getXOffsets().getType());
}

static LogicalResult verifyClusterIsMultiCTA(Operation *op) {
  int numCTAs = triton::gpu::lookupNumCTAs(op);
  if (numCTAs <= 1)
    return op->emitOpError("requires ttg.num-ctas > 1");
  return success();
}

LogicalResult FenceMBarrierInitReleaseClusterOp::verify() {
  return verifyClusterIsMultiCTA(getOperation());
}

LogicalResult ClusterBarrierOp::verify() {
  if (failed(verifyClusterIsMultiCTA(getOperation())))
    return failure();
  auto func = getOperation()->getParentOfType<FunctionOpInterface>();
  if (!func)
    return emitOpError("must be inside a kernel function");
  if (triton::isKernel(func))
    return success();
  // Inlineable Triton helpers are verified before the inliner moves their
  // bodies into the kernel.
  if (auto tritonFunc = dyn_cast<triton::FuncOp>(func.getOperation())) {
    auto noinline = tritonFunc->getAttrOfType<BoolAttr>("noinline");
    if (!noinline || !noinline.getValue())
      return success();
  }
  return emitOpError("must be inside a kernel function");
}

Value BarrierExpectOp::getPredicateOperand() { return getPred(); }

void BarrierExpectOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type BarrierExpectOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

Value WaitBarrierOp::getPredicateOperand() { return getPred(); }

void WaitBarrierOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type WaitBarrierOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

Value ArriveBarrierOp::getPredicateOperand() { return getPred(); }

void ArriveBarrierOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type ArriveBarrierOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

Value AsyncTMACopyGlobalToLocalOp::getPredicateOperand() { return getPred(); }

void AsyncTMACopyGlobalToLocalOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type AsyncTMACopyGlobalToLocalOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

Value AsyncTMAGatherOp::getPredicateOperand() { return getPred(); }

void AsyncTMAGatherOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type AsyncTMAGatherOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

LogicalResult TensormapCreateOp::verify() {
  auto rank = getBoxDim().size();
  if (getGlobalDim().size() != rank) {
    return emitError("Rank mismatch for global dim. Got ")
           << getGlobalDim().size() << " but expected " << rank;
  }
  if (getGlobalStride().size() + 1 != rank) {
    return emitError("Rank mismatch for global stride. Got ")
           << getGlobalStride().size() << " but expected " << rank - 1;
  }
  if (getElementStride().size() != rank) {
    return emitError("Rank mismatch for element stride. Got ")
           << getElementStride().size() << " but expected " << rank;
  }
  return success();
}

TMAMulticastMaskEncoding getTMAMulticastMaskEncoding(int numCTAs,
                                                     uint16_t broadcastBits) {
  int blockBits = llvm::Log2_32(numCTAs);
  uint32_t fixedBits = (~broadcastBits) & (numCTAs - 1);
  uint32_t pattern = 1;
  for (int i = 0; i < blockBits; ++i) {
    if ((fixedBits & (1u << i)) == 0)
      pattern |= (pattern << (1u << i));
  }
  return {fixedBits, pattern};
}

} // namespace ppu_gpu
} // namespace triton
} // namespace mlir

//  #define GET_OP_CLASSES
//  #include "ppu/include/Dialect/TritonPPUGPU/IR/Ops.cpp.inc"
