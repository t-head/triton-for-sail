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
 #include "TritonPPUGPUTransforms/Utility.h"
 #include "mlir/IR/Builders.h"
 #include "mlir/IR/BuiltinTypes.h"
 #include "mlir/IR/Diagnostics.h"
 #include "mlir/Support/LLVM.h"
 #include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
 #include "triton/Dialect/TritonGPU/IR/Attributes.h"
 #include "triton/Dialect/TritonGPU/IR/Dialect.h"
 #include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
 #include "triton/Dialect/TritonGPU/Transforms/Utility.h"
 #include "ppu/include/Dialect/TritonPPUGPU/Transforms/TMAUtilities.h"
 #include "llvm/Support/ErrorHandling.h"
 
 using namespace mlir::triton::gpu;
 
 namespace mlir {
 namespace triton {
 namespace ppu_gpu {
 
 // -- WarpGroupDotOp --
 LogicalResult WarpGroupDotOp::inferReturnTypes(
     MLIRContext *context, std::optional<Location> location, ValueRange operands,
     DictionaryAttr attributes, OpaqueProperties properties, RegionRange regions,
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
     return emitOpError("WGMMA result layout must be PPU0017 NVMMA");
 
   if (!isa<NVMMASharedEncodingAttr, DotOperandEncodingAttr,
            SharedLinearEncodingAttr>(getA().getType().getEncoding()))
     return emitOpError("WGMMA A operand must have NVMMA shared or dot layout");
   if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(
           getB().getType().getEncoding()))
     return emitOpError("WGMMA B operand must have NVMMA shared layout");
 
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
     effects.emplace_back(MemoryEffects::Read::get(), &a, SharedMemory::get());
   if (isa<MemDescType>(b.get().getType()))
     effects.emplace_back(MemoryEffects::Read::get(), &b, SharedMemory::get());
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
 
 bool WarpGroupDotOp::verifyDims() {
   auto aShape = this->getA().getType().getShape();
   auto bShape = this->getB().getType().getShape();
 
   return aShape[aShape.size() - 1] == bShape[aShape.size() - 2];
 }

 // -- WarpGroupDotScaledOp --
LogicalResult WarpGroupDotScaledOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, OpaqueProperties properties, RegionRange regions,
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
    return emitOpError("WGMMA result layout must be PPU0017 NVMMA");

  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(
          getA().getType().getEncoding()))
    return emitOpError(
        "WGMMA scaled A operand must have NVMMA shared layout");
  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(
          getB().getType().getEncoding()))
    return emitOpError(
        "WGMMA scaled B operand must have NVMMA shared layout");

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
  effects.emplace_back(MemoryEffects::Read::get(), &getAMutable(),
                       SharedMemory::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getBMutable(),
                       SharedMemory::get());
  if (!getAScaleMutable().empty())
    effects.emplace_back(MemoryEffects::Read::get(), &getOperation()->getOpOperand(3),
                         SharedMemory::get());
  if (!getBScaleMutable().empty())
    effects.emplace_back(MemoryEffects::Read::get(), &getOperation()->getOpOperand(4),
                         SharedMemory::get());
}

bool WarpGroupDotScaledOp::needsPartialAccumulator() {
  return false;
}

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
     DictionaryAttr attributes, OpaqueProperties properties, RegionRange regions,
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
   if (failed(verifyBarrierType(*this, getAlloc().getType())))
     return failure();
   if (getCount() < 1)
     return emitOpError("count must be greater than or equal to 1");
   return success();
 }
 
 // -- InvalBarrierOp --
 LogicalResult InvalBarrierOp::verify() {
   if (failed(verifyBarrierType(*this, getAlloc().getType())))
     return failure();
   return success();
 }
 
 // -- BarrierExpectOp --
 LogicalResult BarrierExpectOp::verify() {
   if (failed(verifyBarrierType(*this, getAlloc().getType())))
     return failure();
   return success();
 }
 
 // -- WaitBarrierOp --
 LogicalResult WaitBarrierOp::verify() {
   if (failed(verifyBarrierType(*this, getAlloc().getType())))
     return failure();
   return success();
 }
 
 // -- ArriveBarrierOp --
 LogicalResult ArriveBarrierOp::verify() {
   if (failed(verifyBarrierType(*this, getAlloc().getType())))
     return failure();
   if (getCount() < 1)
     return emitOpError("count must be greater than or equal to 1");
   return success();
 }
 
// -- TMA operation verifiers --
 static LogicalResult verifyTMAEncoding(Operation *op, TensorDescInterface desc,
                                        Attribute enc) {
   auto nvmma = dyn_cast<NVMMASharedEncodingAttr>(enc);
   if (!nvmma)
     return op->emitOpError("TMA descriptor must have NVMMA shared layout");
   auto descEnc = dyn_cast_if_present<NVMMASharedEncodingAttr>(
       desc.getBlockType().getEncoding());
   // NOTE: Cannot do descEnc != enc as the encodings may differ in rank for
   // rank-reducing loads
   if (!descEnc || descEnc.getTransposed() != nvmma.getTransposed() ||
       descEnc.getSwizzlingByteWidth() != nvmma.getSwizzlingByteWidth() ||
       descEnc.getElementBitWidth() != nvmma.getElementBitWidth() ||
       descEnc.getFp4Padded() != nvmma.getFp4Padded()) {
     return op->emitOpError("TMA descriptor layout must match shared layout, "
                            "but got descriptor layout ")
            << descEnc << " and shared memory layout " << nvmma;
   }
   if (nvmma.getTransposed())
     return op->emitOpError("TMA descriptor layout must not be transposed");
   return success();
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

 static LogicalResult verifyAsyncTMALoadOp(Operation *op,
                                           TensorDescInterface desc,
                                           TypedValue<MemDescType> barrier,
                                           MemDescType resultType) {
   if (failed(verifyBarrierType(op, barrier.getType())))
     return failure();
   if (!resultType.getMutableMemory())
     return op->emitOpError("cannot store into immutable memory");
   return verifyTMAEncoding(op, desc, resultType.getEncoding());
 }

 static LogicalResult verifyAsyncTMAStoreOp(Operation *op,
                                            TypedValue<TensorDescType> desc,
                                            MemDescType srcType) {
   Attribute srcEnc = srcType.getEncoding();
   // `cp.async.bulk.tensor` to global memory and `cp.reduce.async.bulk.tensor`
   // do not support fp4_padded operands.
   if (isFp4Padded(srcEnc))
     return op->emitOpError("does not support fp4_padded operands");
   return verifyTMAEncoding(op, desc.getType(), srcEnc);
 }

 static LogicalResult verifyAsyncTMACoords(Operation *op, ValueRange coords,
                                           TensorDescInterface desc) {
   unsigned blockRank = desc.getBlockType().getRank();
   // PPU tensor descriptors use TILED mode: coordinates match the block rank.
   if (coords.size() != blockRank) {
     return op->emitOpError("expected ")
            << blockRank << " coordinates, but got " << coords.size();
   }
   if (coords.size() < 1 || coords.size() > 5)
     return op->emitOpError("must have between 1 and 5 coordinates");
   return success();
 }

 static LogicalResult verifyTMAMode(Operation *op, ValueRange offsets) {
   // TILED mode should not have offsets
   if (!offsets.empty())
     return op->emitOpError("TILED mode does not support offsets");
   return success();
 }

 // -- AsyncTMACopyGlobalToLocalOp --
 LogicalResult AsyncTMACopyGlobalToLocalOp::verify() {
   auto descType = getDesc().getType();
   auto descInterface = cast<TensorDescInterface>(descType);
   if (failed(verifyAsyncTMACoords(*this, getCoord(), descInterface)))
     return failure();
   auto resultType = getResult().getType();
   if (failed(verifyDescriptorLoadStoreOp(*this, descType, resultType)))
     return failure();
   if (failed(verifyAsyncTMALoadOp(*this, descInterface, getBarrier(),
                                   resultType)))
     return failure();
   return verifyTMAMode(*this, getOffsets());
 }

 // -- AsyncTMACopyLocalToGlobalOp --
 LogicalResult AsyncTMACopyLocalToGlobalOp::verify() {
   // Store ops only support TILED mode
   if (failed(verifyAsyncTMACoords(*this, getCoord(), getDesc().getType())))
     return failure();
   MemDescType srcType = getSrc().getType();
   if (failed(verifyDescriptorLoadStoreOp(*this, getDesc().getType(), srcType)))
     return failure();
   return verifyAsyncTMAStoreOp(*this, getDesc(), srcType);
 }

 // -- AsyncTMAReduceOp --
 LogicalResult AsyncTMAReduceOp::verify() {
   // Reduce ops only support TILED mode
   if (failed(verifyAsyncTMACoords(*this, getCoord(), getDesc().getType())))
     return failure();
   MemDescType srcType = getSrc().getType();
   if (failed(verifyDescriptorLoadStoreOp(*this, getDesc().getType(), srcType)))
     return failure();
   return verifyAsyncTMAStoreOp(*this, getDesc(), srcType);
 }

 // -- AsyncTMAGatherOp --
 LogicalResult AsyncTMAGatherOp::verify() {
   triton::gpu::MemDescType resultType = getResult().getType();
   if (failed(verifyAsyncTMALoadOp(*this, getDesc().getType(), getBarrier(),
                                   resultType)))
     return failure();
   // `tile::gather4` does not support fp4_padded operands.
   if (isFp4Padded(resultType.getEncoding()))
     return emitOpError("does not support fp4_padded operands");
   return verifyGatherScatterOp(*this,
                               getDesc().getType().getSignlessBlockType(),
                               resultType, getXOffsets().getType());
 }

 // -- AsyncTMAScatter --
 LogicalResult AsyncTMAScatterOp::verify() {
   auto srcType = getSrc().getType();
   if (failed(verifyAsyncTMAStoreOp(*this, getDesc(), srcType)))
     return failure();
   return verifyGatherScatterOp(*this,
                                getDesc().getType().getSignlessBlockType(),
                                srcType, getXOffsets().getType());
 }
 
 } // namespace ppu_gpu
 } // namespace triton
 } // namespace mlir
 
//  #define GET_OP_CLASSES
//  #include "ppu/include/Dialect/TritonPPUGPU/IR/Ops.cpp.inc"
 