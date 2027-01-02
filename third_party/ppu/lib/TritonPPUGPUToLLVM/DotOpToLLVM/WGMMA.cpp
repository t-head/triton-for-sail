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

#include "Dialect/PPUGPU/IR/Dialect.h"
#include "Dialect/TritonPPUGPU/IR/Dialect.h"
#include "MMAHelpers.h"
#include "TritonPPUGPUToLLVM/TIXAsmFormat.h"
#include "Utility.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Support/LLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Tools/Sys/GetEnv.h"
#include <cmath>
#include <numeric>

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::ppu;

using ::mlir::LLVM::getSharedMemoryObjectFromStruct;
using ::mlir::triton::gpu::getShapePerCTA;
using ::mlir::triton::gpu::MemDescType;
using ::mlir::triton::gpu::PPUMmaEncodingAttr;
using ::mlir::triton::gpu::SharedEncodingTrait;

namespace {

triton::ppugpu::WGMMAEltType getMmaRetType(Value d) {
  auto dTy = cast<RankedTensorType>(d.getType()).getElementType();
  if (dTy.isF32()) {
    return triton::ppugpu::WGMMAEltType::f32;
  } else if (dTy.isF16()) {
    return triton::ppugpu::WGMMAEltType::f16;
  } else if (dTy.isInteger(32)) {
    return triton::ppugpu::WGMMAEltType::s32;
  } else {
    llvm::report_fatal_error("Unsupported mma result type found");
  }
}

triton::ppugpu::WGMMAEltType getMmaOperandType(Value a, bool allowTF32) {
  auto aTy = cast<triton::gpu::TensorOrMemDesc>(a.getType()).getElementType();
  if (aTy.isF16()) {
    return triton::ppugpu::WGMMAEltType::f16;
  } else if (aTy.isBF16()) {
    return triton::ppugpu::WGMMAEltType::bf16;
  } else if (aTy.isF32() && allowTF32) {
    return triton::ppugpu::WGMMAEltType::tf32;
  } else if (aTy.isInteger(8)) {
    return triton::ppugpu::WGMMAEltType::e2m1;
  } else if (llvm::isa<Float8E5M2Type>(aTy)) {
    return triton::ppugpu::WGMMAEltType::e5m2;
  } else if (llvm::isa<Float8E4M3FNType>(aTy)) {
    return triton::ppugpu::WGMMAEltType::e4m3;
  } else {
    llvm::report_fatal_error("Unsupported mma operand type found");
  }
}

triton::ppugpu::WGMMAScaleType getMmaScaleType(Value a, bool allowTF32) {
  auto aTy = cast<triton::gpu::TensorOrMemDesc>(a.getType()).getElementType();
  if (llvm::isa<Float8E4M3FNType>(aTy)) {
    return triton::ppugpu::WGMMAScaleType::ue4m3;
  } else if (llvm::isa<Float8E8M0FNUType>(aTy) || aTy.isInteger(8)) {
    return triton::ppugpu::WGMMAScaleType::ue8m0;
  } else {
    llvm::report_fatal_error("Unsupported mma operand type found");
  }
}

// Return a vector of Value of the accumulator start at startIndex and pack the
// values into 32bits in case the accumulator is fp16.
//
// `elements` contains all loaded register values for operand A.
// This consists of operand A for possibly multiple wgmma instructions.
// For each wgmma, each warp in a warp group feeds a single "warp matrix"
// Each warp matrix consists of 2x2 "quads".
// Each thread holds several elements in each quad. Right before a wgmma,
// the sum of bitwidth of
// the elements in each quad should add up to 32.
//
// These values are stored unrolled in `elements`.
// The ordering of dimensions is as follows:
// batch (only 1 batch for PPU0017 currently)
// matM (m-index of the "warp matrix")
// matK (k-index of the "warp matrix")
// quadK (k-index of the "quad" in the core matrix)
// quadM (m-index of the "quad" in the core matrix)
// vecIdx (index of the element in the quad; this is always along the k-dim)
//
// This ordering is decided when a tensor in DotOpEnc is lowered into llvm.
// For WGMMA this happens in both SharedToDotOperand and MMAToDotOperand.
// Thus, both lowerings must obey this above ordering for the below code to be
// correct.
llvm::SmallVector<Value> loadReg(ConversionPatternRewriter &rewriter,
                                 Location loc,
                                 const SmallVector<Value> &elements,
                                 int startIndex, int numElements,
                                 Operation *insertBefore) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(insertBefore);

  if (!elements[0].getType().isIntOrFloat() ||
      elements[0].getType().getIntOrFloatBitWidth() >= 32) {
    llvm::SmallVector<Value> mmaOut(numElements);
    for (int i = 0; i < numElements; ++i)
      mmaOut[i] = elements[startIndex + i];
    return mmaOut;
  }
  Type elementType = elements[0].getType();
  int numElemsPer32Bits = 32 / elementType.getIntOrFloatBitWidth();

  // For FP16 and BF16 we need to pack accumulator into 32-bit integers.
  int num32BitValues = numElements / numElemsPer32Bits;
  llvm::SmallVector<Value> mmaOut(num32BitValues);
  Type packTy = vec_ty(elementType, numElemsPer32Bits);
  for (int i = 0; i < num32BitValues; ++i) {
    Value pack = LLVM::UndefOp::create(rewriter, loc, packTy);
    for (int j = 0; j < numElemsPer32Bits; ++j) {
      Value element = elements[startIndex + i * numElemsPer32Bits + j];
      pack = b.insert_element(packTy, pack, element, b.i32_val(j));
    }
    pack = b.bitcast(pack, rewriter.getIntegerType(32));
    mmaOut[i] = pack;
  }
  return mmaOut;
}

// If the accumulator is fp16 unpack it from 32-bit integers.
SmallVector<Value> unpackAccumulator(ConversionPatternRewriter &rewriter,
                                     Location loc,
                                     const SmallVector<Value> &packed,
                                     RankedTensorType tensorTy) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  if (!tensorTy.getElementType().isF16())
    return packed;
  // For fp16 the accumulator is pack into 32-bit integers so we need to unpack
  // it.
  SmallVector<Value> results;
  for (Value elem : packed) {
    elem = b.bitcast(elem, vec_ty(rewriter.getF16Type(), 2));
    results.push_back(
        b.extract_element(rewriter.getF16Type(), elem, b.i32_val(0)));
    results.push_back(
        b.extract_element(rewriter.getF16Type(), elem, b.i32_val(1)));
  }
  return results;
}

static Value faddAccumulate(ConversionPatternRewriter &rewriter, Location loc,
                            Value a, Value b) {
  int numEl = cast<LLVM::LLVMStructType>(a.getType()).getBody().size();
  Value newStruct = LLVM::UndefOp::create(rewriter, loc, a.getType());
  for (int i = 0; i < numEl; ++i) {
    Value lhs = LLVM::ExtractValueOp::create(rewriter, loc, a, i);
    Value rhs = LLVM::ExtractValueOp::create(rewriter, loc, b, i);
    Value add = LLVM::FAddOp::create(rewriter, loc, lhs, rhs);
    newStruct = LLVM::InsertValueOp::create(rewriter, loc, newStruct, add, i);
  }
  return newStruct;
}

static SmallVector<Value> emitWait(ConversionPatternRewriter &rewriter,
                                   Location loc, SmallVector<Value> acc,
                                   int pendings) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  SmallVector<Type> types(acc.size(), acc[0].getType());
  auto structTy =
      LLVM::LLVMStructType::getLiteral(rewriter.getContext(), types);
  Value llvmStruct = LLVM::UndefOp::create(rewriter, loc, structTy);
  int i = 0;
  for (Value v : acc) {
    llvmStruct = b.insert_val(structTy, llvmStruct, v, i++);
  }
  Value res = triton::ppugpu::WGMMAWaitGroupOp::create(rewriter, loc,
                                                       llvmStruct, pendings);
  SmallVector<Value> results;
  for (int i = 0; i < acc.size(); ++i) {
    results.push_back(b.extract_val(types[0], res, i));
  }
  return results;
}

LogicalResult convertDot(const LLVMTypeConverter *typeConverter,
                         ConversionPatternRewriter &rewriter, Location loc,
                         Operation *op, Value a, Value b, Value c, Value d,
                         Value useCOperand, Value loadedA, Value loadedB,
                         Value loadedC, bool allowTF32,
                         bool needsPartialAccumulator,
                         uint32_t maxNumImpreciseAcc, bool sync, Value thread) {
  auto tb = TritonLLVMOpBuilder(loc, rewriter);
  auto aTensorTy = cast<triton::gpu::TensorOrMemDesc>(a.getType());
  auto bTensorTy = cast<triton::gpu::MemDescType>(b.getType());
  auto dTensorTy = cast<RankedTensorType>(d.getType());
  bool aInShared = isa<SharedEncodingTrait>(aTensorTy.getEncoding());
  auto mmaEncoding = cast<PPUMmaEncodingAttr>(dTensorTy.getEncoding());
  std::optional<SharedMemoryObject> smemObjA;
  Value baseA;
  if (aInShared) {
    baseA = getOffsetedBase(loadedA, cast<MemDescType>(aTensorTy),
                            typeConverter, rewriter, loc);
  }
  auto baseB = getOffsetedBase(loadedB, cast<MemDescType>(bTensorTy),
                               typeConverter, rewriter, loc);
  auto dShapePerCTA = getShapePerCTA(dTensorTy);
  auto instrMNK = mmaEncoding.getInstrShape();
  auto accSize = 2 * (instrMNK[1] / 4);
  unsigned M = 4 * instrMNK[0];
  unsigned N = instrMNK[1];
  unsigned K = instrMNK[2];
  bool zeroAcc = isZeroConst(c);
  auto warpSize = mmaEncoding.getWarpsPerCTA();
  auto shapePerCTATile = SmallVector<unsigned>{instrMNK[0] * warpSize[0],
                                               instrMNK[1] * warpSize[1]};
  unsigned mmaSizeM = shapePerCTATile[0];
  unsigned mmaSizeN = shapePerCTATile[1];
  unsigned mmaSizeK = instrMNK[2];
  int numRepM = ceil<unsigned>(dShapePerCTA[0], mmaSizeM);
  int numRepN = ceil<unsigned>(dShapePerCTA[1], mmaSizeN);
  int numRepK = ceil<unsigned>(aTensorTy.getShape()[1], mmaSizeK);
  DotOpMmaSmemLoader aLoader;
  SmallVector<Value> structA;
  auto warpGroups = {warpSize[0] / 4, warpSize[1]};
  bool transA = false;
  if (aInShared) {
    aLoader =
        DotOpMmaSmemLoader::build(loc, rewriter, cast<MemDescType>(aTensorTy),
                                  baseA, {M, K}, 0, 4, false, dTensorTy);
    transA = aLoader.getDescriptor().transposed;
  } else {
    structA = unpackTensorElements(loc, loadedA, rewriter, aTensorTy);
  }
  DotOpMmaSmemLoader bLoader = DotOpMmaSmemLoader::build(
      loc, rewriter, bTensorTy, baseB, {K, N}, 1, 4, false, dTensorTy);
  bool transB = !bLoader.getDescriptor().transposed;

  auto fc = unpackTensorElements(loc, loadedC, rewriter, dTensorTy);

  triton::ppugpu::WGMMAEltType eltTypeC = getMmaRetType(d);
  triton::ppugpu::WGMMAEltType eltTypeA = getMmaOperandType(a, allowTF32);
  triton::ppugpu::WGMMAEltType eltTypeB = getMmaOperandType(b, allowTF32);

  triton::ppugpu::WGMMALayout layoutA = transA
                                            ? triton::ppugpu::WGMMALayout::col
                                            : triton::ppugpu::WGMMALayout::row;
  triton::ppugpu::WGMMALayout layoutB = transB
                                            ? triton::ppugpu::WGMMALayout::row
                                            : triton::ppugpu::WGMMALayout::col;

  auto func = op->getParentOfType<LLVM::LLVMFuncOp>();
  Operation *startSequence = NVVM::WgmmaFenceAlignedOp::create(rewriter, loc);
  SmallVector<Value> mmaResults;
  for (int m = 0; m < numRepM; ++m) {
    for (int n = 0; n < numRepN; ++n) {
      llvm::SmallVector<Value> mmaOut =
          loadReg(rewriter, loc, fc, (m * numRepN + n) * accSize, accSize,
                  startSequence);
      llvm::SmallVector<Type> elemTypes;
      for (Value accEl : mmaOut)
        elemTypes.push_back(accEl.getType());
      auto accTy =
          LLVM::LLVMStructType::getLiteral(rewriter.getContext(), elemTypes);
      Value d;
      Value useC = tb.i1_val(0);
      if (!zeroAcc) {
        d = packLLElements(loc, typeConverter, mmaOut, rewriter, accTy);
        useC = tb.i1_val(1);
      }
      if (useCOperand)
        useC = tb.and_(useC, useCOperand);
      uint32_t numLowPrecisionAcc = 0;
      Value partialAcc;
      for (int k = 0; k < numRepK; ++k) {
        Value a;
        if (aInShared) {
          a = aLoader.smemLoad(m * mmaSizeM, k * mmaSizeK, rewriter, loc);
        } else {
          auto aDotOpEnc =
              cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
          assert(aDotOpEnc.getKWidth() ==
                 32 / aTensorTy.getElementTypeBitWidth());

          unsigned regASize = (instrMNK[0] * instrMNK[2]) / 32;
          llvm::SmallVector<Value> regA =
              loadReg(rewriter, loc, structA, (m * numRepK + k) * regASize,
                      regASize, startSequence);
          // Emit "dummy" mov instructions for the register operand. The
          // expectation is that there is a wait_group op before this WGMMA op
          // which waits for the same WGMMA op issued in the previous iteration
          // to finish. By inserting a mov instruction between such wait and the
          // WGMMA, we can safely overlap transformations on the A operand with
          // the previous-iteration WGMMA still in flight.
          for (Value &regAVal : regA) {
            OpBuilder::InsertionGuard guard(rewriter);
            rewriter.setInsertionPoint(startSequence);
            Type regTy = regAVal.getType();
            if (!regTy.isIntOrFloat() || regTy.getIntOrFloatBitWidth() != 32) {
              return mlir::emitError(loc, "unsupported WGMMA A register type ")
                     << regTy;
            }

            Value movIn = regTy.isInteger(32)
                              ? regAVal
                              : tb.bitcast(regAVal, rewriter.getI32Type());

            TIXBuilder tixBuilder;
            auto *dstOpr = tixBuilder.newOperand("=r");
            auto *srcOpr = tixBuilder.newOperand(movIn, "r");
            tixBuilder.create("mov")->o("b32")(dstOpr, srcOpr);
            Value movedReg =
                tixBuilder.launch(rewriter, loc, rewriter.getI32Type());
            regAVal =
                regTy.isInteger(32) ? movedReg : tb.bitcast(movedReg, regTy);
          }
          auto regATy = LLVM::LLVMStructType::getLiteral(
              rewriter.getContext(),
              SmallVector<Type>(regA.size(), regA[0].getType()));
          a = packLLElements(loc, typeConverter, regA, rewriter, regATy);
        }
        auto b = bLoader.smemLoad(k * mmaSizeK, n * mmaSizeN, rewriter, loc);
        numLowPrecisionAcc += K;
        // If using native accumulation would cause use to do more low precion
        // accumulation than allowed do a separate allocation.
        bool requireAddAccumulator =
            needsPartialAccumulator &&
            (numLowPrecisionAcc >= maxNumImpreciseAcc || k == numRepK - 1);
        Value mmaAcc = needsPartialAccumulator ? partialAcc : d;
        mmaAcc = triton::ppugpu::WGMMAOp::create(
            rewriter, loc, accTy, a, b, useC, mmaAcc, M, N, K, eltTypeC,
            eltTypeA, eltTypeB, layoutA, layoutB);
        useC = tb.i1_val(1);
        if (needsPartialAccumulator)
          partialAcc = mmaAcc;
        else
          d = mmaAcc;
        // If we need accumulate separately to have higher precision, insert
        // adds.
        if (requireAddAccumulator) {
          d = d ? faddAccumulate(rewriter, loc, d, partialAcc) : partialAcc;
          numLowPrecisionAcc = 0;
          partialAcc = Value();
        }
      }
      auto acc = unpackLLElements(loc, d, rewriter);
      for (int i = 0; i < acc.size(); ++i) {
        mmaResults.push_back(acc[i]);
      }
    }
  }
  NVVM::WgmmaGroupSyncAlignedOp::create(rewriter, loc);

  if (sync)
    mmaResults = emitWait(rewriter, loc, mmaResults, 0);

  SmallVector<Value> results =
      unpackAccumulator(rewriter, loc, mmaResults, dTensorTy);

  // replace with new packed result
  auto res =
      packTensorElements(loc, typeConverter, results, rewriter, dTensorTy);
  rewriter.replaceOp(op, res);
  return success();
}
} // namespace

LogicalResult convertPPUWGMMA(triton::ppu_gpu::WarpGroupDotOp op,
                              triton::ppu_gpu::WarpGroupDotOp::Adaptor adaptor,
                              const LLVMTypeConverter *typeConverter,
                              ConversionPatternRewriter &rewriter,
                              Value thread) {
  auto AEnc = op.getA().getType().getEncoding();
  auto BEnc = op.getB().getType().getEncoding();
  return convertDot(typeConverter, rewriter, op.getLoc(), op.getOperation(),  //
                    op.getA(), op.getB(), op.getC(), op.getD(), op.getUseC(), //
                    adaptor.getA(), adaptor.getB(), adaptor.getC(),           //
                    op.getInputPrecision() == InputPrecision::TF32,
                    op.needsPartialAccumulator(), op.getMaxNumImpreciseAcc(),
                    !op.getIsAsync(), thread);
}

/// Returns the total K-dimension size in bytes for operand A of a block-scaled
/// wgmma operation.  Handles all element widths (fp4, fp8, fp16, …) directly
/// via the element bit-width, so the packed storage layout is accounted for.
int getKBytes(triton::ppu_gpu::WarpGroupDotScaledOp op) {
  auto shapeA = op.getA().getType().getShape();
  return op.getA().getType().getElementType().getIntOrFloatBitWidth() / 8 *
         shapeA[1];
}

/// For WGMMA-133 (1.33 block-scale) mode, split the K dimension into chunks of
/// 48B + 48B + 32B == 128B.  Expressed in elements that is {96,96,64} for fp4
/// (two elements per byte) and {48,48,32} for fp8.
///
/// Examples (fp4, scaleVecMode=4): 128B  -> mma[96,96,64]  scale[6,6,4]
/// Examples (fp4, scaleVecMode=2): 128B  -> mma[96,96,64]  scale[3,3,2]
/// Examples (fp8, scaleVecMode=1): 128B  -> mma[48,48,32]  scale[2,2,1]
/// Examples (fp8, scaleVecMode=1): 256B  -> mma[48,48,32,48,48,32]
struct WGMMA133Chunks {
  // All vectors are indexed by chunk and hold `3 * numUnits` entries.
  SmallVector<unsigned> mmaK;     // wgmma K of the chunk, in elements
  SmallVector<unsigned> scaleK;   // scale elements the chunk reads
  SmallVector<unsigned> scaleOff; // offset of those scale elements along K
  SmallVector<unsigned> byteId;   // scale byte-id operand of the chunk
  unsigned scaleSizeK = 0;        // total scale elements along K
  unsigned numUnits = 0;          // number of 128-byte units
};

static WGMMA133Chunks getWGMMAKChunks(unsigned kBytes,
                                      triton::ppugpu::WGMMAEltType ty,
                                      int scaleVecMode) {
  const bool isFp4 = ty == triton::ppugpu::WGMMAEltType::e2m1;
  const unsigned svm = scaleVecMode;
  // 48B + 48B + 32B, in elements.
  SmallVector<unsigned, 3> mmaPerUnit{48, 48, 32};
  // The second chunk of a unit starts half-way into a scale element; for fp8
  // byte-id 3 selects that half.
  SmallVector<unsigned, 3> byteIdPerUnit{0, 3, 0};
  if (isFp4) {
    // fp4 packs two elements per byte, so the same byte split spans twice as
    // many elements and every chunk starts on a scale element boundary.
    mmaPerUnit = {96, 96, 64};
    byteIdPerUnit = {0, 0, 0};
  }
  // A 48B chunk spans 1.5 scale elements, a 32B chunk spans 1.
  SmallVector<unsigned, 3> scalePerUnit{unsigned(ceil(svm * 1.5)),
                                        unsigned(ceil(svm * 1.5)), svm};
  SmallVector<unsigned, 3> scaleOffPerUnit{0u, svm * 3 / 2, svm * 3};
  // Each unit consumes 1.5 + 1.5 + 1 == 4 scale elements per scaleVecMode.
  const unsigned scalePerUnitTotal = 4 * svm;

  WGMMA133Chunks res;
  res.numUnits = kBytes / 128;
  for (unsigned u = 0; u < res.numUnits; ++u) {
    for (unsigned i = 0; i < 3; ++i) {
      res.mmaK.push_back(mmaPerUnit[i]);
      res.scaleK.push_back(scalePerUnit[i]);
      res.scaleOff.push_back(scaleOffPerUnit[i] + u * scalePerUnitTotal);
      res.byteId.push_back(byteIdPerUnit[i]);
    }
  }
  res.scaleSizeK = scalePerUnitTotal * res.numUnits;
  return res;
}

/// Build the WGMMA-133 chunk plan for `op`, or an empty plan (`numUnits==0`)
/// when WGMMA-133 is disabled or not applicable to this operand.  The mode
/// currently requires kBytes to be a power of two and at least 128B; it can be
/// force-disabled via the `DISABLE_WGMMA_133` environment variable.
static WGMMA133Chunks
tryBuildWGMMA133Chunks(triton::ppu_gpu::WarpGroupDotScaledOp op,
                       triton::ppugpu::WGMMAEltType ty, int scaleVecMode) {
  if (mlir::triton::tools::getBoolEnv("DISABLE_WGMMA_133"))
    return {};
  int kBytes = getKBytes(op);
  if (kBytes < 128 || !llvm::isPowerOf2_32(kBytes))
    return {};
  return getWGMMAKChunks(static_cast<unsigned>(kBytes), ty, scaleVecMode);
}

LogicalResult
convertWGMMAScaled(triton::ppu_gpu::WarpGroupDotScaledOp op,
                   triton::ppu_gpu::WarpGroupDotScaledOp::Adaptor adaptor,
                   const LLVMTypeConverter *typeConverter,
                   ConversionPatternRewriter &rewriter, Value thread) {
  auto tb = TritonLLVMOpBuilder(op.getLoc(), rewriter);
  Location loc = op.getLoc();
  auto aTensorTy = cast<triton::gpu::MemDescType>(op.getA().getType());
  auto bTensorTy = cast<triton::gpu::MemDescType>(op.getB().getType());
  auto dTensorTy = cast<RankedTensorType>(op.getD().getType());
  auto aScaleTensorTy = cast<RankedTensorType>(op.getAScale().getType());
  auto mmaEncoding = cast<PPUMmaEncodingAttr>(dTensorTy.getEncoding());
  bool aInShared = isa<SharedEncodingTrait>(aTensorTy.getEncoding());
  Value baseA;
  Value loadedA = adaptor.getA();
  if (aInShared) {
    baseA = getOffsetedBase(adaptor.getA(), aTensorTy, typeConverter, rewriter,
                            loc);
  }
  auto baseB =
      getOffsetedBase(adaptor.getB(), bTensorTy, typeConverter, rewriter, loc);

  // unpack scale tensors - scales are i8 bytes from the lowered scale tensors
  SmallVector<Value> unpackedAScale =
      unpackLLElements(op.getLoc(), adaptor.getAScale(), rewriter);
  SmallVector<Value> unpackedBScale =
      unpackLLElements(op.getLoc(), adaptor.getBScale(), rewriter);

  auto dShapePerCTA = getShapePerCTA(dTensorTy);
  auto instrMNK = mmaEncoding.getInstrShape();
  auto accSize = 2 * (instrMNK[1] / 4);
  unsigned M = 4 * instrMNK[0];
  unsigned N = instrMNK[1];
  unsigned K = instrMNK[2];
  bool zeroAcc = isZeroConst(op.getC());
  auto warpSize = mmaEncoding.getWarpsPerCTA();
  auto shapePerCTATile = SmallVector<unsigned>{instrMNK[0] * warpSize[0],
                                               instrMNK[1] * warpSize[1]};
  auto aScaleShape = aScaleTensorTy.getShape();
  unsigned mmaSizeM = shapePerCTATile[0];
  unsigned mmaSizeN = shapePerCTATile[1];
  unsigned mmaSizeK = instrMNK[2];
  int numRepM = ceil<unsigned>(dShapePerCTA[0], mmaSizeM);
  int numRepN = ceil<unsigned>(dShapePerCTA[1], mmaSizeN);
  int numRepK = ceil<unsigned>(aTensorTy.getShape()[1], mmaSizeK);

  DotOpMmaSmemLoader aLoader;
  SmallVector<Value> structA;
  bool transA = false;
  if (aInShared) {
    aLoader = DotOpMmaSmemLoader::build(loc, rewriter, aTensorTy, baseA, {M, K},
                                        0, 4, false, dTensorTy);
    transA = aLoader.getDescriptor().transposed;
  } else {
    structA = unpackTensorElements(loc, loadedA, rewriter, aTensorTy);
  }
  DotOpMmaSmemLoader bLoader = DotOpMmaSmemLoader::build(
      loc, rewriter, bTensorTy, baseB, {K, N}, 1, 4, false, dTensorTy);
  bool transB = !bLoader.getDescriptor().transposed;

  auto fc = unpackTensorElements(loc, adaptor.getC(), rewriter, dTensorTy);

  triton::ppugpu::WGMMAEltType eltTypeC = getMmaRetType(op.getD());
  triton::ppugpu::WGMMAEltType eltTypeA = getMmaOperandType(op.getA(), false);
  triton::ppugpu::WGMMAEltType eltTypeB = getMmaOperandType(op.getB(), false);
  triton::ppugpu::WGMMAScaleType eltTypeScale =
      getMmaScaleType(op.getAScale(), false);

  triton::ppugpu::WGMMALayout layoutA = transA
                                            ? triton::ppugpu::WGMMALayout::col
                                            : triton::ppugpu::WGMMALayout::row;
  triton::ppugpu::WGMMALayout layoutB = transB
                                            ? triton::ppugpu::WGMMALayout::row
                                            : triton::ppugpu::WGMMALayout::col;

  // Determine scaleVecMode, scaleVec enum and instruction string suffix
  int scaleVecMode;
  ppugpu::WGMMAScaleVec scaleVec;
  if (eltTypeA == triton::ppugpu::WGMMAEltType::e5m2 ||
      eltTypeA == triton::ppugpu::WGMMAEltType::e4m3) {
    scaleVecMode = 1;
    scaleVec = ppugpu::WGMMAScaleVec::vec1x;
  } else if (eltTypeA == triton::ppugpu::WGMMAEltType::e2m1) {
    scaleVecMode = aScaleShape[1] / (aTensorTy.getShape()[1] / K);
    if (scaleVecMode == 4) {
      scaleVec = ppugpu::WGMMAScaleVec::vec4x;
    } else if (scaleVecMode == 2) {
      scaleVec = ppugpu::WGMMAScaleVec::vec2x;
    }
  } else {
    llvm_unreachable("Unsupported scale element type");
  }

  // 1.33 block-scale wgmma.  When active, K is split into 128-byte units and
  // each unit is further split into 48+48+32 byte chunks (in elements:
  // {48,48,32} for fp8, {96,96,64} for fp4).  A no-op empty plan is returned
  // when the mode is disabled or not applicable.
  // e.g. k256 fp4 scalevec4x: mmaK=[96,96,64] scaleK=[6,6,4]
  const WGMMA133Chunks chunks133 =
      tryBuildWGMMA133Chunks(op, eltTypeA, scaleVecMode);
  const bool isWgmma133 = chunks133.numUnits > 0;
  const unsigned scaleSizeK = chunks133.scaleSizeK;

  // Determine the number of vregs for scale B data.
  // Formula: floor((N/8 - 1) / 4) + 1; doubled for WGMMA-133 mode.
  int numBScaleRegs = ((static_cast<int>(N) / 8 - 1) / 4) + 1;
  int numAScaleRegs = 1;
  numBScaleRegs = std::max(numBScaleRegs, 1);
  if (isWgmma133) {
    numAScaleRegs *= 2;
    numBScaleRegs *= 2;
  }

  // In WGMMA-133 mode every 128-byte unit contributes exactly three chunks, so
  // `k % 3` is the position of chunk `k` within its unit.  The third chunk is
  // the 32-byte one, which reads fewer scale elements than the other two.
  auto isUnitLastChunk = [&](unsigned k) { return k % 3 == 2; };
  // Byte shift for packing scale element `i` of chunk `k`.  The half-way (fp8
  // byte-id 3) chunk is offset by one byte so its first element lands in
  // byte 1.
  auto packShift = [&](unsigned k, unsigned i) {
    return chunks133.byteId[k] ? (i % 4 + 1) * 8 : i % 4 * 8;
  };

  Operation *startSequence = NVVM::WgmmaFenceAlignedOp::create(rewriter, loc);
  SmallVector<Value> mmaResults;
  for (int m = 0; m < numRepM; ++m) {
    for (int n = 0; n < numRepN; ++n) {
      llvm::SmallVector<Value> mmaOut =
          loadReg(rewriter, loc, fc, (m * numRepN + n) * accSize, accSize,
                  startSequence);
      llvm::SmallVector<Type> elemTypes;
      for (Value accEl : mmaOut)
        elemTypes.push_back(accEl.getType());
      auto accTy =
          LLVM::LLVMStructType::getLiteral(rewriter.getContext(), elemTypes);
      Value d;
      Value useC = tb.i1_val(0);
      if (!zeroAcc) {
        d = packLLElements(loc, typeConverter, mmaOut, rewriter, accTy);
        useC = tb.i1_val(1);
      }
      if (op.getUseC())
        useC = tb.and_(useC, adaptor.getUseC());

      // fp4 scalevec2x and 4x: k96 wgmma + k96 wgmma + k64 wgmma,
      //    byteid = threadid = 0 for all three wgmma
      // fp8 scalevec1x: k48 wgmma + k48 wgmma + k32 wgmma,
      //    byteid = threadid = 0 for 1st and 3rd wgmma,
      //    byteid = 3 threadid = 0 for 2nd wgmma
      // The above repeats once per 128-byte unit of K.
      if (isWgmma133) {
        // For MXFP4 WGMMA-133 (e2m1 x e2m1, scaleVecMode == 2), all 8 E8M0
        // scale bytes per 128B K-unit fit in 2 packed 32-bit words (w0, w1)
        // shared across all 3 chunks:
        //   chunk 0 (k96, byteId=0) reads bytes 0..2 from {w0, w1}
        //   chunk 1 (k96, byteId=6) reads bytes 3..5 from {w0, w1}
        //   chunk 2 (k64, byteId=2) reads bytes 6..7 from {w1}
        // Pre-packing once per 128B unit lets LLVM fold 4-byte packs into
        // 32-bit loads and cuts MXFP4 scale VGPRs by 2.5x.
        const bool isFp4A = eltTypeA == triton::ppugpu::WGMMAEltType::e2m1;
        const bool isFp4B = eltTypeB == triton::ppugpu::WGMMAEltType::e2m1;
        constexpr unsigned wordsPerUnit = 2;
        const unsigned totalWordsPerRow = chunks133.numUnits * wordsPerUnit;
        const bool isMxfp4SharedWords =
            isFp4A && isFp4B && scaleVecMode == 2 &&
            chunks133.scaleK.size() == chunks133.numUnits * 3 &&
            totalWordsPerRow * 4 <= scaleSizeK;
        SmallVector<Value> packedMxfp4A;
        SmallVector<SmallVector<Value>> packedMxfp4B;
        const int bRows = numBScaleRegs / 2;
        if (isMxfp4SharedWords) {
          auto pack4Bytes = [&](ArrayRef<Value> src,
                                unsigned baseIdx) -> Value {
            Value w = tb.zext(rewriter.getI32Type(), src[baseIdx]);
            for (unsigned b = 1; b < 4; ++b) {
              Value byteVal =
                  tb.shl(tb.zext(rewriter.getI32Type(), src[baseIdx + b]),
                         tb.i32_val(b * 8));
              w = tb.or_(w, byteVal);
            }
            return w;
          };
          packedMxfp4A.resize(totalWordsPerRow);
          for (unsigned w = 0; w < totalWordsPerRow; ++w)
            packedMxfp4A[w] =
                pack4Bytes(unpackedAScale, m * scaleSizeK + w * 4);
          packedMxfp4B.assign(bRows, SmallVector<Value>(totalWordsPerRow));
          for (int r = 0; r < bRows; ++r) {
            unsigned rowBase = n * bRows * scaleSizeK + r * scaleSizeK;
            for (unsigned w = 0; w < totalWordsPerRow; ++w)
              packedMxfp4B[r][w] = pack4Bytes(unpackedBScale, rowBase + w * 4);
          }
        }
        auto extractMxfp4ChunkRegs = [&](ArrayRef<Value> words, unsigned k,
                                         SmallVectorImpl<Value> &primary,
                                         SmallVectorImpl<Value> &extra) {
          unsigned baseW = (k / 3) * wordsPerUnit;
          if (!isUnitLastChunk(k)) {
            primary.push_back(words[baseW]);
            extra.push_back(words[baseW + 1]);
          } else {
            primary.push_back(words[baseW + 1]);
          }
        };

        unsigned runningOffset = 0;
        for (auto [k, kChunk] : llvm::enumerate(chunks133.scaleK)) {
          // --- Build scale A registers for this K-chunk ---
          SmallVector<Value> aScaleRegs;
          if (isMxfp4SharedWords) {
            extractMxfp4ChunkRegs(packedMxfp4A, k, aScaleRegs, aScaleRegs);
          } else {
            Value aScaleData = tb.i32_val(0);
            for (unsigned i = 0; i < kChunk; ++i) {
              Value byteVal = tb.shl(
                  tb.zext(rewriter.getI32Type(),
                          unpackedAScale[m * scaleSizeK +
                                         chunks133.scaleOff[k] + i]),
                  tb.i32_val(packShift(k, i)));
              aScaleData = tb.or_(aScaleData, byteVal);
              // Flush once the 4-byte register is full or the chunk runs out.
              if (i % 4 == 3 || i + 1 == kChunk) {
                aScaleRegs.push_back(aScaleData);
                aScaleData = tb.i32_val(0);
              }
            }
            // pad the registers to match the aScaleRegs count
            if (aScaleRegs.size() < numAScaleRegs && !isUnitLastChunk(k))
              aScaleRegs.push_back(tb.i32_val(0));
          }

          // --- Build scale B registers for all (n,k) scales ---
          // The operand order is column-major over (r, register index): every
          // `r` contributes its first register, then every `r` its second one.
          // `bScaleRegs` collects the first registers and `..ExtraFor133` the
          // trailing partial ones, which are appended after the `r` loop.
          SmallVector<Value> bScaleRegs;
          SmallVector<Value> bScaleRegsExtraFor133;
          if (isMxfp4SharedWords) {
            for (int r = 0; r < bRows; ++r) {
              extractMxfp4ChunkRegs(packedMxfp4B[r], k, bScaleRegs,
                                    bScaleRegsExtraFor133);
            }
            bScaleRegs.insert(
                bScaleRegs.end(),
                std::make_move_iterator(bScaleRegsExtraFor133.begin()),
                std::make_move_iterator(bScaleRegsExtraFor133.end()));
          } else {
            for (int r = 0; r < numBScaleRegs / 2; ++r) {
              Value packed = tb.i32_val(0);
              for (unsigned i = 0; i < kChunk; ++i) {
                Value byteVal = tb.shl(
                    tb.zext(rewriter.getI32Type(),
                            unpackedBScale[n * numBScaleRegs / 2 * scaleSizeK +
                                           r * scaleSizeK +
                                           chunks133.scaleOff[k] + i]),
                    tb.i32_val(packShift(k, i)));
                packed = tb.or_(packed, byteVal);
                // Emit when the 4-byte register fills up, or when the chunk
                // runs out.  A unit's last chunk never overflows a register, so
                // its tail belongs to the first register of that `r`.
                bool regFull = i % 4 == 3;
                bool chunkEnd = i + 1 == kChunk;
                if (regFull || (chunkEnd && isUnitLastChunk(k))) {
                  bScaleRegs.push_back(packed);
                  packed = tb.i32_val(0);
                } else if (chunkEnd) {
                  bScaleRegsExtraFor133.push_back(packed);
                  packed = tb.i32_val(0);
                }
              }
            }
            bScaleRegs.insert(
                bScaleRegs.end(),
                std::make_move_iterator(bScaleRegsExtraFor133.begin()),
                std::make_move_iterator(bScaleRegsExtraFor133.end()));
            // pad the registers to match the bScaleRegs count
            if (bScaleRegs.size() < numBScaleRegs && !isUnitLastChunk(k)) {
              int remainRegs = numBScaleRegs - bScaleRegs.size();
              for (int i = 0; i < remainRegs; ++i)
                bScaleRegs.push_back(tb.i32_val(0));
            }
          }

          // --- Load operand A for this K-chunk from shared memory or registers
          // ---
          Value a;
          if (aInShared) {
            // FP4 elements are 2-packed per byte, so divide offset by 2
            unsigned kOffset = eltTypeA == triton::ppugpu::WGMMAEltType::e2m1
                                   ? runningOffset / 2
                                   : runningOffset;
            a = aLoader.smemLoad(m * mmaSizeM, kOffset, rewriter, loc);
          } else {
            auto aDotOpEnc =
                cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
            assert(aDotOpEnc.getKWidth() ==
                   32 / aTensorTy.getElementTypeBitWidth());

            unsigned regASize = (instrMNK[0] * instrMNK[2]) / 32;
            llvm::SmallVector<Value> regA =
                loadReg(rewriter, loc, structA, (m * numRepK + k) * regASize,
                        regASize, startSequence);
            auto regATy = LLVM::LLVMStructType::getLiteral(
                rewriter.getContext(),
                SmallVector<Type>(regA.size(), regA[0].getType()));
            a = packLLElements(loc, typeConverter, regA, rewriter, regATy);
          }

          // Build scale control operands: byte-id and thread-id for A and B.
          // MXFP4 shared-word mode selects bytes 0..2 / 3..5 / 6..7 via
          // byteId {0, 6, 2} without altering fallback chunks133.byteId.
          static constexpr unsigned kMxfp4SharedByteIds[3] = {0, 6, 2};
          unsigned effByteId = isMxfp4SharedWords ? kMxfp4SharedByteIds[k % 3]
                                                  : chunks133.byteId[k];
          Value aByteIdVal = tb.i32_val(effByteId);
          Value aThreadIdVal = tb.i32_val(0);
          Value bByteIdVal = tb.i32_val(effByteId);
          Value bThreadIdVal = tb.i32_val(0);

          // Issue WGMMAScaledOp, accumulating D across K-chunks
          unsigned bOffset = eltTypeA == triton::ppugpu::WGMMAEltType::e2m1
                                 ? runningOffset / 2
                                 : runningOffset;
          auto b = bLoader.smemLoad(bOffset, n * mmaSizeN, rewriter, loc);
          Value mmaAcc = d;
          mmaAcc = triton::ppugpu::WGMMAScaledOp::create(
              rewriter, loc, accTy, a, b, useC, mmaAcc, aScaleRegs, aByteIdVal,
              aThreadIdVal, bScaleRegs, bByteIdVal, bThreadIdVal, M, N,
              chunks133.mmaK[k], eltTypeC, eltTypeA, eltTypeB, layoutA, layoutB,
              scaleVec, eltTypeScale, true);
          d = mmaAcc;
          useC = tb.i1_val(1);
          runningOffset += chunks133.mmaK[k];
        }
      } else {
        // Standard path (non-WGMMA-133): uniform K-reps.
        SmallVector<Value> aDataPerK;
        for (int k = 0; k < numRepK; ++k) {
          // Build scale A: pack scaleVecMode bytes into one i32 register
          Value aScaleData = tb.i32_val(0);
          for (int i = 0; i < scaleVecMode; ++i) {
            Value byteVal =
                tb.shl(tb.zext(rewriter.getI32Type(),
                               unpackedAScale[m * scaleVecMode * numRepK +
                                              k * scaleVecMode + i]),
                       tb.i32_val(i * 8));
            aScaleData = tb.or_(aScaleData, byteVal);
          }

          // Build scale B: each register holds scaleVecMode packed bytes
          SmallVector<Value> bScaleRegs;
          for (int r = 0; r < numBScaleRegs; ++r) {
            Value packed = tb.i32_val(0);
            for (int b = 0; b < scaleVecMode; ++b) {
              Value byteVal =
                  tb.shl(tb.zext(rewriter.getI32Type(),
                                 unpackedBScale[n * numBScaleRegs * numRepK *
                                                    scaleVecMode +
                                                r * numRepK * scaleVecMode +
                                                k * scaleVecMode + b]),
                         tb.i32_val(b * 8));
              packed = tb.or_(packed, byteVal);
            }
            bScaleRegs.push_back(packed);
          }

          // Load operand A from shared memory or registers
          Value a;
          if (aInShared) {
            a = aLoader.smemLoad(m * mmaSizeM, k * mmaSizeK, rewriter, loc);
          } else {
            auto aDotOpEnc =
                cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
            assert(aDotOpEnc.getKWidth() ==
                   32 / aTensorTy.getElementTypeBitWidth());

            unsigned regASize = (instrMNK[0] * instrMNK[2]) / 32;
            llvm::SmallVector<Value> regA =
                loadReg(rewriter, loc, structA, (m * numRepK + k) * regASize,
                        regASize, startSequence);
            auto regATy = LLVM::LLVMStructType::getLiteral(
                rewriter.getContext(),
                SmallVector<Type>(regA.size(), regA[0].getType()));
            a = packLLElements(loc, typeConverter, regA, rewriter, regATy);
          }
          aDataPerK.push_back(a);

          Value aByteIdVal = tb.i32_val(0);
          Value aThreadIdVal = tb.i32_val(0);
          Value bByteIdVal = tb.i32_val(0);
          Value bThreadIdVal = tb.i32_val(0);

          // Issue WGMMAScaledOp; FP4 doubles K because elements are 2-packed
          auto b = bLoader.smemLoad(k * mmaSizeK, n * mmaSizeN, rewriter, loc);
          Value mmaAcc = d;
          unsigned kDim = eltTypeA == ppugpu::WGMMAEltType::e2m1 ? K * 2 : K;
          mmaAcc = triton::ppugpu::WGMMAScaledOp::create(
              rewriter, loc, accTy, aDataPerK[k], b, useC, mmaAcc, aScaleData,
              aByteIdVal, aThreadIdVal, bScaleRegs, bByteIdVal, bThreadIdVal, M,
              N, kDim, eltTypeC, eltTypeA, eltTypeB, layoutA, layoutB, scaleVec,
              eltTypeScale, false);
          d = mmaAcc;
          useC = tb.i1_val(1);
        }
      }

      // Unpack final accumulator D for this (m, n) tile
      auto finalAcc = unpackLLElements(loc, d, rewriter);
      for (int i = 0; i < (int)finalAcc.size(); ++i) {
        mmaResults.push_back(finalAcc[i]);
      }
    }
  }

  // Synchronize across warp-groups
  NVVM::WgmmaGroupSyncAlignedOp::create(rewriter, loc);
  if (!op.getIsAsync())
    mmaResults = emitWait(rewriter, loc, mmaResults, 0);

  SmallVector<Value> results =
      unpackAccumulator(rewriter, loc, mmaResults, dTensorTy);

  auto res =
      packTensorElements(loc, typeConverter, results, rewriter, dTensorTy);
  rewriter.replaceOp(op, res);
  return success();
}
