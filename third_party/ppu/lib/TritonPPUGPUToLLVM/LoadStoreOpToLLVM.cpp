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
#include "TargetInfo.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "TritonPPUGPUToLLVM/TIXAsmFormat.h"

#include "Dialect/TritonPPUGPU/IR/Dialect.h"
#include "Dialect/TritonPPUGPU/Transforms/TMAUtilities.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "Utility.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"

#include <cassert>
#include <optional>

using namespace mlir;
using namespace mlir::triton;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
using namespace mlir::triton::ppu;

using ::mlir::LLVM::delinearize;
using ::mlir::LLVM::getSharedMemoryObjectFromStruct;
using ::mlir::LLVM::linearize;
using ::mlir::triton::gpu::getCGALayout;
using ::mlir::triton::gpu::getTotalElemsPerThread;
using ::mlir::triton::gpu::getUniqueElemsPerThread;
using ::mlir::triton::gpu::NVMMASharedEncodingAttr;

// Toggle this to work around Cooperative Grid Launch ld.acquire optimized path
static constexpr bool disableLDAcquireLowering = false;

namespace {

std::string getRegisterSizeCode(int size, bool is_float) {
  switch (size) {
  case 1:
    return "b";
  case 16:
    return "h";
  case 32:
    return is_float ? "f" : "r";
  case 64:
    return is_float ? "d" : "l";
  case 128:
    return "q";
  default:
    llvm_unreachable("Unsupported register size");
  }
}

struct CachePolicy {
  triton::CacheModifier modifier = triton::CacheModifier::NONE;
  triton::EvictionPolicy eviction = triton::EvictionPolicy::NORMAL;
};

FailureOr<CachePolicy> getCachePolicy(Operation *op, Attribute attr) {
  CachePolicy cachePolicy;
  if (!attr)
    return cachePolicy;
  if (auto policy = dyn_cast<triton::CachePolicyAttr>(attr)) {
    cachePolicy.modifier = policy.getCacheModifier();
    cachePolicy.eviction = policy.getEvictionPolicy();
    return cachePolicy;
  }
  op->emitOpError("unsupported PPU cache policy attribute ") << attr;
  return failure();
}

StringRef getL1EvictionPriority(CachePolicy cachePolicy) {
  if (cachePolicy.eviction == triton::EvictionPolicy::EVICT_FIRST)
    return "evict_first";
  if (cachePolicy.eviction == triton::EvictionPolicy::EVICT_LAST)
    return "evict_last";
  return {};
}

Value createCachePolicy(CachePolicy cachePolicy,
                        ConversionPatternRewriter &rewriter, Location loc,
                        int computeCapability) {
  TIXBuilder tixBuilder;
  const bool hasL2EvictPolicy =
      cachePolicy.eviction == triton::EvictionPolicy::EVICT_FIRST ||
      cachePolicy.eviction == triton::EvictionPolicy::EVICT_LAST;
  Value policyRet;

  const bool hardwareSupport = computeCapability >= 80;
  if (hasL2EvictPolicy && hardwareSupport) {
    auto &policy =
        tixBuilder.create("ppu.createpolicy.fractional")
            ->o("L2::evict_first",
                cachePolicy.eviction == triton::EvictionPolicy::EVICT_FIRST)
            .o("L2::evict_last",
               cachePolicy.eviction == triton::EvictionPolicy::EVICT_LAST)
            .b(64);

    auto *dstOpr = tixBuilder.newOperand("=l", /*init=*/true);
    auto *fractionOpr = tixBuilder.newConstantOperand("1.0");
    policy(dstOpr, fractionOpr);

    Type policyRetTy = rewriter.getI64Type();
    policyRet = tixBuilder.launch(rewriter, loc, policyRetTy);
  }

  return policyRet;
}

// Contains some helper functions for both Load and Store conversions.
struct LoadStoreConversionBase {
  explicit LoadStoreConversionBase(const ppu::TargetInfo &targetInfo,
                                   ModuleAxisInfoAnalysis &axisAnalysisPass)
      : targetInfo(targetInfo), axisAnalysisPass(axisAnalysisPass) {}

  unsigned getContiguity(Value ptr) const {
    return axisAnalysisPass.getContiguity(ptr);
  }

  unsigned getVectorSize(Value ptr) const {
    auto tensorTy = dyn_cast<RankedTensorType>(ptr.getType());
    if (!tensorTy)
      return 1;
    auto contiguity = getContiguity(ptr);
    auto pointeeBitWidth = triton::getPointeeBitWidth(tensorTy);
    LDBG("getVectorSize contiguity = " << contiguity << " pointeeBitWidth = "
                                       << pointeeBitWidth);
    // The maximum vector size is 128 bits on ppu GPUs.
    return std::min<unsigned>(128 / pointeeBitWidth, contiguity);
  }

  unsigned getMaskAlignment(Value mask) const {
    return axisAnalysisPass.getMaskAlignment(mask);
  }

protected:
  const ppu::TargetInfo &targetInfo;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
};

struct LoadOpConversion : public ConvertOpToLLVMPattern<triton::LoadOp>,
                          public LoadStoreConversionBase {
  LoadOpConversion(LLVMTypeConverter &converter,
                   const ppu::TargetInfo &targetInfo, int computeCapability,
                   ModuleAxisInfoAnalysis &axisAnalysisPass,
                   PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::LoadOp>(converter, benefit),
        computeCapability(computeCapability),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto cachePolicy = getCachePolicy(op, op.getCachePolicyAttr());
    if (failed(cachePolicy))
      return failure();
    auto ctx = getContext();
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto typeConverter = getTypeConverter();

    // original values
    Value ptr = op.getPtr();
    Value mask = op.getMask();
    Value other = op.getOther();
    LDBG("Lower LoadOp for " << ptr);

    // adaptor values
    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    // Determine the vectorization size
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(op.getType()));
    unsigned vec = getVectorSize(ptr);
    unsigned numElems = getUniqueElemsPerThread(ptr.getType());
    unsigned vecOrig = vec;
    if (llMask) {
      LLVM_DEBUG(DBGS() << "vec = " << vec
                        << " mask_alignment = " << getMaskAlignment(mask));
      vec = std::min<size_t>(vec, getMaskAlignment(mask));
      LLVM_DEBUG(llvm::dbgs() << " vec = " << vec << '\n');
    }
    assert(vec <= numElems);

    if (vec == 1 && numElems > 1) {
      int maskValue = !llMask ? -1 : getMaskAlignment(mask);
      op->emitRemark() << "Warning: vectorization fails vec = " << vec
                       << " origin vec = " << vecOrig
                       << " numElems = " << numElems << " mask is " << maskValue
                       << "\n";
    }
    // Get the LLVM values for pointers
    auto ptrElems = unpackUniqueTensorElements(loc, llPtr, rewriter);
    assert(ptrElems.size() == numElems);

    // Get the LLVM values for mask
    SmallVector<Value> maskElems;
    if (llMask) {
      maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
      assert(maskElems.size() == numElems);
    }

    // Get the LLVM values for `other`
    // TODO: (goostavz) handle when other is const but not splat, which
    //       should be rarely seen
    std::optional<APInt> splatVal;
    DenseElementsAttr constAttr;
    if (other && isa<IntegerType>(valueElemTy) &&
        matchPattern(other, m_Constant(&constAttr)) && constAttr.isSplat() &&
        isa<IntegerType>(constAttr.getElementType())) {
      splatVal = constAttr.getSplatValue<APInt>();
    }
    SmallVector<Value> otherElems;
    if (other) {
      otherElems = unpackUniqueTensorElements(loc, llOther, rewriter);
    }

    // vectorized iteration through all the pointer/mask/other elements
    const int valueElemNBits =
        std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    const int numVecs = numElems / vec;

    LDBG("LoadOp numElems = " << numElems << " vec = " << vec
                              << " valueElemNBits = " << valueElemNBits << " "
                              << op.getType());
    SmallVector<Value> loadedVals;
    Value l2PolicyReg =
        createCachePolicy(*cachePolicy, rewriter, loc, computeCapability);
    StringRef l1Policy = getL1EvictionPriority(*cachePolicy);
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      // TODO: optimization when ptr is GEP with constant offset
      size_t in_off = 0;

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      const size_t movWidth = width < 16 ? 16 : width;
      assert(wordNElems * nWords * numVecs == numElems);

      TIXBuilder tixBuilder;

      Value pred = mask ? maskElems[vecStart] : Value{};

      const std::string readConstraint =
          (width == 64) ? "l" : ((width == 32) ? "r" : "c");
      const std::string writeConstraint =
          (width == 64) ? "=l" : ((width == 32) ? "=r" : "=c");

      // prepare asm operands
      auto *dstsOpr = tixBuilder.newListOperand();
      // If there is a `other` value, use it to init.
      bool init = other == nullptr;
      for (size_t wordIdx = 0; wordIdx < nWords; ++wordIdx) {
        auto *opr = tixBuilder.newOperand(writeConstraint,
                                          init); // =r operations
        dstsOpr->listAppend(opr);
      }

      if (other) {
        for (size_t ii = 0; ii < nWords; ++ii) {
          // TIX doesn't support mov.u8, so we need to use mov.u16
          TIXInstr &mov =
              tixBuilder.create("ppu.mov")->o("u" + std::to_string(movWidth));

          size_t size = width / valueElemNBits;

          auto vecTy = LLVM::getVectorType(valueElemTy, size);
          Value v = b.undef(vecTy);
          for (size_t s = 0; s < size; ++s) {
            Value falseVal = otherElems[vecStart + ii * size + s];
            Value sVal = createIndexAttrConstant(
                rewriter, loc, typeConverter->getIndexType(), s);
            v = b.insert_element(vecTy, v, falseVal, sVal);
          }
          v = b.bitcast(v, IntegerType::get(getContext(), width));

          TIXInstr::Operand *opr{};

          if (splatVal) {
            // Sign extension before replication clobbers adjacent narrow lanes.
            APInt bits = splatVal->zextOrTrunc(valueElemNBits);
            APInt packed = APInt::getSplat(movWidth, bits);
            opr = tixBuilder.newConstantOperand(
                packed.zextOrTrunc(64).getSExtValue());
          } else
            opr = tixBuilder.newOperand(v, readConstraint);

          mov(dstsOpr->listGet(ii), opr);
        }
      }

      auto *addrOpr =
          tixBuilder.newAddrOperand(ptrElems[vecStart], "l", in_off);

      // Define the instruction opcode
      auto &ld =
          tixBuilder.create("ppu.ld")
              ->o("volatile", op.getIsVolatile())
              .global()
              .o("ca", cachePolicy->modifier == triton::CacheModifier::CA)
              .o("cg", cachePolicy->modifier == triton::CacheModifier::CG)
              .o("cs", cachePolicy->modifier == triton::CacheModifier::CS)
              .o("cv", cachePolicy->modifier == triton::CacheModifier::CV)
              .o("L1::evict_first", l1Policy == "evict_first")
              .o("L1::evict_last", l1Policy == "evict_last")
              .o("L2::cache_hint", l2PolicyReg != Value())
              .v(nWords)
              .b(width);

      TIXBuilder::Operand *evictOpr = nullptr;
      if (l2PolicyReg)
        evictOpr = tixBuilder.newOperand(l2PolicyReg, "l");

      if (!evictOpr)
        ld(dstsOpr, addrOpr).maybePredicate(pred, "b");
      else
        ld(dstsOpr, addrOpr, evictOpr).maybePredicate(pred, "b");

      // Create inline ASM signature
      SmallVector<Type> retTys(nWords, IntegerType::get(getContext(), width));
      Type retTy = retTys.size() > 1
                       ? LLVM::LLVMStructType::getLiteral(getContext(), retTys)
                       : retTys[0];

      Value ret = tixBuilder.launch(rewriter, loc, retTy);

      // Extract and store return values
      SmallVector<Value> rets;
      for (unsigned int ii = 0; ii < nWords; ++ii) {
        Value curr;
        if (isa<LLVM::LLVMStructType>(retTy)) {
          curr = b.extract_val(IntegerType::get(getContext(), width), ret, ii);
        } else {
          curr = ret;
        }
        curr = b.bitcast(
            curr, LLVM::getVectorType(valueElemTy, width / valueElemNBits));
        rets.push_back(curr);
      }
      int tmp = width / valueElemNBits;
      for (size_t ii = 0; ii < vec; ++ii) {
        Value vecIdx = createIndexAttrConstant(
            rewriter, loc, typeConverter->getIndexType(), ii % tmp);
        Value loaded = b.extract_element(valueElemTy, rets[ii / tmp], vecIdx);
        loadedVals.push_back(loaded);
      }
    } // end vec

    Value resultStruct = packUniqueTensorElements(
        loc, typeConverter, loadedVals, rewriter, op.getType());
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }

  int computeCapability;
};

struct StoreOpConversion : public ConvertOpToLLVMPattern<triton::StoreOp>,
                           public LoadStoreConversionBase {
  StoreOpConversion(LLVMTypeConverter &converter,
                    const ppu::TargetInfo &targetInfo, int computeCapability,
                    ModuleAxisInfoAnalysis &axisAnalysisPass,
                    PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::StoreOp>(converter, benefit),
        computeCapability(computeCapability),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto cachePolicy = getCachePolicy(op, op.getCachePolicyAttr());
    if (failed(cachePolicy))
      return failure();
    Value ptr = op.getPtr();
    Value value = op.getValue();

    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llValue = adaptor.getValue();

    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    auto valueTy = value.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));

    unsigned vec = getVectorSize(ptr);
    unsigned elemsPerThread = getUniqueElemsPerThread(ptr.getType());

    auto ptrElems = unpackUniqueTensorElements(loc, llPtr, rewriter);
    auto valueElems = unpackUniqueTensorElements(loc, llValue, rewriter);
    assert(ptrElems.size() == valueElems.size());

    // Determine the vectorization size
    unsigned vecOrig = vec;
    SmallVector<Value> maskElems;
    if (llMask) {
      Value mask = op.getMask();
      maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
      assert(valueElems.size() == maskElems.size());

      unsigned maskAlign = getMaskAlignment(mask);
      vec = std::min(vec, maskAlign);
    }
    assert(vec <= elemsPerThread);

    if (vec == 1 && elemsPerThread > 1) {
      int mask = !llMask ? -1 : getMaskAlignment(op.getMask());
      op->emitRemark() << "Warning: vectorization fails vec = " << vec
                       << " origin vec = " << vecOrig
                       << " elemsPerThread = " << elemsPerThread << " mask is "
                       << mask << "\n";
    }

    const size_t dtsize =
        std::max<int>(1, valueElemTy.getIntOrFloatBitWidth() / 8);
    const size_t valueElemNBits = dtsize * 8;

    auto freeVarMasks = getFreeVariableMasks(ptr.getType());
    // CTA-private scratch needs a copy even for operands replicated across
    // CTAs.
    if (op.getIgnoreCta())
      freeVarMasks[str_attr("block")] = 0;
    Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                         loc, targetInfo);

    Value l2PolicyReg =
        createCachePolicy(*cachePolicy, rewriter, loc, computeCapability);
    StringRef l1Policy = getL1EvictionPriority(*cachePolicy);

    const int numVecs = elemsPerThread / vec;
    for (size_t vecStart = 0; vecStart < elemsPerThread; vecStart += vec) {
      // TODO: optimization when ptr is AddPtr with constant offset
      size_t in_off = 0;

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      assert(wordNElems * nWords * numVecs == elemsPerThread);

      // TODO(Superjomn) Add cache policy fields to StoreOp.
      // TODO(Superjomn) Deal with cache policy here.

      Type valArgTy = IntegerType::get(ctx, width);
      auto wordTy = vec_ty(valueElemTy, wordNElems);

      SmallVector<std::pair<Value, std::string>> asmArgs;
      for (size_t wordIdx = 0; wordIdx < nWords; ++wordIdx) {
        // llWord is a width-len composition
        Value llWord = b.undef(wordTy);
        // Insert each value element to the composition
        for (size_t elemIdx = 0; elemIdx < wordNElems; ++elemIdx) {
          const size_t elemOffset = vecStart + wordIdx * wordNElems + elemIdx;
          assert(elemOffset < valueElems.size());
          Value elem = valueElems[elemOffset];
          if (elem.getType().isInteger(1))
            elem = b.sext(i8_ty, elem);
          elem = b.bitcast(elem, valueElemTy);

          llWord = b.insert_element(wordTy, llWord, elem, b.i32_val(elemIdx));
        }
        llWord = b.bitcast(llWord, valArgTy);
        std::string constraint =
            (width == 64) ? "l" : ((width == 32) ? "r" : "c");
        asmArgs.emplace_back(llWord, constraint);
      }

      // Prepare the TIX inline asm.
      TIXBuilder tixBuilder;
      auto *asmArgList = tixBuilder.newListOperand(asmArgs);

      Value pred = threadPred;
      if (llMask) {
        auto mask = maskElems[vecStart];
        pred = ttg::maybeAnd(rewriter, loc, pred, mask);
      }

      auto *asmAddr =
          tixBuilder.newAddrOperand(ptrElems[vecStart], "l", in_off);

      auto &tixStoreInstr =
          tixBuilder.create("ppu.st")
              ->global()
              .o("wb", cachePolicy->modifier == triton::CacheModifier::WB)
              .o("cg", cachePolicy->modifier == triton::CacheModifier::CG)
              .o("cs", cachePolicy->modifier == triton::CacheModifier::CS)
              .o("wt", cachePolicy->modifier == triton::CacheModifier::WT)
              .o("L1::evict_normal", l1Policy == "evict_normal")
              .o("L1::evict_unchanged", l1Policy == "evict_unchanged")
              .o("L1::evict_first", l1Policy == "evict_first")
              .o("L1::evict_last", l1Policy == "evict_last")
              .o("L1::no_allocate", l1Policy == "no_allocate")
              .o("L2::cache_hint", l2PolicyReg != Value())
              .v(nWords)
              .b(width);

      TIXBuilder::Operand *evictOpr = nullptr;
      if (l2PolicyReg)
        evictOpr = tixBuilder.newOperand(l2PolicyReg, "l");

      if (!evictOpr)
        tixStoreInstr(asmAddr, asmArgList).maybePredicate(pred, "b");
      else
        tixStoreInstr(asmAddr, asmArgList, evictOpr).maybePredicate(pred, "b");

      auto asmReturnTy = void_ty(ctx);
      tixBuilder.launch(rewriter, loc, asmReturnTy);
    }
    rewriter.eraseOp(op);
    return success();
  }

  int computeCapability;
};

struct AsyncAIUCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::ppu_gpu::AsyncAIUCopyGlobalToLocalOp>,
      public LoadStoreConversionBase {
  AsyncAIUCopyGlobalToLocalOpConversion(
      LLVMTypeConverter &converter, const ppu::TargetInfo &targetInfo,
      ModuleAxisInfoAnalysis &axisAnalysisPass, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  PPUAIUV1Conversion(triton::ppu_gpu::AsyncAIUCopyGlobalToLocalOp op,
                     OpAdaptor adaptor,
                     ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type llvmElemTy =
        typeConverter->convertType(op.getResult().getType().getElementType());

    auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getResult(), llvmElemTy, rewriter);
    auto voidTy = void_ty(op->getContext());

    auto mod = op->getParentOfType<ModuleOp>();
    int numWarps = ttg::lookupNumWarps(op);
    int warpSize = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
    Value warpID = mlir::triton::gpu::WarpIdOp::create(
        rewriter, loc, /*omitUniformHint=*/false);
    warpID = LLVM::PPU::toUniformB32(loc, rewriter, warpID);

    int elementSizeInBytes =
        op.getResult().getType().getElementType().getIntOrFloatBitWidth() / 8;
    assert((elementSizeInBytes == 4 || elementSizeInBytes == 2 ||
            elementSizeInBytes == 1) &&
           "AIU load only supports b32, b16 and b8 element type on PPU0010");

    int totalNumElements = product(op.getResult().getType().getShape());
    int64_t size = totalNumElements * elementSizeInBytes;
    int rank = op.getCoord().size();

    /* AIU splite strategy
     */
    auto tensorType = op.getResult().getType();
    auto tileShape = tensorType.getShape();
    size_t tRank = tileShape.size();
    unsigned tileC = tileShape[tRank - 1];
    unsigned tileW = tileShape[tRank - 2];
    auto resSharedLayout =
        cast<ttg::PPUAIUSharedEncodingAttr>(tensorType.getEncoding());
    auto aiuLoad = resSharedLayout.getAIUStrategy();
    auto order = resSharedLayout.getOrder();

    unsigned cubeCElems = aiuLoad[0];
    unsigned cubeWElems = aiuLoad[1];
    unsigned cubeElems = cubeWElems * cubeCElems;
    unsigned warpCopyC = aiuLoad[2];
    unsigned warpCopyW = aiuLoad[3];
    unsigned warpW = numWarps / warpCopyC;
    Value warpIdxM = b.udiv(warpID, b.i32_val(warpCopyC));
    Value warpIdxN = b.urem(warpID, b.i32_val(warpCopyC));

    // warpN is eaqual with warpCopyC, warpW might be redundant
    bool isNeedPred = warpW > warpCopyW;
    Value pred = b.icmp_ult(warpIdxM, b.i32_val(warpCopyW));

    Value tensorShapeY = b.i32_val(1);
    Value tensorShapeX = op.getShape()[0];
    Value tensorShapeZ = op.getShape()[1];
    Value xCoord = op.getCoord()[0];
    Value zCoord = op.getCoord()[1];
    if (order[rank - 1] != 0) {
      tileC = tileShape[tRank - 2];
      tileW = tileShape[tRank - 1];
      tensorShapeX = op.getShape()[1];
      tensorShapeZ = op.getShape()[0];
      xCoord = op.getCoord()[1];
      zCoord = op.getCoord()[0];
    }

    Value yOffset = b.i32_val(0);
    Value cubeH = b.i32_val(1);
    Value cubeW = b.i32_val(cubeWElems);
    Value cubeZ = b.i32_val(cubeCElems);
    Value cubeN = b.i32_val(1);
    unsigned channelElemsPerCTA = cubeCElems * warpCopyC;
    unsigned CopyElemsPerCTA = cubeElems * warpCopyC * warpCopyW;

    unsigned numCopies = tileC / channelElemsPerCTA;
    //@$0
    std::string dtype = (elementSizeInBytes == 4)   ? ".b32"
                        : (elementSizeInBytes == 2) ? ".b16"
                                                    : ".b8";
    std::string aiuInst =
        "ppu.cp.async.aiu.bulk.tensor.shared.global.padz.swzl.zfill." +
        std::to_string(rank) + "d" + dtype +
        " [$0], [$1], {$2, $3, $4, $5, $6, $7}, {$8, $9, $10, $11};";
    if (isNeedPred) {
      aiuInst =
          "@$0 ppu.cp.async.aiu.bulk.tensor.shared.global.padz.swzl.zfill." +
          std::to_string(rank) + "d" + dtype +
          " [$1], [$2], {$3, $4, $5, $6, $7, $8}, {$9, $10, $11, $12};";
    }
    for (int copyIdx = 0; copyIdx < numCopies; copyIdx++) {
      Value xOffset = b.add(xCoord, b.mul(warpIdxM, b.i32_val(cubeWElems)));
      Value copyZOff = b.mul(b.i32_val(copyIdx), b.i32_val(channelElemsPerCTA));
      Value warpZOff = b.mul(warpIdxN, b.i32_val(cubeCElems));
      Value zOffset = b.add(zCoord, b.add(copyZOff, warpZOff));

      ::mlir::triton::ppu::TIXBuilder tixBuilderAIU;
      Type elemPtrTy = ptr_ty(rewriter.getContext(), 3);
      Value copyIdxVal = b.add(warpID, b.i32_val(copyIdx));
      Value shMemOffsetCopies = b.i32_val(CopyElemsPerCTA * copyIdx);
      Value shMemOffsetWarps = b.mul(warpID, b.i32_val(cubeElems));
      Value shMemOffset = b.add(shMemOffsetCopies, shMemOffsetWarps);
      Value shMemPtr =
          b.gep(elemPtrTy, llvmElemTy, dstMemObj.getBase(), shMemOffset);
      SmallVector<TIXBuilder::Operand *> operands;
      if (isNeedPred) {
        operands.push_back(tixBuilderAIU.newOperand(pred, "b"));
      }
      operands.push_back(tixBuilderAIU.newOperand(shMemPtr, "r"));
      operands.push_back(tixBuilderAIU.newOperand(adaptor.getSrc(), "l"));

      operands.push_back(tixBuilderAIU.newOperand(tensorShapeY, "r"));
      operands.push_back(tixBuilderAIU.newOperand(tensorShapeX, "r"));
      operands.push_back(tixBuilderAIU.newOperand(tensorShapeZ, "r"));
      operands.push_back(tixBuilderAIU.newOperand(yOffset, "r"));
      operands.push_back(tixBuilderAIU.newOperand(xOffset, "r"));
      operands.push_back(tixBuilderAIU.newOperand(zOffset, "r"));
      operands.push_back(tixBuilderAIU.newOperand(cubeH, "r"));
      operands.push_back(tixBuilderAIU.newOperand(cubeW, "r"));
      operands.push_back(tixBuilderAIU.newOperand(cubeZ, "r"));
      operands.push_back(tixBuilderAIU.newOperand(cubeN, "r"));

      auto &aiu = *tixBuilderAIU.create<>(aiuInst);
      aiu(operands, /*onlyAttachMLIRArgs=*/true);
      tixBuilderAIU.launch(rewriter, loc, voidTy);
    }

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }

  LogicalResult
  PPUAIUV2Conversion(triton::ppu_gpu::AsyncAIUCopyGlobalToLocalOp op,
                     OpAdaptor adaptor,
                     ConversionPatternRewriter &rewriter) const {
    auto tensorType = op.getResult().getType();
    int numWarps = ttg::lookupNumWarps(op);
    if (numWarps <= 0 || op.getShape().size() != 2 || op.getCoord().size() != 2)
      return op.emitOpError(
          "PPU0015 AIU copy requires a 2D tile and a positive warp count");
    auto strategy = LLVM::PPU::getPPU0015AIUCopyStrategy(tensorType, numWarps);
    if (failed(strategy))
      return op.emitOpError(
          "PPU0015 AIU copy has unsupported physical shared root or warp "
          "count; "
          "expected the default 64B/128B copy layout for this tile and warp "
          "count (32B narrow panels require a 64B root)");
    auto order = ttg::getOrder(tensorType);
    auto &aiuLoad = *strategy;

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type llvmElemTy = typeConverter->convertType(tensorType.getElementType());
    auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getResult(), llvmElemTy, rewriter);
    // Possible origins need a separate proof: addition need not preserve
    // swizzle.
    auto [offsetMask, blockMask] =
        LLVM::SharedMemoryObject::getMaskSpanOffsetsAndBlocks(tensorType);
    if (offsetMask != 0 || blockMask != 0) {
      auto offsets = dstMemObj.getOffsets();
      auto inRootOffsets =
          ttg::dropPipeliningDim(ArrayRef(offsets), tensorType.getEncoding());
      // Stage indexing already moves the base, not the in-root offset.
      if (!llvm::all_of(inRootOffsets, [](Value offset) {
            return matchPattern(offset, m_Zero());
          }))
        return op.emitOpError(
            "PPU0015 AIU copy requires a provably zero in-root logical origin; "
            "nonzero or unknown descriptor offsets are unsupported");
    }
    Value dstBase = dstMemObj.getShmemAffineBase(loc, rewriter, tensorType);
    auto voidTy = void_ty(op->getContext());

    Value warpID = mlir::triton::gpu::WarpIdOp::create(
        rewriter, loc, /*omitUniformHint=*/false);
    warpID = LLVM::PPU::toUniformB32(loc, rewriter, warpID);

    int elementSizeInBytes =
        tensorType.getElementType().getIntOrFloatBitWidth() / 8;
    int rank = op.getCoord().size();

    unsigned cubeCElems = aiuLoad[0];
    unsigned cubeWElems = aiuLoad[1];
    unsigned swizzledBytes = aiuLoad[4];
    unsigned swizzledElems = swizzledBytes / elementSizeInBytes;
    // The checked physical layout enforces the supported narrow-panel policy.
    unsigned aiuFactor = swizzledElems / cubeCElems;
    unsigned cubeElems = cubeWElems * cubeCElems * aiuFactor;

    unsigned warpCopyC = aiuLoad[2];
    unsigned warpCopyW = aiuLoad[3];
    unsigned copyWarps = warpCopyC * warpCopyW;
    Value warpIdxM = b.udiv(warpID, b.i32_val(warpCopyC));
    Value warpIdxN = b.urem(warpID, b.i32_val(warpCopyC));
    Value swizzledMode = b.i32_val(0);
    if (swizzledBytes == 64) {
      swizzledMode = b.i32_val(1);
    }

    auto tileShape = tensorType.getShape();
    size_t tRank = tileShape.size();
    unsigned tileC = tileShape[tRank - 1];
    unsigned tileW = tileShape[tRank - 2];
    Value dimN = b.i32_val(1);
    Value dimW = op.getShape()[0];
    Value dimC = op.getShape()[1];
    Value coordW = op.getCoord()[0];
    Value coordC = op.getCoord()[1];
    Value startN = b.i32_val(0);
    if (order[rank - 1] != 0) {
      tileC = tileShape[tRank - 2];
      tileW = tileShape[tRank - 1];
      dimW = op.getShape()[1];
      dimC = op.getShape()[0];
      coordW = op.getCoord()[1];
      coordC = op.getCoord()[0];
    }

    Value cubeW = b.i32_val(cubeWElems);
    Value cubeC = b.i32_val(cubeCElems);
    Value cubeN = b.i32_val(1);
    auto CopyElemsPerCTA = cubeElems * copyWarps;

    auto swizzledElemsCTA = swizzledElems * warpCopyC * aiuFactor;
    unsigned copies = std::max<unsigned>(1, tileC / swizzledElemsCTA);

    // two kinds of situation needs pred:
    // 1. warp used in copy is less than numWarps
    // 2. warp used in copy C will copy more thand tileC
    bool isNeedPred = false;
    if (copyWarps < numWarps) {
      isNeedPred = true;
    }
    if (tileC > copies * swizzledElemsCTA) {
      isNeedPred = true;
    }
    //@$0
    std::string aiuInst;
    std::string dtype = (elementSizeInBytes == 4)   ? ".b32"
                        : (elementSizeInBytes == 2) ? ".b16"
                                                    : ".b8";
    aiuInst = "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl" +
              dtype +
              "[$0], [$1], {$2, $3, $4}, {$5, $6, $7}, {$8, $9}, {$10, $11, "
              "$12}, $13;";
    if (isNeedPred) {
      aiuInst =
          "@$0 ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.swzl" +
          dtype +
          "[$1], [$2], {$3, $4, $5}, {$6, $7, $8}, {$9, $10}, {$11, $12, $13}, "
          "$14;";
    }
    Value predW = b.icmp_ult(warpIdxM, b.i32_val(warpCopyW));
    for (unsigned copyIdx = 0; copyIdx * swizzledElemsCTA < tileC; copyIdx++) {
      Value copiesLoc = b.i32_val(copyIdx * swizzledElemsCTA);
      Value warpsLoc = b.mul(warpIdxN, b.i32_val(swizzledElems));
      Value predC = b.icmp_ult(b.add(copiesLoc, warpsLoc), b.i32_val(tileC));
      Value pred = b.and_(predC, predW);

      Value tensorStrideW =
          b.mul(adaptor.getStrides()[order[1]], b.i64_val(elementSizeInBytes));
      Value tensorStrideN = b.mul(dimW, tensorStrideW);
#if 1
      Value startW = b.add(coordW, b.mul(warpIdxM, b.i32_val(cubeWElems)));
      Value copyZOff = b.mul(b.i32_val(copyIdx), b.i32_val(swizzledElemsCTA));
      Value warpZOff = b.mul(warpIdxN, b.i32_val(cubeCElems));
      Value startC = b.add(coordC, b.add(copyZOff, warpZOff));
#endif

      ::mlir::triton::ppu::TIXBuilder tixBuilderAIU;
      SmallVector<TIXBuilder::Operand *> operands;

      Type elemPtrTy = ptr_ty(rewriter.getContext(), 3);
      Value copyIdxVal = b.add(warpID, b.i32_val(copyIdx));
      Value shMemOffsetCopies = b.i32_val(CopyElemsPerCTA * copyIdx);
      Value shMemOffsetWarps = b.mul(warpID, b.i32_val(cubeElems));
      Value shMemOffset = b.add(shMemOffsetCopies, shMemOffsetWarps);
      Value shMemPtr = b.gep(elemPtrTy, llvmElemTy, dstBase, shMemOffset);

      if (isNeedPred) {
        operands.push_back(tixBuilderAIU.newOperand(pred, "b"));
      }
      operands.push_back(tixBuilderAIU.newOperand(shMemPtr, "r"));
      operands.push_back(tixBuilderAIU.newOperand(adaptor.getSrc(), "l"));

      operands.push_back(tixBuilderAIU.newOperand(dimC, "r"));
      operands.push_back(tixBuilderAIU.newOperand(dimW, "r"));
      operands.push_back(tixBuilderAIU.newOperand(dimN, "r"));
      operands.push_back(tixBuilderAIU.newOperand(cubeC, "r"));
      operands.push_back(tixBuilderAIU.newOperand(cubeW, "r"));
      operands.push_back(tixBuilderAIU.newOperand(cubeN, "r"));
      operands.push_back(tixBuilderAIU.newOperand(tensorStrideW, "l"));
      operands.push_back(tixBuilderAIU.newOperand(tensorStrideN, "l"));
      operands.push_back(tixBuilderAIU.newOperand(startC, "r"));
      operands.push_back(tixBuilderAIU.newOperand(startW, "r"));
      operands.push_back(tixBuilderAIU.newOperand(startN, "r"));
      operands.push_back(tixBuilderAIU.newOperand(swizzledMode, "r"));

      auto &aiu = *tixBuilderAIU.create<>(aiuInst);
      aiu(operands, /*onlyAttachMLIRArgs=*/true);
      tixBuilderAIU.launch(rewriter, loc, voidTy);
    }

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::AsyncAIUCopyGlobalToLocalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    assert(op.getCache() == triton::CacheModifier::NONE &&
           "cache modifiers not supported yet.");
    assert(op.getEvict() == triton::EvictionPolicy::NORMAL &&
           "eviction policy not supported yet.");
    auto tensorType = op.getResult().getType();
    auto encoding = tensorType.getEncoding();
    int computeCapability = targetInfo.getComputeCapability();
    auto legacy = dyn_cast<ttg::PPUAIUSharedEncodingAttr>(encoding);
    bool isPPU0010 = computeCapability == 80 && legacy && legacy.isPPU0010();
    bool isPPU0015 =
        computeCapability == 89 && isa<ttg::SharedLinearEncodingAttr>(encoding);
    if (!isPPU0010 && !isPPU0015)
      return rewriter.notifyMatchFailure(
          op, "AIU copy requires SharedLinear on cc89 or PPU0010 AIU shared "
              "encoding on cc80");

    auto order = ttg::getOrder(tensorType);
    if (order.size() != 2 || op.getShape().size() != 2 ||
        op.getStrides().size() != 2)
      return op.emitError("AIU loads require a two-dimensional tensor");
    if (!tensorType.getElementType().isIntOrFloat())
      return op.emitError("AIU loads require 8-, 16-, or 32-bit elements");
    unsigned elemBytes =
        tensorType.getElementType().getIntOrFloatBitWidth() / 8;
    if (elemBytes != 1 && elemBytes != 2 && elemBytes != 4)
      return op.emitError("AIU loads require 8-, 16-, or 32-bit elements");
    auto inner = getConstantIntValue(op.getStrides()[order[0]]);
    auto row = getConstantIntValue(op.getStrides()[order[1]]);
    bool invalid = inner && *inner != 1;
    if (isPPU0010) {
      if (row && *row < 0)
        invalid = true;
      auto length = getConstantIntValue(op.getShape()[order[0]]);
      if (row && length)
        invalid |= *row != *length;
    } else if (row) {
      constexpr int64_t maxRowStrideBytes = (int64_t{1} << 40) - 1;
      invalid |= *row <= 0 || *row > maxRowStrideBytes / elemBytes;
    }
    if (invalid)
      return op.emitError(
          isPPU0010
              ? "PPU0010 AIU loads require dense rows and a unit contiguous "
                "stride"
              : "AIU loads require a unit contiguous stride and a positive "
                "row byte stride fitting in 40 bits");
    if (isPPU0010)
      return PPUAIUV1Conversion(op, adaptor, rewriter);
    return PPUAIUV2Conversion(op, adaptor, rewriter);
  }
};

void createBarrier(ConversionPatternRewriter &rewriter, Location loc,
                   int numCTAs) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  if (numCTAs == 1) {
    b.barrier(triton::gpu::AddrSpace::Local);
  } else {
    triton::ppu_gpu::ClusterBarrierOp::create(rewriter, loc);
  }
}

struct AtomicCASOpConversion
    : public ConvertOpToLLVMPattern<triton::AtomicCASOp>,
      public LoadStoreConversionBase {
  AtomicCASOpConversion(LLVMTypeConverter &converter,
                        const ppu::TargetInfo &targetInfo,
                        ModuleAxisInfoAnalysis &axisAnalysisPass,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::AtomicCASOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::AtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(),
                                 !atomicResultHasOrderingBarrier(op), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value llPtr = adaptor.getPtr();
    Value llCmp = adaptor.getCmp();
    Value llVal = adaptor.getVal();

    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    auto cmpElements = unpackUniqueTensorElements(loc, llCmp, rewriter);
    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);

    auto valueTy = op.getType();
    auto tensorTy = dyn_cast<RankedTensorType>(valueTy);
    Type valueElemTy =
        tensorTy ? getTypeConverter()->convertType(tensorTy.getElementType())
                 : valueTy;
    auto valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    auto elemsPerThread = getUniqueElemsPerThread(op.getVal().getType());
    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                         loc, targetInfo);

    SmallVector<Value> resultVals(elemsPerThread);

    for (size_t i = 0; i < elemsPerThread; i += 1) {
      Value casVal = valElements[i];
      Value casCmp = cmpElements[i];
      Value casPtr = ptrElements[i];
      TIXBuilder tixBuilderAtomicCAS;
      std::string tyId =
          valueElemNBits == 64 ? "l" : (valueElemNBits == 32 ? "r" : "h");
      auto *dstOpr = tixBuilderAtomicCAS.newOperand("=" + tyId, /*init=*/true);
      auto *ptrOpr = tixBuilderAtomicCAS.newAddrOperand(casPtr, "l");
      auto *cmpOpr = tixBuilderAtomicCAS.newOperand(casCmp, tyId);
      auto *valOpr = tixBuilderAtomicCAS.newOperand(casVal, tyId);
      auto &atom = *tixBuilderAtomicCAS.create("ppu.atom");
      auto sTy = "b" + std::to_string(valueElemNBits);
      std::string semStr;
      llvm::raw_string_ostream os(semStr);
      os << op.getSem();
      auto scope = stringifyMemSyncScope(op.getScope()).str();
      atom.global().o(semStr).o(scope).o("cas").o(sTy);
      atom(dstOpr, ptrOpr, cmpOpr, valOpr).maybePredicate(threadPred);

      resultVals[i] = tixBuilderAtomicCAS.launch(rewriter, loc, valueElemTy);
    }

    finalizeAtomicResults(op, rewriter, resultVals, valueElemTy, b, threadPred,
                          targetInfo, getTypeConverter());
    return success();
  }
};

struct AtomicRMWOpConversion
    : public ConvertOpToLLVMPattern<triton::AtomicRMWOp>,
      public LoadStoreConversionBase {
  AtomicRMWOpConversion(LLVMTypeConverter &converter,
                        const ppu::TargetInfo &targetInfo,
                        ModuleAxisInfoAnalysis &axisAnalysisPass,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::AtomicRMWOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  bool supportsVectorized(RMWOp opType, Type elementType) const {
    // vectorized atomics are only supported on SM90+,
    // and only for specific atomic ops (add, min, max).
    // Note that "packed types" like f16x2 are supported sm60+.
    if (!targetInfo.supportVectorizedAtomics()) {
      return false;
    }

    return opType == RMWOp::FADD &&
           (elementType.isF16() || elementType.isBF16() || elementType.isF32());
  }

  bool isPromotableToTIXLD(triton::AtomicRMWOp op) const {
    if (disableLDAcquireLowering)
      return false;

    Type valueTy =
        getTypeConverter()->convertType(getElementTypeOrSelf(op.getType()));

    if (!valueTy.isIntOrFloat())
      return false;
    if (op.getSem() != triton::MemSemantic::ACQUIRE &&
        op.getSem() != triton::MemSemantic::RELAXED)
      return false;
    if (op.getScope() != triton::MemSyncScope::CTA &&
        op.getScope() != triton::MemSyncScope::GPU &&
        op.getScope() != triton::MemSyncScope::SYSTEM)
      return false;

    if (op.getAtomicRmwOp() != RMWOp::ADD && op.getAtomicRmwOp() != RMWOp::FADD)
      return false;
    if (isa<RankedTensorType>(op.getType()))
      return false;
    if (!op.getVal().getDefiningOp())
      return false;
    if (!isa<arith::ConstantOp>(op.getVal().getDefiningOp()))
      return false;

    auto constOp = cast<arith::ConstantOp>(op.getVal().getDefiningOp());
    if (!isa<FloatAttr>(constOp.getValueAttr()) &&
        !isa<IntegerAttr>(constOp.getValueAttr()))
      return false;

    if (auto attr = dyn_cast_or_null<FloatAttr>(constOp.getValueAttr()))
      if (!attr.getValue().isZero())
        return false;

    if (auto attr = dyn_cast_or_null<IntegerAttr>(constOp.getValueAttr()))
      if (!attr.getValue().isZero())
        return false;

    return true;
  }

public:
  LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(),
                                 !atomicResultHasOrderingBarrier(op), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    auto moduleOp = op->getParentOfType<ModuleOp>();
    assert(moduleOp && "Parent ModuleOp not found for AtomicRMWOp");

    auto atomicRmwAttr = op.getAtomicRmwOp();

    Value val = op.getVal();
    Value ptr = op.getPtr();

    Value llPtr = adaptor.getPtr();
    Value llVal = adaptor.getVal();
    Value llMask = adaptor.getMask();

    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);
    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    SmallVector<Value> maskElements;
    if (llMask)
      maskElements = unpackUniqueTensorElements(loc, llMask, rewriter);

    auto valueTy = op.getType();
    auto tensorTy = dyn_cast<RankedTensorType>(valueTy);
    Type valueElemTy =
        tensorTy ? getTypeConverter()->convertType(tensorTy.getElementType())
                 : valueTy;
    const size_t valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    auto elemsPerThread = getUniqueElemsPerThread(val.getType());
    // packed: e.g. packed=2 for f16x2
    // vec: e.g. .v2, .v4, .v8 version of atom instruction.
    unsigned vec, vecOrig;
    int numElems, packed;
    if (tensorTy) {
      vec = getVectorSize(ptr);
      if (llMask) {
        vec = std::min<unsigned>(vec, getMaskAlignment(op.getMask()));
      }
      assert(vec <= elemsPerThread);
      vecOrig = vec;
      packed = 1;
      auto valTy = cast<RankedTensorType>(val.getType());
      if (!supportsVectorized(atomicRmwAttr, valTy.getElementType())) {
        packed =
            std::min<unsigned>(vecOrig, valTy.getElementType().isF16() ? 2 : 1);
        vec = 1;
      }
      numElems = tensorTy.getNumElements();
    } else {
      // scalar
      vec = 1;
      vecOrig = 1;
      numElems = 1;
      packed = 1;
    }
    assert((packed == 1 || vec == 1) && "packed or vec must be 1");

    if (vec * packed == 1 && numElems > 1)
      op->emitRemark() << "Warning: vectorization fails vec = " << vec
                       << " packed = " << packed << " origin vec = " << vecOrig
                       << " numElems = " << numElems;

    auto freeVarMasks = getFreeVariableMasks(ptr.getType());
    Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                         loc, targetInfo);

    Value resultPred = threadPred;
    auto packedTy = vec_ty(valueElemTy, packed);
    SmallVector<Value> resultVals(elemsPerThread);

    // Lower AtomicRMWOp to a ld.acquire if possible
    std::unordered_map<triton::MemSyncScope, triton::ppugpu::MemSyncScope>
        ScopeMap = {
            {triton::MemSyncScope::CTA, triton::ppugpu::MemSyncScope::CTA},
            {triton::MemSyncScope::GPU, triton::ppugpu::MemSyncScope::GPU},
            {triton::MemSyncScope::SYSTEM,
             triton::ppugpu::MemSyncScope::SYSTEM}};
    const bool doTIXLDPromotion = isPromotableToTIXLD(op) && vec == 1 &&
                                  packed == 1 && ScopeMap.count(op.getScope());

    for (size_t i = 0; i < elemsPerThread; i += vec * packed) {
      Value rmwPtr = ptrElements[i];
      Value pred =
          llMask ? ttg::maybeAnd(rewriter, loc, threadPred, maskElements[i])
                 : threadPred;

      if (doTIXLDPromotion) {
        Type convertedValueTy =
            getTypeConverter()->convertType(getElementTypeOrSelf(op.getType()));
        auto loadAcquireOp = triton::ppugpu::LoadAcquireOp::create(
            rewriter, op.getLoc(), convertedValueTy, rmwPtr, pred,
            op.getSem() == triton::MemSemantic::ACQUIRE
                ? triton::ppugpu::MemSemantic::ACQUIRE
                : triton::ppugpu::MemSemantic::RELAXED,
            ScopeMap[op.getScope()]);

        resultVals[i] = loadAcquireOp;
        finalizeAtomicResults(op, rewriter, resultVals, valueElemTy, b, pred,
                              targetInfo, getTypeConverter());
        return success();
      }

      // Let LLVM handle compare+swap loop; branch-based pred should be fine
      if (valueElemTy.isBF16() && getPPUComputeCapability(moduleOp) < 90) {
        assert(vec == 1 && packed == 1);
        // Lower atomic bin-op and sem to LLVM
        auto llvmAtomicBinOp = matchAtomicOp(atomicRmwAttr);
        auto llvmAtomicMemOrdering = getMemoryOrdering(op.getSem());

        // Generate dominating undef
        Value undefVal = b.undef(valueElemTy);

        // Create basic block and branch to handle mask
        auto *curBlock = rewriter.getInsertionBlock();
        auto *endBlock = curBlock->splitBlock(rewriter.getInsertionPoint());
        auto *atomicBlock = rewriter.createBlock(
            curBlock->getParent(), std::next(Region::iterator(curBlock)));

        // Setup the BlockArgument to return the result
        endBlock->addArgument({valueElemTy}, {loc});

        // Enter into predicate block
        rewriter.setInsertionPointToEnd(curBlock);
        LLVM::CondBrOp::create(rewriter, loc, pred, atomicBlock, endBlock,
                               undefVal);

        // Codegen the atomic-rmw instruction(s)
        rewriter.setInsertionPointToEnd(atomicBlock);
        Value atom =
            LLVM::AtomicRMWOp::create(rewriter, loc, *llvmAtomicBinOp, rmwPtr,
                                      valElements[i], *llvmAtomicMemOrdering,
                                      StringRef("device"))
                .getResult();
        LLVM::BrOp::create(rewriter, loc, atom, endBlock);
        rewriter.setInsertionPointToStart(endBlock);
        resultVals[i] = endBlock->getArgument(0);
        if (!tensorTy)
          resultPred = pred;
        continue;
      }

      std::string sTy;
      TIXBuilder tixBuilderAtomicRMW;
      // 16-bit -> "h", 32-bit -> "r", 64-bit -> "l"
      std::string tyId =
          getRegisterSizeCode(valueElemNBits * packed, /*is_float=*/false);

      TIXBuilder::Operand *dstOpr;
      if (vec > 1) {
        dstOpr = tixBuilderAtomicRMW.newListOperand();
        for (unsigned ii = 0; ii < vec; ++ii) {
          dstOpr->listAppend(
              tixBuilderAtomicRMW.newOperand("=" + tyId, /*init=*/true));
        }
      } else {
        dstOpr = tixBuilderAtomicRMW.newOperand("=" + tyId, /*init=*/true);
      }

      auto *ptrOpr = tixBuilderAtomicRMW.newAddrOperand(rmwPtr, "l");

      TIXBuilder::Operand *valOpr;
      if (vec > 1) {
        valOpr = tixBuilderAtomicRMW.newListOperand();
        for (unsigned ii = 0; ii < vec; ++ii) {
          valOpr->listAppend(
              tixBuilderAtomicRMW.newOperand(valElements[i + ii], tyId));
        }
      } else if (packed > 1) {
        Value rmwVal = b.undef(packedTy);
        for (int ii = 0; ii < packed; ++ii) {
          rmwVal = b.insert_element(packedTy, rmwVal, valElements[i + ii],
                                    b.i32_val(ii));
        }
        valOpr = tixBuilderAtomicRMW.newOperand(rmwVal, tyId);
      } else {
        valOpr = tixBuilderAtomicRMW.newOperand(valElements[i], tyId);
      }

      auto scope = stringifyMemSyncScope(op.getScope()).str();
      auto &atom = tixBuilderAtomicRMW.create("ppu.atom")->global().o(scope);
      auto rmwOp = stringifyRMWOp(atomicRmwAttr).str();
      auto sBits = std::to_string(valueElemNBits);
      switch (atomicRmwAttr) {
      case RMWOp::AND:
        sTy = "b" + sBits;
        break;
      case RMWOp::OR:
        sTy = "b" + sBits;
        break;
      case RMWOp::XOR:
        sTy = "b" + sBits;
        break;
      case RMWOp::ADD:
        sTy = "u" + sBits;
        break;
      case RMWOp::FADD:
        rmwOp = "add";
        rmwOp += (valueElemNBits == 16 ? ".noftz" : "");
        sTy = (valueElemTy.isBF16() ? "bf" : "f") + sBits;
        sTy += (packed == 2 && valueElemNBits == 16) ? "x2" : "";
        break;
      case RMWOp::MAX:
        sTy = "s" + sBits;
        break;
      case RMWOp::MIN:
        sTy = "s" + sBits;
        break;
      case RMWOp::UMAX:
        rmwOp = "max";
        sTy = "u" + sBits;
        break;
      case RMWOp::UMIN:
        rmwOp = "min";
        sTy = "u" + sBits;
        break;
      case RMWOp::XCHG:
        sTy = "b" + sBits;
        break;
      default:
        return failure();
      }
      std::string semStr;
      llvm::raw_string_ostream os(semStr);
      os << op.getSem();
      atom.o(semStr).o(rmwOp).v(vec).o(sTy);
      if (tensorTy) {
        atom(dstOpr, ptrOpr, valOpr).maybePredicate(pred);
        Type retType;
        if (vec > 1) {
          SmallVector<Type> retTys(vec, valueElemTy);
          retType = struct_ty(retTys);
        } else if (packed > 1) {
          retType = packedTy;
        } else {
          retType = valueElemTy;
        }

        Value ret = tixBuilderAtomicRMW.launch(rewriter, loc, retType);

        if (vec > 1) {
          for (unsigned ii = 0; ii < vec; ++ii) {
            resultVals[i + ii] = b.extract_val(valueElemTy, ret, ii);
          }
        } else if (packed > 1) {
          for (unsigned ii = 0; ii < packed; ++ii) {
            resultVals[i + ii] =
                b.extract_element(valueElemTy, ret, b.i32_val(ii));
          }
        } else {
          resultVals[i] = ret;
        }
      } else {
        atom(dstOpr, ptrOpr, valOpr).maybePredicate(pred);
        resultVals[i] = tixBuilderAtomicRMW.launch(rewriter, loc, valueElemTy);
        resultPred = pred;
      }
    }
    finalizeAtomicResults(op, rewriter, resultVals, valueElemTy, b, resultPred,
                          targetInfo, getTypeConverter());
    return success();
  }
};

struct AsyncCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncCopyGlobalToLocalOp>,
      public LoadStoreConversionBase {
  AsyncCopyGlobalToLocalOpConversion(LLVMTypeConverter &converter,
                                     const ppu::TargetInfo &targetInfo,
                                     ModuleAxisInfoAnalysis &axisAnalysisPass,
                                     PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncCopyGlobalToLocalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ctx = getContext();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value mask = op.getMask();
    Value other = op.getOther();
    auto funcOp = op->getParentOfType<FunctionOpInterface>();

    auto srcTy = op.getSrc().getType();
    auto dstTy = op.getResult().getType();
    auto resElemTy = getTypeConverter()->convertType(dstTy.getElementType());

    Value llDst = adaptor.getResult();
    Value llSrc = adaptor.getSrc();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    // %src
    auto srcElems = unpackUniqueTensorElements(loc, llSrc, rewriter);

    // %mask
    SmallVector<Value> maskElems;
    if (llMask) {
      maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
      assert(srcElems.size() == maskElems.size());
    }

    // We assume other = 0, see XXX(Keren) below
    // %other
    // SmallVector<Value> otherElems;
    // if (llOther) {
    //   otherElems = unpackLLElements(loc, llOther, rewriter);
    //   assert(srcElems.size() == otherElems.size());
    // }

    // zip(src, mask)
    SmallVector<Value> vals;
    auto ptrTy = srcElems[0].getType();
    auto structTy =
        LLVM::LLVMStructType::getLiteral(ctx, ArrayRef<Type>{ptrTy, i1_ty});
    for (int i = 0; i < srcElems.size(); i++) {
      Value packedArr = LLVM::UndefOp::create(rewriter, loc, structTy);
      packedArr = b.insert_val(packedArr, srcElems[i], 0);
      auto maskElem = llMask ? maskElems[i] : b.false_val();
      packedArr = b.insert_val(packedArr, maskElem, 1);
      vals.push_back(packedArr);
    }

    auto srcLayout = ttg::toLinearLayout(srcTy).removeZeroBasesAlongDim(
        str_attr("register"));

    // We can load N elements at a time if:
    //  1. Every group of N source pointers are contiguous.  For example, if
    //     N=2, then the pointers should be [x, x+1, y, y+1, ...].
    //  2. The mask (if present) has "alignment" N, meaning that each group of N
    //     mask bits are the same.  For example if N=2, the mask must be
    //     [x, x, y, y, ...].
    unsigned maxVec = getContiguity(op.getSrc());
    if (mask) {
      maxVec = std::min(maxVec, getMaskAlignment(mask));
    }
    // If the op has a contiguity hint use it to increase the vector size.
    maxVec = std::max(maxVec, op.getContiguity());
    // The maximum vector size is 128 bits on ppu GPUs.
    maxVec = std::min(maxVec, 128 / resElemTy.getIntOrFloatBitWidth());

    int vecBytes = maxVec * resElemTy.getIntOrFloatBitWidth() / 8;
    if (vecBytes < 4) {
      return emitError(loc, "cp.async does not support transfers smaller than "
                            "4 bytes; calculated this as ")
             << vecBytes << " bytes";
    }
    assert(vecBytes == 16 || vecBytes == 8 || vecBytes == 4);

    auto freeVarMasks = getFreeVariableMasks(srcTy);
    // NOTE(@peterbell10): We load redundant data on different CTAs, so the data
    // is available in each CTAs respective shared memory. Otherwise, we would
    // need an additional broadcast step to copy the data between CTAs.
    freeVarMasks[str_attr("block")] = 0;
    Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                         loc, targetInfo);

    auto emitCpAsync = [&b, threadPred, ptrTy, hasMask = bool(llMask)](
                           RewriterBase &rewriter, Location loc,
                           ArrayRef<Value> vals, Value shmemAddr, int startIdx,
                           VectorType vecTy,
                           Value ctaId) -> SmallVector<Value> {
      assert(!ctaId && "cp.async does not support cross-cta loads");
      assert(isa<VectorType>(vecTy));
      auto *ctx = rewriter.getContext();
      auto elemTy = vecTy.getElementType();
      auto nBytes = vecTy.getNumElements() * elemTy.getIntOrFloatBitWidth() / 8;
      assert(nBytes == 16 || nBytes == 8 || nBytes == 4);
      // Tune CG and CA.
      CacheModifier srcCacheModifier =
          nBytes == 16 ? CacheModifier::CG : CacheModifier::CA;

      auto structElem = vals[startIdx];
      auto srcElem = b.extract_val(ptrTy, structElem, 0);
      auto maskElem = b.extract_val(i1_ty, structElem, 1);

      TIXBuilder tixBuilder;
      auto &copyAsyncOp =
          *tixBuilder.create<TIXCpAsyncLoadInstr>(srcCacheModifier);
      auto *dstOperand = tixBuilder.newAddrOperand(shmemAddr, "r");
      auto *srcOperand = tixBuilder.newAddrOperand(srcElem, "l");
      auto *copySize = tixBuilder.newConstantOperand(nBytes);
      auto *srcSize = copySize;
      if (hasMask) {
        // We don't use predicate in this case, setting src-size to 0
        // if there's any mask. cp.async will automatically fill the
        // remaining slots with 0 if cp-size > src-size.
        // XXX(Keren): Always assume other = 0 for now.
        // When 'other != 0' is supported, we will need to fold the
        // op.getMask() and redundantDataMask() into the same predicate, the
        // way it is done for LoadOp.
        auto selectOp = b.select(maskElem, b.i32_val(nBytes), b.i32_val(0));
        srcSize = tixBuilder.newOperand(selectOp, "r");
      }
      copyAsyncOp(dstOperand, srcOperand, copySize, srcSize)
          .maybePredicate(threadPred);
      tixBuilder.launch(rewriter, loc, void_ty(ctx));
      return {};
    };

    // %dst
    auto smemObj =
        getSharedMemoryObjectFromStruct(loc, llDst, resElemTy, rewriter);
    auto smemLayout = ttg::toLinearLayout(dstTy);
    auto cvt = srcLayout.invertAndCompose(smemLayout);
    if (!cvt.isTrivialOver({str_attr("block")})) {
      return emitError(loc,
                       "cp.async does not support non-trivial block dimension");
    }
    auto affineOffset = smemObj.getShmemOffset(loc, rewriter, dstTy);
    auto maskSpanAffineOffset = SharedMemoryObject::getMaskSpanOffsets(dstTy);
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    lowerLdSt(loc, ctx, cvt, vals, resElemTy, smemObj.getBase(),
              /*paddingShifts=*/{}, affineOffset, maskSpanAffineOffset,
              /*affineBlockOffset=*/Value(), /*maskSpanAffineBlock=*/0, laneId,
              warpId, rewriter, targetInfo, maxVec, emitCpAsync);

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }
};

static LinearLayout getMsgToPackedOffsetLayout(ttg::MemDescType ty) {
  auto ctx = ty.getContext();
  auto kMsg = str_attr("msg");
  auto shapePerCTA = ttg::getShapePerCTA(ty);
  int rank = shapePerCTA.size();
  auto blockShape = mlir::triton::ppu_gpu::getTMABlockShape(
      ty, /*packedSize=*/true, ttg::TMAMode::Tiled);
  auto outDimNames = standardOutDimNames(ctx, rank);
  LinearLayout msgToOffset;
  for (int dim = 0; dim < rank; ++dim) {
    msgToOffset *=
        LinearLayout::strided1D(shapePerCTA[dim] / blockShape[dim],
                                blockShape[dim], kMsg, outDimNames[dim]);
  }
  msgToOffset *= getCGALayout(ty.getEncoding()).getLinearLayout();
  return msgToOffset;
}

static LinearLayout
getMsgToUnpackedOffsetLayout(const LinearLayout &packedLayout,
                             ttg::MemDescType ty) {
  auto isFp4Padded =
      cast<NVMMASharedEncodingAttr>(ty.getEncoding()).getFp4Padded();
  if (!isFp4Padded) {
    return packedLayout;
  }
  auto ctx = ty.getContext();
  auto rank = ty.getRank();
  auto kMsg = str_attr("msg");
  auto kLastDim = str_attr("dim" + Twine(rank - 1));
  // Multiply to offset by 2 in the last dimension
  auto unpackLayout = LinearLayout::zeros1D(1, kMsg, kLastDim, 2);
  return unpackLayout * packedLayout;
}

struct AsyncTMACopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::ppu_gpu::AsyncTMACopyGlobalToLocalOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::AsyncTMACopyGlobalToLocalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getCache() != triton::CacheModifier::NONE)
      return op.emitError("cache modifiers not supported yet");
    if (op.getEvict() != triton::EvictionPolicy::NORMAL)
      return op.emitError("eviction policy not supported yet");
    if (op.getIsVolatile())
      return op.emitError("volatile not supported yet");

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    ttg::MemDescType dstTy = op.getResult().getType();
    Type llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    auto barrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBarrier(),
        typeConverter->convertType(op.getBarrier().getType().getElementType()),
        rewriter);
    auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getResult(), llvmElemTy, rewriter);
    Value dstBase = dstMemObj.getShmemAffineBase(loc, rewriter, dstTy);
    auto voidTy = void_ty(op->getContext());
    auto id = getThreadId(rewriter, loc);

    auto mod = op->getParentOfType<ModuleOp>();
    int numWarps = ttg::lookupNumWarps(op);
    int warpSize = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
    Value warpID = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);
    Value pred = adaptor.getPred();
    // Select just one thread for the TMA copy. This also helps the compiler to
    // figure out that the op is uniform.
    pred = b.and_(pred, LLVM::PPU::createElectPredicate(loc, rewriter));

    auto smemTy = op.getResult().getType();
    Attribute encoding = smemTy.getEncoding();
    auto mmaEncoding = dyn_cast_or_null<NVMMASharedEncodingAttr>(encoding);

    auto shapePerCTA = ttg::getShapePerCTA(smemTy);
    int rank = op.getCoord().size();

    auto msgToPackedOffset = getMsgToPackedOffsetLayout(smemTy);
    auto smemLayout = ttg::toLinearLayout(smemTy);
    auto msgToShared = msgToPackedOffset.invertAndCompose(smemLayout);
    auto msgToOffset = getMsgToUnpackedOffsetLayout(msgToPackedOffset, smemTy);

    auto ctx = op.getContext();
    auto kMsg = str_attr("msg");
    auto kBlock = str_attr("block");
    const auto numCopies = msgToOffset.getInDimSize(kMsg);
    auto ctaId = ppugpu::ClusterCTAIdOp::create(rewriter, loc);
    uint32_t maskCGABroadcast =
        smemLayout.getFreeVariableMasks().lookup(kBlock);
    bool multicast =
        op->hasAttr("ppu.tma_multicast") && (maskCGABroadcast != 0);
    Value multicastMask;
    if (multicast) {
      Value ctaIdInGroup = b.and_(ctaId, b.i32_val(maskCGABroadcast));
      pred = b.and_(pred, b.icmp_eq(ctaIdInGroup, b.i32_val(0)));
      int numCTAs = ttg::lookupNumCTAs(op);
      uint32_t pattern = 0;
      for (int r = 0; r < numCTAs; ++r) {
        if ((r & ~maskCGABroadcast) == 0)
          pattern |= (1u << r);
      }
      Value groupBase = b.and_(ctaId, b.i32_val(~maskCGABroadcast));
      Value mask32 = b.shl(b.i32_val(pattern), groupBase);
      multicastMask = b.trunc(i16_ty, mask32);
    }

    // The bounding box inner dimension must be less than or equal to the
    // swizzle size.
    // We clamp the block size and the codegen will emit multiple copy
    // operations.
    for (int copyIdx = 0; copyIdx < numCopies; copyIdx += numWarps) {
      int numWarpsToCopy = std::min(numCopies - copyIdx, numWarps);
      if (numWarpsToCopy == 1)
        warpID = b.i32_val(0);
      Value boxPred =
          b.and_(pred, b.icmp_ult(id, b.i32_val(numWarpsToCopy * warpSize)));
      ::mlir::triton::ppu::TIXBuilder tixBuilderTMA;
      Type elemPtrTy = ptr_ty(rewriter.getContext(), 3);
      Value copyIdxVal = b.add(warpID, b.i32_val(copyIdx));
      Value shMemOffset =
          applyLinearLayout(loc, rewriter, msgToShared,
                            {{kMsg, copyIdxVal}, {kBlock, ctaId}})[0]
              .second;
      Value shMemPtr = b.gep(elemPtrTy, llvmElemTy, dstBase, shMemOffset);
      SmallVector<TIXBuilder::Operand *> operands = {
          tixBuilderTMA.newOperand(boxPred, "b"),
          tixBuilderTMA.newOperand(shMemPtr, "r"),
          tixBuilderTMA.newOperand(adaptor.getDesc(), "l")};
      std::string tmaInst =
          "@$0 cp.async.bulk.tensor." + std::to_string(rank) +
          "d.shared::cluster.global.mbarrier::complete_tx::bytes" +
          std::string(multicast ? ".multicast::cluster" : "") + " [$1], [$2, {";

      auto offsets = applyLinearLayout(loc, rewriter, msgToOffset,
                                       {{kMsg, copyIdxVal}, {kBlock, ctaId}});
      int operandIdx = 3;
      for (int i = 0; i < rank; i++) {
        Value coord = adaptor.getCoord()[rank - i - 1];
        if (ppu_gpu::isFp4Padded(op.getDesc().getType().getSharedLayout()) &&
            i == 0)
          coord = b.mul(coord, b.i32_val(2));
        if (i < offsets.size())
          coord = b.add(coord, offsets[offsets.size() - i - 1].second);
        operands.push_back(tixBuilderTMA.newOperand(coord, "r"));
        tmaInst += "$" + std::to_string(operandIdx++);
        if (i != rank - 1)
          tmaInst += ", ";
      }
      operands.push_back(
          tixBuilderTMA.newOperand(barrierMemObj.getBase(), "r"));
      tmaInst += "}], [$" + std::to_string(operandIdx++) + "]";
      if (multicast) {
        operands.push_back(tixBuilderTMA.newOperand(multicastMask, "h"));
        tmaInst += ", $" + std::to_string(operandIdx++);
      }
      tmaInst += ";";

      auto &tma = *tixBuilderTMA.create(tmaInst);
      tma(operands, /*onlyAttachMLIRArgs=*/true);
      tixBuilderTMA.launch(rewriter, loc, voidTy);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

LogicalResult convertTMAStoreLikeOp(Operation *op,
                                    const TypeConverter *typeConverter,
                                    ConversionPatternRewriter &rewriter,
                                    Value tmaPtr, ttg::MemDescType srcTy,
                                    Value src, ValueRange coords,
                                    const std::string &tmaInst) {
  auto loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type llvmElemTy = typeConverter->convertType(srcTy.getElementType());
  auto dstMemObj =
      LLVM::getSharedMemoryObjectFromStruct(loc, src, llvmElemTy, rewriter);
  Value dstBase = dstMemObj.getShmemAffineBase(loc, rewriter, srcTy);
  auto voidTy = void_ty(op->getContext());
  auto id = getThreadId(rewriter, loc);
  // Select just one thread for the TMA copy. This also helps the compiler to
  // figure out that the op is uniform.
  Value pred = LLVM::PPU::createElectPredicate(loc, rewriter);

  auto mod = op->getParentOfType<ModuleOp>();
  int numWarps = ttg::lookupNumWarps(op);
  int warpSize = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
  Value warpID = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);
  auto shapePerCTA = ttg::getShapePerCTA(srcTy);

  auto rank = coords.size();

  auto msgToPackedOffset = getMsgToPackedOffsetLayout(srcTy);
  auto smemLayout = ttg::toLinearLayout(srcTy);
  auto msgToShared = msgToPackedOffset.invertAndCompose(smemLayout);
  auto msgToOffset = getMsgToUnpackedOffsetLayout(msgToPackedOffset, srcTy);

  auto ctx = op->getContext();
  auto kMsg = str_attr("msg");
  auto kBlock = str_attr("block");
  auto numCopies = msgToOffset.getInDimSize(kMsg);
  auto zero = b.i32_val(0);
  auto ctaId = ppugpu::ClusterCTAIdOp::create(rewriter, loc);
  uint32_t maskCGABroadcast = smemLayout.getFreeVariableMasks().lookup(kBlock);
  if (maskCGABroadcast != 0) {
    // Stores and reductions operate from CTA-local shared memory, so if the
    // source tile is broadcast across CTAs only the lead CTA should issue the
    // TMA message.
    Value ctaIdInGroup = b.and_(ctaId, b.i32_val(maskCGABroadcast));
    pred = b.and_(pred, b.icmp_eq(ctaIdInGroup, zero));
  }

  for (int copyIdx = 0; copyIdx < numCopies; copyIdx += numWarps) {
    int numWarpsToCopy = std::min(numCopies - copyIdx, numWarps);
    if (numWarpsToCopy == 1)
      warpID = b.i32_val(0);
    Value boxPred =
        b.and_(pred, b.icmp_ult(id, b.i32_val(numWarpsToCopy * warpSize)));
    ::mlir::triton::ppu::TIXBuilder tixBuilderTMA;
    Type elemPtrTy = ptr_ty(rewriter.getContext(), 3);
    Value copyIdxVal = b.add(warpID, b.i32_val(copyIdx));
    Value shMemOffset =
        applyLinearLayout(loc, rewriter, msgToShared,
                          {{kMsg, copyIdxVal}, {kBlock, ctaId}})[0]
            .second;
    Value shMemPtr = b.gep(elemPtrTy, llvmElemTy, dstBase, shMemOffset);
    SmallVector<TIXBuilder::Operand *> operands = {
        tixBuilderTMA.newOperand(boxPred, "b"),
        tixBuilderTMA.newOperand(tmaPtr, "l")};

    auto offsets = applyLinearLayout(loc, rewriter, msgToOffset,
                                     {{kMsg, copyIdxVal}, {kBlock, ctaId}});
    for (int i = 0; i < rank; i++) {
      Value coord = coords[rank - i - 1];
      if (i < offsets.size())
        coord = b.add(coord, offsets[offsets.size() - i - 1].second);
      operands.push_back(tixBuilderTMA.newOperand(coord, "r"));
    }
    operands.push_back(tixBuilderTMA.newOperand(shMemPtr, "r"));
    auto &tma = *tixBuilderTMA.create(tmaInst);
    tma(operands, /*onlyAttachMLIRArgs=*/true);
    tixBuilderTMA.launch(rewriter, loc, voidTy);
  }

  // TODO: Separate the syncronizations operations into separate TTGIR ops to
  // be able to schedule them at the high level.
  NVVM::CpAsyncBulkCommitGroupOp::create(rewriter, loc);

  rewriter.eraseOp(op);
  return success();
};

struct AsyncTMACopyLocalToGlobalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::ppu_gpu::AsyncTMACopyLocalToGlobalOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::AsyncTMACopyLocalToGlobalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::ostringstream tmaInst;
    auto rank = op.getCoord().size();
    tmaInst << "@$0 cp.async.bulk.tensor." << rank;
    tmaInst << "d.global.shared::cta.bulk_group [$1, {";
    int operandIdx = 2;
    for (int i = 0; i < rank; i++) {
      tmaInst << "$" << operandIdx++;
      if (i != rank - 1)
        tmaInst << ", ";
    }
    tmaInst << "}], [$" << (operandIdx++) << "];";
    return convertTMAStoreLikeOp(op, typeConverter, rewriter, adaptor.getDesc(),
                                 op.getSrc().getType(), adaptor.getSrc(),
                                 adaptor.getCoord(), tmaInst.str());
  }
};

struct AsyncTMAReduceOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::AsyncTMAReduceOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::AsyncTMAReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::ostringstream tmaInst;
    auto rank = op.getCoord().size();
    auto kind = stringifyDescriptorReduceKind(op.getKind());
    tmaInst << "@$0 cp.reduce.async.bulk.tensor." << rank;
    tmaInst << "d.global.shared::cta." << kind.str() << ".bulk_group [$1, {";
    int operandIdx = 2;
    for (int i = 0; i < rank; i++) {
      tmaInst << "$" << operandIdx++;
      if (i != rank - 1)
        tmaInst << ", ";
    }
    tmaInst << "}], [$" << (operandIdx++) << "];";
    return convertTMAStoreLikeOp(op, typeConverter, rewriter, adaptor.getDesc(),
                                 op.getSrc().getType(), adaptor.getSrc(),
                                 adaptor.getCoord(), tmaInst.str());
  }
};

static LinearLayout getUnswizzledLayout(triton::gpu::MemDescType type) {
  auto mmaEncoding = dyn_cast<NVMMASharedEncodingAttr>(type.getEncoding());
  if (!mmaEncoding) {
    assert(isa<ttg::SwizzledSharedEncodingAttr>(type.getEncoding()));
    return ttg::toLinearLayout(type);
  }
  // TMA gather/scatter only supports tiled mode
  return ttg::nvmmaSharedToLinearLayout(
      ttg::dropPipeliningDim(type.getAllocShape(), type.getEncoding()),
      mmaEncoding, ttg::TMAMode::Tiled, /*disableSwizzle=*/true);
}

// This function is shared between the TMA gather and scatter lowerings. It
// handles the logic for iterating over the x offset values in groups of 4
// consecutive indices and mapping them to the appropriate shared memory offset.
//
// This invokes a callback with the predicate, shared memory offset, y offset,
// and x offsets.
static LogicalResult iterateGatherScatterIndices(
    Operation *op, ConversionPatternRewriter &rewriter,
    const TypeConverter &typeConverter,
    mlir::TypedValue<RankedTensorType> xCoords,
    mlir::TypedValue<ttg::MemDescType> smem, Value smemObjValue,
    Value xOffsetsValue, Value yOffsetValue, Value pred,
    function_ref<void(Value, Value, Value, ArrayRef<Value>)> callback) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  StringAttr kDim1 = str_attr("dim1");
  StringAttr kMsg = str_attr("msg");
  StringAttr kRegister = str_attr("register");
  StringAttr kLane = str_attr("lane");
  StringAttr kWarp = str_attr("warp");
  StringAttr kBlock = str_attr("block");

  // Each warp can issue a distinct `gather4` instruction that loads 4 rows into
  // consecutive shared memory. Thus, the layout of the x offsets must be such
  // that 4 consecutive elements are broadcasted to a warp.
  LinearLayout xCoordsLayout = triton::gpu::toLinearLayout(xCoords.getType());
  xCoordsLayout = xCoordsLayout.removeZeroBasesAlongDim(kRegister);
  if (xCoordsLayout.getInDimSize(kRegister) < 4)
    return op->emitError("must have at least 4 x offsets per warp");
  // Check that the first two bases are [1] and [2].
  for (unsigned i : {0, 1}) {
    if (xCoordsLayout.getBasis(kRegister, i).front() != (1 << i))
      return op->emitError(
          "x offsets are not grouped by 4 contiguous elements");
  }

  triton::gpu::MemDescType smemType = smem.getType();
  // `NVMMASharedEncodingAttr` means the core matrix tiles are placed next to
  // each other in shared memory, which lines up with how `gather4` loads data.
  auto enc = dyn_cast<NVMMASharedEncodingAttr>(smemType.getEncoding());
  if (!enc)
    return op->emitError("requires dst encoding NVMMASharedEncodingAttr");
  if (enc.getFp4Padded())
    yOffsetValue = b.mul(yOffsetValue, b.i32_val(2));
  Type llvmElemTy = typeConverter.convertType(smemType.getElementType());
  auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, smemObjValue,
                                                       llvmElemTy, rewriter);
  bool crossCTA =
      LLVM::SharedMemoryObject::getMaskSpanOffsetsAndBlocks(smemType).second;

  unsigned threadsPerWarp = xCoordsLayout.getInDimSize(kLane);

  // Each gather4 instructions reads contigDimSize columns, 4 rows at a time.
  auto shapePerCTA = ttg::getShapePerCTA(smemType);
  auto tmaBlockShape = mlir::triton::ppu_gpu::getTMABlockShape(
      smemType, /*packedSize=*/true, ttg::TMAMode::Tiled);
  unsigned innerBlockSize = shapePerCTA.back();
  unsigned contigDimSize = tmaBlockShape.back();
  unsigned numMessagesPerRow = ceil<unsigned>(innerBlockSize, contigDimSize);

  // `xCoordsLayout` maps the register ID into dim0. Tile dim1 by adding a new
  // dimension representing the TMA message ID.
  assert(innerBlockSize % numMessagesPerRow == 0);
  assert(llvm::isPowerOf2_32(numMessagesPerRow));
  unsigned msgSize = innerBlockSize / numMessagesPerRow;
  LinearLayout msgToCol =
      LinearLayout::strided1D(numMessagesPerRow, msgSize, kMsg, kDim1);
  LinearLayout msgToOffset = getMsgToPackedOffsetLayout(smemType);
  LinearLayout msgLayout = xCoordsLayout * msgToCol;
  auto msgBases = msgLayout.getBases();
  for (auto [bit, basis] : llvm::enumerate(msgBases[kBlock]))
    basis.back() = msgToOffset.getBasis(kBlock, bit, kDim1);
  auto msgOutDims = msgLayout.getOutDims();
  msgOutDims[msgLayout.getOutDimIndex(kDim1)].second =
      smemType.getShape().back();
  msgLayout = LinearLayout(std::move(msgBases), msgOutDims,
                           /*requireSurjective=*/false);

  // `gather4` will put the segments of the 4 rows consecutively in
  // shared memory. However, if the 4 rows are smaller than the shared memory
  // swizzle tile size, e.g. [4, 32] vs. [8, 32], then, for example, the address
  // of the 0th element of row 4 will not be at the start of the segment.
  LinearLayout sharedLayout = getUnswizzledLayout(smemType);
  LinearLayout msgToShared =
      invertAndComposeLocal(sharedLayout, msgLayout, {kBlock});

  // If there are too few rows, warps will have redundant data.
  auto freeVars = xCoordsLayout.getFreeVariableMasks();
  unsigned warpMask = freeVars[kWarp];
  if (freeVars[kLane] != (threadsPerWarp - 1))
    return op->emitError("x offsets must be broadcasted across each warp");

  Value warpId = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);
  Value blockId = ppugpu::ClusterCTAIdOp::create(rewriter, loc);
  auto ctaOffsets = applyLinearLayout(
      loc, rewriter, msgToOffset, {{kMsg, b.i32_val(0)}, {kBlock, blockId}});
  assert(ctaOffsets.size() == 2 && ctaOffsets.back().first == kDim1);
  yOffsetValue = b.add(yOffsetValue, ctaOffsets.back().second);

  // Mask out warps with redundant x offsets.
  pred = b.and_(pred,
                b.icmp_eq(b.i32_val(0), b.and_(warpId, b.i32_val(warpMask))));
  // Select one thread in each warp to issue the gather4 messages.
  pred = b.and_(pred, LLVM::PPU::createElectPredicate(loc, rewriter));

  SmallVector<Value> xOffsets =
      unpackUniqueTensorElements(loc, xOffsetsValue, rewriter);
  // Lane ID doesn't matter.
  Value laneId = b.i32_val(0);
  for (auto regId : seq<unsigned>(0, xOffsets.size(), 4)) {
    Value regIdVal = b.i32_val(regId);

    for (auto msgId : llvm::seq(numMessagesPerRow)) {
      Value msgIdVal = b.i32_val(msgId);

      auto result = applyLinearLayout(loc, rewriter, msgToShared,
                                      {{kRegister, regIdVal},
                                       {kLane, laneId},
                                       {kWarp, warpId},
                                       {kBlock, blockId},
                                       {kMsg, msgIdVal}});
      assert(result.size() == 2 && result.front().first == "offset" &&
             result.back().first == "block");
      auto [shMemPtr, targetCTA] = materializeLocalAddrs(
          loc, smemType, smemObj, llvmElemTy,
          {{result.front().second, result.back().second}}, rewriter)[0];
      if (crossCTA) {
        shMemPtr = NVVM::MapaOp::create(rewriter, loc, ptr_ty(ctx, 7), shMemPtr,
                                        targetCTA);
      }
      Value yOffset = b.add(yOffsetValue, b.i32_val(msgId * msgSize));

      callback(pred, shMemPtr, yOffset, ArrayRef(xOffsets).slice(regId, 4));
    };
  }

  return success();
}

struct AsyncTMAGatherOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::AsyncTMAGatherOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::AsyncTMAGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

LogicalResult AsyncTMAGatherOpConversion::matchAndRewrite(
    triton::ppu_gpu::AsyncTMAGatherOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();

  LLVM::LLVMVoidType voidTy = void_ty(op->getContext());
  auto barrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
      loc, adaptor.getBarrier(),
      typeConverter->convertType(op.getBarrier().getType().getElementType()),
      rewriter);

  // Callback to generate the gather4 instruction.
  auto callback = [&](Value pred, Value shMemPtr, Value yOffset,
                      ArrayRef<Value> xOffsets) {
    std::string tmaInst = "@$0 cp.async.bulk.tensor.2d.tile::gather4.shared"
                          "::cta.global.mbarrier::complete_tx::bytes "
                          "[$1], [$2, {$3, $4, $5, $6, $7}], [$8];";

    TIXBuilder tixBuilder;
    SmallVector<TIXBuilder::Operand *, 9> operands{
        // clang-format off
        tixBuilder.newOperand(pred, "b"),
        tixBuilder.newOperand(shMemPtr, "r"),
        tixBuilder.newOperand(adaptor.getDesc(), "l"),
        tixBuilder.newOperand(yOffset, "r")
        // clang-format on
    };
    for (Value xOffset : xOffsets)
      operands.push_back(tixBuilder.newOperand(xOffset, "r"));
    operands.push_back(tixBuilder.newOperand(barrierMemObj.getBase(), "r"));

    auto &tma = *tixBuilder.create(tmaInst);
    tma(operands, /*attachOnlyMLIRArgs=*/true);
    tixBuilder.launch(rewriter, loc, voidTy);
  };

  if (failed(iterateGatherScatterIndices(
          op, rewriter, *getTypeConverter(), op.getXOffsets(), op.getResult(),
          adaptor.getResult(), adaptor.getXOffsets(), adaptor.getYOffset(),
          adaptor.getPred(), callback)))
    return failure();

  rewriter.eraseOp(op);
  return success();
}

struct AsyncTMAScatterOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::AsyncTMAScatterOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::AsyncTMAScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

LogicalResult AsyncTMAScatterOpConversion::matchAndRewrite(
    triton::ppu_gpu::AsyncTMAScatterOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  LLVM::LLVMVoidType voidTy = void_ty(op->getContext());

  // Callback to generate the scatter4 instruction.
  auto callback = [&](Value pred, Value shMemPtr, Value yOffset,
                      ArrayRef<Value> xOffsets) {
    std::string tmaInst = "@$0 cp.async.bulk.tensor.2d.tile::scatter4.global"
                          ".shared::cta.bulk_group "
                          "[$1, {$2, $3, $4, $5, $6}], [$7];";

    TIXBuilder tixBuilder;
    SmallVector<TIXBuilder::Operand *, 8> operands{
        // clang-format off
        tixBuilder.newOperand(pred, "b"),
        tixBuilder.newOperand(adaptor.getDesc(), "l"),
        tixBuilder.newOperand(yOffset, "r")
        // clang-format on
    };
    for (Value xOffset : xOffsets)
      operands.push_back(tixBuilder.newOperand(xOffset, "r"));
    operands.push_back(tixBuilder.newOperand(shMemPtr, "r"));

    auto &tma = *tixBuilder.create(tmaInst);
    tma(operands, /*attachOnlyMLIRArgs=*/true);
    tixBuilder.launch(rewriter, loc, voidTy);
  };

  if (failed(iterateGatherScatterIndices(
          op, rewriter, *getTypeConverter(), op.getXOffsets(), op.getSrc(),
          adaptor.getSrc(), adaptor.getXOffsets(), adaptor.getYOffset(),
          /*pred=*/b.true_val(), callback)))
    return failure();

  // TODO: Separate the syncronizations operations into separate TTGIR ops to
  // be able to schedule them at the high level.
  NVVM::CpAsyncBulkCommitGroupOp::create(rewriter, loc);

  rewriter.eraseOp(op);
  return success();
}

struct AsyncCopyMbarrierArriveOpConversion
    : public ConvertOpToLLVMPattern<
          triton::ppu_gpu::AsyncCopyMbarrierArriveOp> {
  using ConvertOpToLLVMPattern<
      triton::ppu_gpu::AsyncCopyMbarrierArriveOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::AsyncCopyMbarrierArriveOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto noinc = op.getNoIncrement();
    auto barrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBarrier(),
        typeConverter->convertType(op.getBarrier().getType().getElementType()),
        rewriter);
    NVVM::CpAsyncMBarrierArriveOp::create(rewriter, loc,
                                          barrierMemObj.getBase(), noinc);
    op->erase();
    return success();
  }
};

struct AsyncWaitOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncWaitOp> {
  using ConvertOpToLLVMPattern<
      triton::gpu::AsyncWaitOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto num = op->getAttrOfType<IntegerAttr>("num");
    NVVM::CpAsyncWaitGroupOp::create(rewriter, loc, num);

    // Drop the result token.
    TritonLLVMOpBuilder b(loc, rewriter);
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }
};

struct AsyncCommitGroupOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncCommitGroupOp> {
  using ConvertOpToLLVMPattern<
      triton::gpu::AsyncCommitGroupOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncCommitGroupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    NVVM::CpAsyncCommitGroupOp::create(rewriter, loc);

    // Drop the result token.
    TritonLLVMOpBuilder b(loc, rewriter);
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }
};

struct TMAStoreWaitOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::TMAStoreWaitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::TMAStoreWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<NVVM::CpAsyncBulkWaitGroupOp>(
        op, op.getPendingsAttr(), op.getReadOnlyAttr());
    return success();
  }
};

} // namespace

void mlir::triton::ppu::populateLoadStoreOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    int computeCapability, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, PatternBenefit benefit) {
  patterns.add<AsyncCopyGlobalToLocalOpConversion, AtomicCASOpConversion,
               AtomicRMWOpConversion>(typeConverter, targetInfo,
                                      axisInfoAnalysis, benefit);
  patterns.add<LoadOpConversion, StoreOpConversion>(
      typeConverter, targetInfo, computeCapability, axisInfoAnalysis, benefit);
  patterns.add<AsyncAIUCopyGlobalToLocalOpConversion>(
      typeConverter, targetInfo, axisInfoAnalysis, benefit);
  patterns.add<AsyncCommitGroupOpConversion, AsyncWaitOpConversion,
               AsyncCopyMbarrierArriveOpConversion>(typeConverter, benefit);
  patterns.add<AsyncTMACopyGlobalToLocalOpConversion,
               AsyncTMACopyLocalToGlobalOpConversion,
               AsyncTMAReduceOpConversion, AsyncTMAGatherOpConversion,
               AsyncTMAScatterOpConversion, TMAStoreWaitOpConversion>(
      typeConverter, benefit);
}
