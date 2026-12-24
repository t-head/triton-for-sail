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
#include "PatternTritonGPUOpToLLVM.h"
#include "Utility.h"

#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"

using namespace mlir;
using namespace mlir::triton;

using ::mlir::triton::gpu::getShapePerCTA;
using ::mlir::triton::gpu::PPUMmaEncodingAttr;

LogicalResult convertPPUMmaV1(triton::DotOp op, triton::DotOp::Adaptor adaptor,
                              const LLVMTypeConverter *typeConverter,
                              ConversionPatternRewriter &rewriter);

LogicalResult convertPPUMmaV1m8(triton::DotOp op,
                                triton::DotOp::Adaptor adaptor,
                                const LLVMTypeConverter *typeConverter,
                                ConversionPatternRewriter &rewriter);

LogicalResult convertPPUMmaV2(triton::DotOp op, triton::DotOp::Adaptor adaptor,
                              const LLVMTypeConverter *typeConverter,
                              ConversionPatternRewriter &rewriter);

LogicalResult convertPPUMmaV2DotScaled(triton::DotScaledOp op,
                                       triton::DotScaledOp::Adaptor adaptor,
                                       const LLVMTypeConverter *typeConverter,
                                       ConversionPatternRewriter &rewriter);

LogicalResult convertPPUMmaV3(triton::DotOp op, triton::DotOp::Adaptor adaptor,
                              const LLVMTypeConverter *typeConverter,
                              ConversionPatternRewriter &rewriter);

LogicalResult convertPPUMmaV3n8(triton::DotOp op,
                                triton::DotOp::Adaptor adaptor,
                                const LLVMTypeConverter *typeConverter,
                                ConversionPatternRewriter &rewriter);

LogicalResult convertMMADotScaledPPUV17(triton::DotScaledOp op,
                                        triton::DotScaledOp::Adaptor adaptor,
                                        const LLVMTypeConverter *typeConverter,
                                        ConversionPatternRewriter &rewriter);

LogicalResult
convertMMADotScaledPPUV17n8(triton::DotScaledOp op,
                            triton::DotScaledOp::Adaptor adaptor,
                            const LLVMTypeConverter *typeConverter,
                            ConversionPatternRewriter &rewriter);

LogicalResult convertPPUWGMMA(triton::ppu_gpu::WarpGroupDotOp op,
                              triton::ppu_gpu::WarpGroupDotOp::Adaptor adaptor,
                              const LLVMTypeConverter *typeConverter,
                              ConversionPatternRewriter &rewriter,
                              Value thread);
LogicalResult
convertWGMMAScaled(triton::ppu_gpu::WarpGroupDotScaledOp op,
                   triton::ppu_gpu::WarpGroupDotScaledOp::Adaptor adaptor,
                   const LLVMTypeConverter *typeConverter,
                   ConversionPatternRewriter &rewriter, Value thread);

namespace {
struct ScaledDotOpConversion
    : public ConvertOpToLLVMPattern<triton::DotScaledOp> {
  using ConvertOpToLLVMPattern<triton::DotScaledOp>::ConvertOpToLLVMPattern;

  ScaledDotOpConversion(LLVMTypeConverter &converter, int computeCapability,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::DotScaledOp>(converter, benefit),
        computeCapability(computeCapability) {}

  LogicalResult
  matchAndRewrite(triton::DotScaledOp op, triton::DotScaledOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    PPUMmaEncodingAttr mmaLayout = dyn_cast<PPUMmaEncodingAttr>(
        cast<RankedTensorType>(op.getResult().getType()).getEncoding());
    if (mmaLayout) {
      if (mmaLayout.isPPU0015())
        return convertPPUMmaV2DotScaled(op, adaptor, getTypeConverter(),
                                        rewriter);
      else if (mmaLayout.isPPU0017()) {
        if (mmaLayout.getInstrShape().back() == 8)
          return convertMMADotScaledPPUV17n8(op, adaptor, getTypeConverter(),
                                             rewriter);
        return convertMMADotScaledPPUV17(op, adaptor, getTypeConverter(),
                                         rewriter);
      }
      llvm::report_fatal_error(
          "Unsupported MMA kind found when converting DotScaledOp to LLVM.");
    }
    llvm::report_fatal_error(
        "Unsupported DotScaledOp found when converting TritonGPU to LLVM.");
  }

private:
  int computeCapability;
};

struct DotOpConversion : public ConvertOpToLLVMPattern<triton::DotOp> {
  using ConvertOpToLLVMPattern<triton::DotOp>::ConvertOpToLLVMPattern;

  DotOpConversion(LLVMTypeConverter &converter, int computeCapability,
                  PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::DotOp>(converter, benefit),
        computeCapability(computeCapability) {}

  LogicalResult
  matchAndRewrite(triton::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // D = A * B + C
    Value A = op.getA();
    Value D = op.getResult();

    PPUMmaEncodingAttr mmaLayout = dyn_cast<PPUMmaEncodingAttr>(
        cast<RankedTensorType>(D.getType()).getEncoding());
    if (mmaLayout) {
      if (mmaLayout.getVersionMajor() == 1) {
        auto instrShape = mmaLayout.getInstrShape();
        if (instrShape.size() >= 2 && instrShape[instrShape.size() - 2] == 8) {
          return convertPPUMmaV1m8(op, adaptor, getTypeConverter(), rewriter);
        }
        return convertPPUMmaV1(op, adaptor, getTypeConverter(), rewriter);
      } else if (mmaLayout.getVersionMajor() == 2) {
        return convertPPUMmaV2(op, adaptor, getTypeConverter(), rewriter);
      } else if (mmaLayout.getVersionMajor() == 3) {
        auto instrShape = mmaLayout.getInstrShape();
        if (instrShape.size() >= 2 && instrShape[instrShape.size() - 1] == 8) {
          return convertPPUMmaV3n8(op, adaptor, getTypeConverter(), rewriter);
        }
        return convertPPUMmaV3(op, adaptor, getTypeConverter(), rewriter);
      }

      llvm::report_fatal_error(
          "Unsupported MMA kind found when converting DotOp to LLVM.");
    }

    if (isa<BlockedEncodingAttr>(
            cast<RankedTensorType>(D.getType()).getEncoding()))
      return convertFMADot(op, adaptor, getTypeConverter(), rewriter);

    llvm::report_fatal_error(
        "Unsupported DotOp found when converting TritonGPU to LLVM.");
  }

private:
  int computeCapability;
};

struct WarpGroupDotOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::WarpGroupDotOp> {
  using ConvertOpToLLVMPattern<
      triton::ppu_gpu::WarpGroupDotOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::WarpGroupDotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    return convertPPUWGMMA(op, adaptor, getTypeConverter(), rewriter,
                           getThreadId(rewriter, loc));
  }
};

struct WarpGroupDotScaledOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::WarpGroupDotScaledOp> {
  using ConvertOpToLLVMPattern<
      triton::ppu_gpu::WarpGroupDotScaledOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::WarpGroupDotScaledOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    return convertWGMMAScaled(op, adaptor, getTypeConverter(), rewriter,
                              getThreadId(rewriter, loc));
  }
};
struct WarpGroupDotWaitOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::WarpGroupDotWaitOp> {
  using ConvertOpToLLVMPattern<
      triton::ppu_gpu::WarpGroupDotWaitOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::WarpGroupDotWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto pendings = op.getPendings();
    Location loc = op.getLoc();
    ValueRange inputs = adaptor.getInputs();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type i32Ty = rewriter.getI32Type();

    // Pack homogeneous 8-bit / 16-bit register structs into i32 words matching
    // WGMMA.cpp::loadReg so LLVM CSEs with packed operand-A registers and
    // WGMMAWaitGroupOpPattern never sees unsupported sub-16-bit elements.
    auto getSub32PackCount = [](LLVM::LLVMStructType structType) -> unsigned {
      ArrayRef<Type> body = structType.getBody();
      if (body.empty())
        return 0;
      Type elemTy = body.front();
      if (!elemTy.isIntOrFloat())
        return 0;
      unsigned bits = elemTy.getIntOrFloatBitWidth();
      if (bits != 8 && bits != 16)
        return 0;
      unsigned packCount = 32 / bits;
      if (body.size() % packCount != 0)
        return 0;
      if (!llvm::all_of(body, [&](Type t) { return t == elemTy; }))
        return 0;
      return packCount;
    };

    SmallVector<unsigned> packCounts;
    packCounts.reserve(inputs.size());
    bool anyPacked = false;
    SmallVector<Type> types;
    for (Type type : inputs.getTypes()) {
      auto structType = dyn_cast<LLVM::LLVMStructType>(type);
      if (!structType)
        return failure();
      unsigned packCount = getSub32PackCount(structType);
      packCounts.push_back(packCount);
      if (packCount > 0) {
        anyPacked = true;
        types.append(structType.getBody().size() / packCount, i32Ty);
      } else {
        llvm::append_range(types, structType.getBody());
      }
    }

    if (inputs.size() == 1 && !anyPacked) {
      rewriter.replaceOpWithNewOp<triton::ppugpu::WGMMAWaitGroupOp>(
          op, inputs.front(), pendings);
      return success();
    }

    auto packedType =
        LLVM::LLVMStructType::getLiteral(rewriter.getContext(), types);
    Value packed = LLVM::UndefOp::create(rewriter, loc, packedType);
    unsigned outputStructIndex = 0;
    for (auto [inputIdx, input] : llvm::enumerate(inputs)) {
      auto structType = cast<LLVM::LLVMStructType>(input.getType());
      ArrayRef<Type> body = structType.getBody();
      unsigned packCount = packCounts[inputIdx];
      if (packCount > 0) {
        Type elemTy = body.front();
        Type vecTy = vec_ty(elemTy, packCount);
        for (size_t i = 0; i < body.size(); i += packCount) {
          Value vec = LLVM::UndefOp::create(rewriter, loc, vecTy);
          for (unsigned j = 0; j < packCount; ++j) {
            Value elem = LLVM::ExtractValueOp::create(
                rewriter, loc, input, static_cast<int64_t>(i + j));
            vec = b.insert_element(vecTy, vec, elem, b.i32_val(j));
          }
          Value word = b.bitcast(vec, i32Ty);
          packed = LLVM::InsertValueOp::create(rewriter, loc, packedType,
                                               packed, word,
                                               outputStructIndex++);
        }
      } else {
        for (size_t i = 0; i < body.size(); ++i) {
          Value value = LLVM::ExtractValueOp::create(
              rewriter, loc, input, static_cast<int64_t>(i));
          packed = LLVM::InsertValueOp::create(rewriter, loc, packedType,
                                               packed, value,
                                               outputStructIndex++);
        }
      }
    }

    Value packedOutput = triton::ppugpu::WGMMAWaitGroupOp::create(
        rewriter, loc, packed, pendings);
    // Unpack the output into the original struct types.
    SmallVector<Value> outputs;
    outputs.reserve(inputs.size());
    outputStructIndex = 0;
    for (auto [inputIdx, type] : llvm::enumerate(inputs.getTypes())) {
      auto structType = cast<LLVM::LLVMStructType>(type);
      ArrayRef<Type> body = structType.getBody();
      unsigned packCount = packCounts[inputIdx];
      unsigned numWords =
          packCount > 0 ? static_cast<unsigned>(body.size() / packCount)
                        : static_cast<unsigned>(body.size());
      if (op.getResult(static_cast<unsigned>(inputIdx)).use_empty()) {
        // Pure liveness pin (MemDesc or RS-WGMMA register A): skip dead
        // unpacking while keeping the tied wait inputs live.
        outputs.push_back(LLVM::UndefOp::create(rewriter, loc, structType));
        outputStructIndex += numWords;
        continue;
      }
      Value unpacked = LLVM::UndefOp::create(rewriter, loc, structType);
      if (packCount > 0) {
        Type elemTy = body.front();
        Type vecTy = vec_ty(elemTy, packCount);
        for (size_t i = 0; i < body.size(); i += packCount) {
          Value word = LLVM::ExtractValueOp::create(
              rewriter, loc, packedOutput, outputStructIndex++);
          Value vec = b.bitcast(word, vecTy);
          for (unsigned j = 0; j < packCount; ++j) {
            Value elem = b.extract_element(elemTy, vec, b.i32_val(j));
            unpacked = LLVM::InsertValueOp::create(
                rewriter, loc, structType, unpacked, elem,
                static_cast<int64_t>(i + j));
          }
        }
      } else {
        for (size_t i = 0; i < body.size(); ++i) {
          Value value = LLVM::ExtractValueOp::create(
              rewriter, loc, packedOutput, outputStructIndex++);
          unpacked = LLVM::InsertValueOp::create(
              rewriter, loc, structType, unpacked, value,
              static_cast<int64_t>(i));
        }
      }
      outputs.push_back(unpacked);
    }
    rewriter.replaceOp(op, outputs);
    return success();
  }
};
} // namespace

void mlir::triton::ppu::populateDotOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    int computeCapability, PatternBenefit benefit) {
  patterns.add<DotOpConversion>(typeConverter, computeCapability, benefit);
  patterns.add<WarpGroupDotOpConversion>(typeConverter, benefit);
  patterns.add<WarpGroupDotScaledOpConversion>(typeConverter, benefit);
  patterns.add<WarpGroupDotWaitOpConversion>(typeConverter, benefit);
  patterns.add<ScaledDotOpConversion>(typeConverter, computeCapability,
                                      benefit);
}
