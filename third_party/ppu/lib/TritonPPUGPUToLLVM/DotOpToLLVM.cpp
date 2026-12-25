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

  static FailureOr<Value> packInputs(Location loc, RewriterBase &rewriter,
                                     ValueRange inputs) {
    if (inputs.size() == 1)
      return inputs.front();

    SmallVector<Type> types;
    // Pack the inputs into a single struct.
    for (Type type : inputs.getTypes()) {
      auto structType = dyn_cast<LLVM::LLVMStructType>(type);
      if (!structType)
        return failure();
      llvm::append_range(types, structType.getBody());
    }
    auto packedType =
        LLVM::LLVMStructType::getLiteral(rewriter.getContext(), types);
    Value packed = LLVM::UndefOp::create(rewriter, loc, packedType);
    unsigned outputStructIndex = 0;
    for (Value input : inputs) {
      for (auto [i, type] : llvm::enumerate(
               cast<LLVM::LLVMStructType>(input.getType()).getBody())) {
        Value value = LLVM::ExtractValueOp::create(rewriter, loc, input, i);
        packed = LLVM::InsertValueOp::create(rewriter, loc, packedType, packed,
                                             value, outputStructIndex++);
      }
    }
    return packed;
  }

  static SmallVector<Value> unpackOutput(Location loc, RewriterBase &rewriter,
                                         Value packedOutput, TypeRange types) {
    SmallVector<Value> outputs;
    if (types.size() == 1) {
      outputs.push_back(packedOutput);
      return outputs;
    }

    // Unpack the output into the original struct types.
    unsigned outputStructIndex = 0;
    for (Type type : types) {
      auto structType = cast<LLVM::LLVMStructType>(type);
      Value unpacked = LLVM::UndefOp::create(rewriter, loc, structType);
      for (auto [i, type] : llvm::enumerate(structType.getBody())) {
        Value value = LLVM::ExtractValueOp::create(rewriter, loc, packedOutput,
                                                   outputStructIndex++);
        unpacked = LLVM::InsertValueOp::create(rewriter, loc, structType,
                                               unpacked, value, i);
      }
      outputs.push_back(unpacked);
    }
    return outputs;
  }

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::WarpGroupDotWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ValueRange inputs = adaptor.getInputs();
    auto packed = packInputs(loc, rewriter, inputs);
    if (failed(packed))
      return failure();

    auto wait = triton::ppugpu::WGMMAWaitGroupOp::create(
        rewriter, loc, *packed, op.getPendings());
    auto outputs =
        unpackOutput(loc, rewriter, wait.getResult(), inputs.getTypes());
    bool synchronizeWarpGroups =
        !op.getWarpGroupLocal() && triton::gpu::lookupNumWarps(op) > 4;
    rewriter.replaceOp(op, outputs);

    // WGMMA waits only synchronize the issuing warp group. Synchronize all
    // warp groups before releasing shared-memory dependencies.
    if (synchronizeWarpGroups) {
      triton::gpu::BarrierOp::create(rewriter, loc,
                                     triton::gpu::AddrSpace::Local);
    }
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
