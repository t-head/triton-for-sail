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

#include "PatternTritonGPUOpToLLVM.h"
#include "TritonPPUGPUToLLVM/TIXAsmFormat.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "Utility.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::ppu;

namespace ttg = mlir::triton::gpu;

Value getElectWarp0OrThread0(const ppu::TargetInfo &targetInfo,
                             TritonLLVMOpBuilder &b) {
  if (targetInfo.getComputeCapability() >= 90)
    return LLVM::PPU::createElectPredicateWarp0(b.loc, *b.builder);
  auto tid = getThreadId(*b.builder, b.loc);
  return b.icmp_eq(tid, b.i32_val(0));
}

namespace {
struct FenceAsyncSharedOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::FenceAsyncSharedOp> {
  using ConvertOpToLLVMPattern<
      triton::ppu_gpu::FenceAsyncSharedOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::FenceAsyncSharedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto kind = NVVM::ProxyKind::async_shared;
    auto space = op.getBCluster() ? NVVM::SharedSpace::shared_cluster
                                  : NVVM::SharedSpace::shared_cta;
    auto ctx = rewriter.getContext();
    auto spaceAttr = NVVM::SharedSpaceAttr::get(ctx, space);
    rewriter.replaceOpWithNewOp<NVVM::FenceProxyOp>(op, kind, spaceAttr);
    return success();
  }
};

struct FenceMBarrierInitReleaseClusterOpConversion
    : public ConvertOpToLLVMPattern<
          triton::ppu_gpu::FenceMBarrierInitReleaseClusterOp> {
  using ConvertOpToLLVMPattern<
      triton::ppu_gpu::FenceMBarrierInitReleaseClusterOp>::ConvertOpToLLVMPattern;

  FenceMBarrierInitReleaseClusterOpConversion(
      LLVMTypeConverter &typeConverter, PatternBenefit benefit,
      ppu::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::FenceMBarrierInitReleaseClusterOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value pred = getElectWarp0OrThread0(*targetInfo, b);
    ::mlir::triton::ppu::TIXBuilder tixBuilder;
    auto &fence = *tixBuilder.create("@$0 fence.mbarrier_init.release.cluster;");
    fence({tixBuilder.newOperand(pred, "b")}, /*onlyAttachMLIRArgs=*/true);
    tixBuilder.launch(rewriter, loc, void_ty(op->getContext()));
    rewriter.eraseOp(op);
    return success();
  }

private:
  const ppu::TargetInfo *targetInfo;
};

struct InitBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::InitBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  const ppu::TargetInfo *targetInfo;
  InitBarrierOpConversion(LLVMTypeConverter &typeConverter,
                          PatternBenefit benefit, ppu::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::InitBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto barrierTy = op.getAlloc().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);

    Value pred = getElectWarp0OrThread0(*targetInfo, b);
    if (auto leaderPred =
            LLVM::PPU::getLeaderCTAPredicate(loc, rewriter, barrierTy))
      pred = b.and_(pred, *leaderPred);

    auto numCTAs = triton::gpu::lookupNumCTAs(op);
    auto initCount = op.getCount();
    initCount *= numCTAs / barrierTy.getNumElements();

    ::mlir::triton::ppu::TIXBuilder tixBuilder;
    const std::string tix = "@$0 mbarrier.init.shared::cta.b64 [$1], " +
                            std::to_string(initCount) + ";";
    auto &barSyncOp = *tixBuilder.create(tix);
    barSyncOp({tixBuilder.newOperand(pred, "b"),
               tixBuilder.newOperand(smemObj.getBase(), "r")},
              /*onlyAttachMLIRArgs=*/true);
    auto voidTy = void_ty(op->getContext());
    tixBuilder.launch(rewriter, loc, voidTy);
    rewriter.eraseOp(op);
    return success();
  }
};

struct InvalBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::InvalBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  const ppu::TargetInfo *targetInfo;
  InvalBarrierOpConversion(LLVMTypeConverter &typeConverter,
                           PatternBenefit benefit, ppu::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::InvalBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto barrierTy = op.getAlloc().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);

    Value pred = getElectWarp0OrThread0(*targetInfo, b);
    if (auto leaderPred =
            LLVM::PPU::getLeaderCTAPredicate(loc, rewriter, barrierTy))
      pred = b.and_(pred, *leaderPred);
    Value barrierPtr = LLVM::PPU::getLeaderAddress(
        loc, rewriter, smemObj.getBase(), barrierTy);
    ::mlir::triton::ppu::TIXBuilder tixBuilder;
    const std::string tix = "@$0 mbarrier.inval.shared::cta.b64 [$1];";
    auto &barSyncOp = *tixBuilder.create(tix);
    barSyncOp({tixBuilder.newOperand(pred, "b"),
               tixBuilder.newOperand(barrierPtr, "r")},
              /*onlyAttachMLIRArgs=*/true);
    auto voidTy = void_ty(op->getContext());
    tixBuilder.launch(rewriter, loc, voidTy);
    rewriter.eraseOp(op);
    return success();
  }
};

struct BarrierExpectConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::BarrierExpectOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::BarrierExpectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto barrierTy = op.getAlloc().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);

    // This operation can signal other partitions, so synchronize the current
    // partition first.
    ttg::BarrierOp::create(rewriter, loc, ttg::AddrSpace::Local);
    auto id = getThreadId(rewriter, loc);
    Value pred = b.icmp_eq(id, b.i32_val(0));
    bool isCrossClusterBarrier =
        LLVM::PPU::getCGABroadcastMask(barrierTy) != 0;
    Value barrierPtr = LLVM::PPU::getLeaderAddress(
        loc, rewriter, smemObj.getBase(), barrierTy);
    pred = b.and_(pred, adaptor.getPred());
    ::mlir::triton::ppu::TIXBuilder tixBuilder;
    const std::string tix =
        "@$0 mbarrier.arrive.expect_tx." +
        std::string(isCrossClusterBarrier ? "shared::cluster" : "shared::cta") +
        ".b64 _, [$1], " + std::to_string(op.getSize()) + ";";
    auto &barSyncOp = *tixBuilder.create(tix);
    barSyncOp({tixBuilder.newOperand(pred, "b"),
               tixBuilder.newOperand(barrierPtr, "r")},
              /*onlyAttachMLIRArgs=*/true);
    auto voidTy = void_ty(op->getContext());
    tixBuilder.launch(rewriter, loc, voidTy);
    rewriter.eraseOp(op);
    return success();
  }
};

struct WaitBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::WaitBarrierOp> {
  const ppu::TargetInfo *targetInfo;
  WaitBarrierOpConversion(LLVMTypeConverter &typeConverter,
                          PatternBenefit benefit, ppu::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::WaitBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto barrierTy = op.getAlloc().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getAlloc(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto pred = adaptor.getPred();
    if (auto leaderPred =
            LLVM::PPU::getLeaderCTAPredicate(loc, rewriter, barrierTy))
      pred = pred ? b.and_(pred, *leaderPred) : *leaderPred;

    bool predicated = pred && !matchPattern(pred, m_NonZero());
    std::string tix;
    if (targetInfo->getComputeCapability() < 90) {
      if (!predicated) {
        tix = R"(
{
	.reg .pred complete;
	waitLoop:
	mbarrier.test_wait.parity.shared.b64 complete, [$0], $1;
	@!complete nanosleep.u32 20;
	@!complete bra.uni waitLoop;
}
)";
      } else {
        tix = R"(
{
	@!$2 bra.uni skipWait;
	.reg .pred complete;
	waitLoop:
	mbarrier.test_wait.parity.shared.b64 complete, [$0], $1;
	@!complete nanosleep.u32 20;
	@!complete bra.uni waitLoop;
	skipWait:
}
)";
      }
    } else {
      if (!predicated) {
        tix = R"(
{
	.reg .pred complete;
	waitLoop:
	mbarrier.try_wait.parity.shared.b64 complete, [$0], $1;
	@!complete bra.uni waitLoop;
}
)";
      } else {
        tix = R"(
{
	@!$2 bra.uni skipWait;
	.reg .pred complete;
	waitLoop:
	mbarrier.try_wait.parity.shared.b64 complete, [$0], $1;
	@!complete bra.uni waitLoop;
	skipWait:
}
)";
      }
    }
    ::mlir::triton::ppu::TIXBuilder tixBuilder;
    auto &waitLoop = *tixBuilder.create(tix);
    SmallVector<::mlir::triton::ppu::TIXBuilder::Operand *, 3> operands = {
        tixBuilder.newOperand(smemObj.getBase(), "r"),
        tixBuilder.newOperand(adaptor.getPhase(), "r")};
    if (predicated)
      operands.push_back(tixBuilder.newOperand(pred, "b"));

    waitLoop(operands, /*onlyAttachMLIRArgs=*/true);
    auto voidTy = void_ty(op->getContext());
    tixBuilder.launch(rewriter, op->getLoc(), voidTy);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ArriveBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::ArriveBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::ArriveBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto barrierTy = op.getAlloc().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);

    // Arrive has block-level semantics and can signal other partitions.
    ttg::BarrierOp::create(rewriter, loc, ttg::AddrSpace::Local);
    Value id = getThreadId(rewriter, loc);
    if (auto clusterAttr =
            op->getAttrOfType<IntegerAttr>("ppu.cluster_arrive")) {
      int numCTAs = clusterAttr.getInt();
      Value pred = b.icmp_ult(id, b.i32_val(numCTAs));
      if (op.getPred())
        pred = b.and_(pred, adaptor.getPred());
      Value rank = b.and_(id, b.i32_val(numCTAs - 1));
      std::stringstream tixAsm;
      tixAsm << "{\n\t.reg .u32 remAddr;\n"
             << "\tmapa.shared::cluster.u32 remAddr, $1, $2;\n"
             << "\t@$0 mbarrier.arrive.shared::cluster.b64 _, [remAddr]";
      if (op.getCount() > 1)
        tixAsm << ", " << op.getCount();
      tixAsm << ";\n}";
      TIXBuilder tixBuilder;
      SmallVector<TIXBuilder::Operand *, 3> operands = {
          tixBuilder.newOperand(pred, "b"),
          tixBuilder.newOperand(smemObj.getBase(), "r"),
          tixBuilder.newOperand(rank, "r")};
      auto arriveOp = *tixBuilder.create(tixAsm.str());
      arriveOp(operands, /*onlyAttachMLIRArgs=*/true);
      tixBuilder.launch(rewriter, loc, void_ty(getContext()));
      rewriter.eraseOp(op);
      return success();
    }

    Value pred = b.icmp_eq(id, b.i32_val(0));
    bool isCrossClusterBarrier =
        LLVM::PPU::getCGABroadcastMask(barrierTy) != 0;
    Value barrierPtr = LLVM::PPU::getLeaderAddress(
        loc, rewriter, smemObj.getBase(), barrierTy);
    if (op.getPred())
      pred = b.and_(pred, adaptor.getPred());

    // TODO: Add phase result as needed.
    std::stringstream tixAsm;
    tixAsm << "@$0 mbarrier.arrive."
           << (isCrossClusterBarrier ? "shared::cluster" : "shared::cta")
           << ".b64 _, [$1]";
    if (op.getCount() > 1) {
      tixAsm << ", " << op.getCount();
    }
    tixAsm << ";";

    TIXBuilder tixBuilder;
    SmallVector<TIXBuilder::Operand *, 2> operands = {
        tixBuilder.newOperand(pred, "b"), tixBuilder.newOperand(barrierPtr, "r")};

    auto arriveOp = *tixBuilder.create(tixAsm.str());
    arriveOp(operands, /*onlyAttachMLIRArgs=*/true);
    auto voidTy = void_ty(getContext());
    tixBuilder.launch(rewriter, loc, voidTy);

    rewriter.eraseOp(op);
    return success();
  }
};
} // namespace

void mlir::triton::ppu::populateBarrierOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit, ppu::TargetInfo &targetInfo) {
  patterns.add<FenceAsyncSharedOpConversion>(typeConverter, benefit);
  patterns.add<FenceMBarrierInitReleaseClusterOpConversion>(typeConverter,
                                                            benefit, targetInfo);
  patterns.add<InitBarrierOpConversion, InvalBarrierOpConversion>(
      typeConverter, benefit, targetInfo);
  patterns.add<WaitBarrierOpConversion>(typeConverter, benefit, targetInfo);
  patterns.add<BarrierExpectConversion>(typeConverter, benefit);
  patterns.add<ArriveBarrierOpConversion>(typeConverter, benefit);
}
