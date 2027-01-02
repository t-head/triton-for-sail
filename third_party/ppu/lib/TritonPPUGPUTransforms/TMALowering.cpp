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

#include "TritonPPUGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "ppu/include/Dialect/TritonPPUGPU/Transforms/TMAUtilities.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/Support/ErrorHandling.h"

namespace mlir {
#define GEN_PASS_DEF_TRITONPPUGPUTMALOWERINGPASS
#include "TritonPPUGPUTransforms/Passes.h.inc"
} // namespace mlir

namespace mlir {
namespace triton {
namespace ppu_gpu {

namespace {

static void
lowerTMALoad(Operation *op, RankedTensorType tensorType, Value desc,
             function_ref<void(Value, Value, Value, Value)> createLoad,
             PatternRewriter &rewriter) {
  MLIRContext *ctx = op->getContext();
  Attribute sharedMemorySpace = triton::gpu::SharedMemorySpaceAttr::get(ctx);
  auto loc = op->getLoc();
  auto encoding = getEncodingFromDescriptor(op, tensorType, desc);
  gpu::MemDescType memDescType = gpu::MemDescType::get(
      tensorType.getShape(), tensorType.getElementType(), encoding,
      sharedMemorySpace, /*mutableMemory=*/true);
  auto alloc =
      gpu::LocalAllocOp::create(rewriter, loc, memDescType).getResult();
  auto numCTAs = gpu::lookupNumCTAs(op);
  auto barrierCGALayout =
      gpu::CGAEncodingAttr::get1DLayout(tensorType.getContext(), numCTAs);
  auto barrierEncoding = gpu::SwizzledSharedEncodingAttr::get(
      tensorType.getContext(), 1, 1, 1, {0}, barrierCGALayout);
  gpu::MemDescType barrierMemDescType =
      gpu::MemDescType::get({numCTAs}, rewriter.getI64Type(), barrierEncoding,
                            sharedMemorySpace, /*mutableMemory=*/true);
  Value barrierAlloc =
      gpu::LocalAllocOp::create(rewriter, loc, barrierMemDescType);
  InitBarrierOp::create(rewriter, loc, barrierAlloc, 1);
  auto shapePerCTA = getShapePerCTA(encoding, tensorType.getShape());
  int sizeInBytes = product(shapePerCTA) *
                    tensorType.getElementType().getIntOrFloatBitWidth() / 8;
  Value pred = arith::ConstantIntOp::create(rewriter, loc, 1, 1);
  triton::ppu_gpu::BarrierExpectOp::create(rewriter, loc, barrierAlloc,
                                           sizeInBytes, pred);
  createLoad(desc, barrierAlloc, alloc, pred);
  Value phase = arith::ConstantIntOp::create(rewriter, loc, 0, 32);
  WaitBarrierOp::create(rewriter, loc, barrierAlloc, phase);
  InvalBarrierOp::create(rewriter, loc, barrierAlloc);
  replaceUsesWithLocalLoad(rewriter, op->getResult(0), alloc);
  op->erase();
}

class TMALoadLowering : public OpRewritePattern<DescriptorLoadOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto createLoad = [&](Value desc, Value barrierAlloc, Value alloc,
                          Value pred) {
      triton::ppu_gpu::AsyncTMACopyGlobalToLocalOp::create(
          rewriter, op.getLoc(), desc, op.getIndices(), barrierAlloc, alloc,
          pred, /*multicast=*/false, /*isVolatile=*/false);
    };
    lowerTMALoad(op, op.getType(), op.getDesc(), createLoad, rewriter);
    return success();
  }
};

struct TMAGatherLowering : public OpRewritePattern<DescriptorGatherOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorGatherOp op,
                                PatternRewriter &rewriter) const override {
    Value xOffsets =
        sextI16ToI32Indices(op.getXOffsets(), rewriter, op.getLoc());

    auto createLoad = [&](Value desc, Value barrierAlloc, Value alloc,
                          Value pred) {
      triton::ppu_gpu::AsyncTMAGatherOp::create(rewriter, op.getLoc(), desc,
                                                xOffsets, op.getYOffset(),
                                                barrierAlloc, alloc, pred);
    };
    lowerTMALoad(op, op.getType(), op.getDesc(), createLoad, rewriter);
    return success();
  }
};

static void lowerTMAStore(Operation *op, mlir::TypedValue<RankedTensorType> src,
                          Value desc,
                          function_ref<void(Value, Value)> createStore,
                          PatternRewriter &rewriter) {
  MLIRContext *ctx = op->getContext();
  Attribute sharedMemorySpace = triton::gpu::SharedMemorySpaceAttr::get(ctx);
  auto loc = op->getLoc();
  auto tensorType = src.getType();
  auto encoding = getEncodingFromDescriptor(op, src.getType(), desc);
  assert(isa<gpu::SharedEncodingTrait>(encoding));
  gpu::MemDescType memDescType = gpu::MemDescType::get(
      tensorType.getShape(), tensorType.getElementType(), encoding,
      sharedMemorySpace, /*mutableMemory=*/false);
  Value alloc = gpu::LocalAllocOp::create(rewriter, loc, memDescType, src);
  triton::ppu_gpu::FenceAsyncSharedOp::create(rewriter, loc, false);
  createStore(desc, alloc);
  triton::ppu_gpu::TMAStoreWaitOp::create(rewriter, loc, 0);
  rewriter.eraseOp(op);
}

struct TMAStoreLowering : public OpRewritePattern<DescriptorStoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorStoreOp op,
                                PatternRewriter &rewriter) const override {
    auto createStore = [&](Value desc, Value alloc) {
      triton::ppu_gpu::AsyncTMACopyLocalToGlobalOp::create(
          rewriter, op.getLoc(), desc, op.getIndices(), alloc);
    };
    lowerTMAStore(op, op.getSrc(), op.getDesc(), createStore, rewriter);
    return success();
  }
};

struct TMAReduceLowering : public OpRewritePattern<DescriptorReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorReduceOp op,
                                PatternRewriter &rewriter) const override {
    auto createStore = [&](Value desc, Value alloc) {
      triton::ppu_gpu::AsyncTMAReduceOp::create(
          rewriter, op.getLoc(), op.getKind(), desc, op.getIndices(), alloc);
    };
    lowerTMAStore(op, op.getSrc(), op.getDesc(), createStore, rewriter);
    return success();
  }
};

struct TMAScatterLowering : public OpRewritePattern<DescriptorScatterOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorScatterOp op,
                                PatternRewriter &rewriter) const override {
    Value xOffsets =
        sextI16ToI32Indices(op.getXOffsets(), rewriter, op.getLoc());

    auto createStore = [&](Value desc, Value alloc) {
      triton::ppu_gpu::AsyncTMAScatterOp::create(
          rewriter, op.getLoc(), desc, xOffsets, op.getYOffset(), alloc);
    };
    lowerTMAStore(op, op.getSrc(), op.getDesc(), createStore, rewriter);
    return success();
  }
};

class TMACreateDescLowering : public OpRewritePattern<MakeTensorDescOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(MakeTensorDescOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto alloc = triton::gpu::GlobalScratchAllocOp::create(
        rewriter, loc, getPointerType(rewriter.getI8Type()), TMA_SIZE_BYTES,
        TMA_ALIGN, UnitAttr());
    if (failed(createTMADesc(alloc, op, rewriter))) {
      return failure();
    }
    TensormapFenceproxyAcquireOp::create(rewriter, loc, alloc.getResult());
    auto newDesc = ReinterpretTensorDescOp::create(rewriter, loc, op.getType(),
                                                   alloc.getResult());
    rewriter.replaceOp(op, newDesc);
    return success();
  }
};

} // anonymous namespace

// Push #ttg.linear scale layouts from WarpGroupDotScaledOp backward into
// triton::LoadOp before RemoveLayoutConversions runs, eliminating SMEM
// convert_layout round-trips (tsm.st + 3x s.blksyn.defer + tsm.ld) per K-step.
static void directLoadDotScaledScales(ModuleOp m) {
  SmallVector<gpu::ConvertLayoutOp> candidates;
  m.walk([&](gpu::ConvertLayoutOp cvt) {
    auto dstTy = dyn_cast<RankedTensorType>(cvt.getType());
    if (!dstTy || dstTy.getRank() != 2 ||
        !dstTy.getElementType().isIntOrFloat() ||
        dstTy.getElementType().getIntOrFloatBitWidth() != 8)
      return;
    auto linEnc = dyn_cast<gpu::LinearEncodingAttr>(dstTy.getEncoding());
    if (!linEnc)
      return;
    auto loadOp =
        dyn_cast_or_null<triton::LoadOp>(cvt.getSrc().getDefiningOp());
    if (!loadOp || !loadOp->hasOneUse())
      return;
    // Only apply when feeding WarpGroupDotScaledOp scale operands (a_scale /
    // b_scale).
    if (cvt.use_empty())
      return;
    bool allScaleUses = true;
    for (OpOperand &use : cvt->getUses()) {
      auto dot = dyn_cast<WarpGroupDotScaledOp>(use.getOwner());
      if (!dot ||
          (use.get() != dot.getAScale() && use.get() != dot.getBScale())) {
        allScaleUses = false;
        break;
      }
    }
    if (!allScaleUses)
      return;
    // Verify innermost register bases are contiguous along dim 1 (>= 4 bytes
    // per vector load, matching 32-bit vmem.ld.b32 for UE8M0 K=128 scales).
    const auto &ll = linEnc.getLinearLayout();
    auto kReg = StringAttr::get(m.getContext(), "register");
    auto regBases = ll.getBases().lookup(kReg);
    if (regBases.size() < 2)
      return;
    if (regBases[0] != std::vector<int32_t>{0, 1} ||
        regBases[1] != std::vector<int32_t>{0, 2})
      return;
    candidates.push_back(cvt);
  });

  if (candidates.empty())
    return;
  // Adjacent registers need not address adjacent bytes (e.g. strided
  // scales). Check the original pointers before rewriting any loads.
  ModuleAxisInfoAnalysis axisInfo(m);
  llvm::erase_if(candidates, [&](gpu::ConvertLayoutOp cvt) {
    auto load = cvt.getSrc().getDefiningOp<triton::LoadOp>();
    auto *info = axisInfo.getAxisInfo(load.getPtr());
    return !info || info->getRank() != 2 || info->getContiguity(1) < 4;
  });

  for (gpu::ConvertLayoutOp cvt : candidates) {
    auto loadOp = cast<triton::LoadOp>(cvt.getSrc().getDefiningOp());
    OpBuilder b(loadOp);
    auto targetEnc = cast<RankedTensorType>(cvt.getType()).getEncoding();
    auto convVal = [&](Value v) -> Value {
      if (!v)
        return v;
      auto ty = dyn_cast<RankedTensorType>(v.getType());
      if (!ty || ty.getEncoding() == targetEnc)
        return v;
      auto c = gpu::ConvertLayoutOp::create(b, loadOp.getLoc(),
                                            ty.cloneWithEncoding(targetEnc), v);
      if (auto attr = loadOp->getAttr("async_task_id"))
        c->setAttr("async_task_id", attr);
      return c.getResult();
    };
    loadOp.getPtrMutable().assign(convVal(loadOp.getPtr()));
    if (loadOp.getMask())
      loadOp.getMaskMutable().assign(convVal(loadOp.getMask()));
    if (loadOp.getOther())
      loadOp.getOtherMutable().assign(convVal(loadOp.getOther()));
    loadOp.getResult().setType(cvt.getType());
    cvt.replaceAllUsesWith(loadOp.getResult());
    cvt.erase();
  }
}

class TritonPPUGPUTMALoweringPass
    : public ::mlir::impl::TritonPPUGPUTMALoweringPassBase<
          TritonPPUGPUTMALoweringPass> {
public:
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    mlir::RewritePatternSet patterns(context);
    patterns.add<TMALoadLowering, TMAGatherLowering, TMAStoreLowering,
                 TMAScatterLowering, TMAReduceLowering, TMACreateDescLowering>(
        context);
    if (applyPatternsGreedily(m, std::move(patterns)).failed())
      signalPassFailure();
    directLoadDotScaledScales(m);
  }
};

} // namespace ppu_gpu
} // namespace triton
} // namespace mlir
