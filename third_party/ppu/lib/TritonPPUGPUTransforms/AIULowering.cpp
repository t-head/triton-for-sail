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
#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "TritonPPUGPUTransforms/Passes.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace triton {
namespace gpu {
namespace {

class AIULoadLowering : public OpRewritePattern<AIULoadOp> {
public:
  AIULoadLowering(MLIRContext *context, bool *encounteredInvalidLoad)
      : OpRewritePattern(context),
        encounteredInvalidLoad(encounteredInvalidLoad) {}

  LogicalResult matchAndRewrite(AIULoadOp op,
                                PatternRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    Attribute sharedMemorySpace = triton::gpu::SharedMemorySpaceAttr::get(ctx);
    auto loc = op.getLoc();
    auto tensorType = op.getResult().getType();
    assert(tensorType.getRank() > 1);
    auto order = llvm::to_vector_of<unsigned>(op.getOrder());
    auto ctaLayout = getCGALayout(tensorType.getEncoding());
    auto elemBytes = tensorType.getElementTypeBitWidth() / 8;
    int numWarps = lookupNumWarps(op);

    auto tileShape = tensorType.getShape();
    size_t rank = tileShape.size();
    auto tileC = tileShape[rank - 1];
    auto tileW = tileShape[rank - 2];
    if (order[rank - 1] != 0) {
      tileC = tileShape[rank - 2];
      tileW = tileShape[rank - 1];
    }

    auto mod = op->getParentOfType<ModuleOp>();
    auto computeCapability = getPPUComputeCapability(mod);
    unsigned version = (computeCapability == 80) ? 1 : 2;
    auto loadStrategy =
        LLVM::PPU::AIULoadStrategy(numWarps, tileW, tileC, elemBytes, version);
    if (failed(loadStrategy)) {
      *encounteredInvalidLoad = true;
      return op.emitError()
             << "unsupported AIU load tile for PPU AIU version " << version
             << ": channel width is " << tileC * elemBytes
             << " bytes and contiguous width is " << tileW << " elements";
    }
    Attribute encoding = PPUAIUSharedEncodingAttr::get(
        tensorType.getContext(), version, *loadStrategy, order, ctaLayout);

    MemDescType memDescType =
        MemDescType::get(tensorType.getShape(), tensorType.getElementType(),
                         encoding, sharedMemorySpace, /*mutableMemory=*/true);
    Value alloc = LocalAllocOp::create(rewriter, loc, memDescType, Value());

    Operation *copy = triton::ppu_gpu::AsyncAIUCopyGlobalToLocalOp::create(
        rewriter, loc, op.getSrcPtr(), op.getIndices(), op.getShape(),
        op.getStrides(), alloc);

    Value Zero = arith::ConstantIntOp::create(rewriter, loc, 0, 0);

    Operation *commmit = triton::gpu::AsyncCommitGroupOp::create(
        rewriter, loc, copy->getResult(0));
    Operation *wait = triton::gpu::AsyncWaitOp::create(
        rewriter, loc, commmit->getResult(0), 0);
    rewriter.replaceOpWithNewOp<LocalLoadOp>(op, op.getType(), alloc);
    return success();
  }

private:
  bool *encounteredInvalidLoad;
};

} // namespace
} // namespace gpu
} // namespace triton

#define GEN_PASS_DEF_TRITONPPUAIULOWERINGPASS
#include "TritonPPUGPUTransforms/Passes.h.inc"

class TritonPPUAIULoweringPass
    : public impl::TritonPPUAIULoweringPassBase<TritonPPUAIULoweringPass> {
public:
  using impl::TritonPPUAIULoweringPassBase<
      TritonPPUAIULoweringPass>::TritonPPUAIULoweringPassBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    bool encounteredInvalidLoad = false;
    mlir::RewritePatternSet patterns(context);
    patterns.add<mlir::triton::gpu::AIULoadLowering>(context,
                                                     &encounteredInvalidLoad);
    if (applyPatternsGreedily(m, std::move(patterns)).failed() ||
        encounteredInvalidLoad)
      signalPassFailure();
  }
};

} // namespace mlir
