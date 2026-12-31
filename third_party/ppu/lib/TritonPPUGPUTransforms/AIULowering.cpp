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
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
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
    auto target = mod->getAttrOfType<StringAttr>(AttrTargetName);
    Attribute encoding;
    SmallVector<int64_t> allocShape(tileShape);
    if (target && target.getValue() == "ppu:89") {
      auto sharedEncoding =
          LLVM::PPU::getPPU0015SharedEncoding(op, tensorType, numWarps, order);
      if (failed(sharedEncoding)) {
        *encounteredInvalidLoad = true;
        return op.emitError("unsupported PPU0015 AIU shared-memory layout");
      }
      encoding = *sharedEncoding;
      allocShape = llvm::to_vector_of<int64_t>(
          sharedEncoding->getLinearLayout().getOutDimSizes());
    } else if (target && target.getValue() == "ppu:80") {
      auto loadStrategy =
          LLVM::PPU::AIULoadStrategy(numWarps, tileW, tileC, elemBytes, 1);
      if (failed(loadStrategy)) {
        *encounteredInvalidLoad = true;
        return op.emitError()
               << "unsupported AIU load tile for PPU AIU version 1"
               << ": channel width is " << tileC * elemBytes
               << " bytes and contiguous width is " << tileW << " elements";
      }
      encoding = PPUAIUSharedEncodingAttr::get(ctx, 1, *loadStrategy, order,
                                               ctaLayout);
    } else {
      *encounteredInvalidLoad = true;
      return op.emitError("AIU load requires target ppu:80 or ppu:89");
    }

    MemDescType memDescType =
        MemDescType::get(allocShape, tensorType.getElementType(), encoding,
                         sharedMemorySpace, /*mutableMemory=*/true);
    Value alloc = LocalAllocOp::create(rewriter, loc, memDescType, Value());
    Value logicalView = alloc;
    if (ArrayRef<int64_t>(allocShape) != tileShape) {
      auto viewType = MemDescType::get(tileShape, tensorType.getElementType(),
                                       encoding, sharedMemorySpace,
                                       /*mutableMemory=*/true, allocShape);
      logicalView = MemDescSubsliceOp::create(rewriter, loc, viewType, alloc,
                                              SmallVector<int32_t>(rank, 0));
    }

    Operation *copy = triton::ppu_gpu::AsyncAIUCopyGlobalToLocalOp::create(
        rewriter, loc, op.getSrcPtr(), op.getIndices(), op.getShape(),
        op.getStrides(), logicalView);
    if (auto plan = op->getAttr("ppu.aiu_plan"))
      copy->setAttr("ppu.aiu_plan", plan);

    Operation *commmit = triton::gpu::AsyncCommitGroupOp::create(
        rewriter, loc, copy->getResult(0));
    Operation *wait = triton::gpu::AsyncWaitOp::create(
        rewriter, loc, commmit->getResult(0), 0);
    rewriter.replaceOpWithNewOp<LocalLoadOp>(op, op.getType(), logicalView,
                                             wait->getResult(0));
    return success();
  }

private:
  bool *encounteredInvalidLoad;
};

} // namespace
} // namespace gpu
} // namespace triton

#define GEN_PASS_DEF_TRITONPPUAIULOWERINGPASS
#define GEN_PASS_DEF_TRITONPPUGPUCANONICALIZESHAREDLAYOUTS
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

class TritonPPUGPUCanonicalizeSharedLayouts
    : public impl::TritonPPUGPUCanonicalizeSharedLayoutsBase<
          TritonPPUGPUCanonicalizeSharedLayouts> {
public:
  void runOnOperation() override {
    using namespace triton::gpu;
    ModuleOp module = getOperation();
    auto target = module->getAttrOfType<StringAttr>(AttrTargetName);
    if (!target || target.getValue() != "ppu:89")
      return;
    DenseMap<Type, Type> converted;
    bool invalid = false;
    auto collect = [&](Type type, Operation *owner) {
      auto mem = dyn_cast<MemDescType>(type);
      if (!mem || !isa<SharedMemorySpaceAttr>(mem.getMemorySpace()) ||
          converted.contains(type))
        return;
      if (isPaddedEncoding(mem.getEncoding())) {
        converted[type] = type;
        return;
      }
      auto encoding = dyn_cast<SharedEncodingTrait>(mem.getEncoding());
      if (!isa<SwizzledSharedEncodingAttr, SharedLinearEncodingAttr,
               NVMMASharedEncodingAttr>(mem.getEncoding())) {
        owner->emitError("PPU0015 TSM requires a physical SharedLinear layout");
        invalid = true;
        converted[type] = type;
        return;
      }
      if (auto nvmma = dyn_cast<NVMMASharedEncodingAttr>(mem.getEncoding())) {
        auto rootShape = dropPipeliningDim(mem.getAllocShape(), nvmma);
        FailureOr<triton::LinearLayout> physical = failure();
        if (rootShape.size() >= 2 || nvmma.getSwizzlingByteWidth() == 0)
          physical = nvmmaSharedToLinearLayout(rootShape, nvmma, TMAMode::Tiled,
                                               /*disableSwizzle=*/false,
                                               /*emitErrors=*/false);
        int64_t physicalElems = product(getShapePerCTA(nvmma, rootShape));
        if (nvmma.getFp4Padded())
          physicalElems *= 2;
        // Check root shape and FP4 holes before the fatal converter.
        if (failed(physical) ||
            !llvm::equal(rootShape, physical->getOutDimSizes()) ||
            physical->getInDimSize(StringAttr::get(&getContext(), "offset")) !=
                physicalElems) {
          owner->emitError(
              "PPU0015 cannot represent NVMMA shared allocation as "
              "a physical SharedLinear layout without changing "
              "its shape or storage size");
          invalid = true;
          converted[type] = type;
          return;
        }
      }
      auto layout = toLinearLayout(mem);
      if (failed(SharedLinearEncodingAttr::verify(
              [&]() {
                return owner->emitError("invalid PPU0015 shared layout: ");
              },
              layout, encoding.getAlignment()))) {
        invalid = true;
        converted[type] = type;
        return;
      }
      auto linear = SharedLinearEncodingAttr::get(&getContext(), layout,
                                                  encoding.getAlignment());
      converted[type] = MemDescType::get(
          mem.getShape(), mem.getElementType(), linear, mem.getMemorySpace(),
          mem.getMutableMemory(), mem.getAllocShape());
    };
    module.walk([&](Operation *op) {
      for (Type type : op->getOperandTypes())
        collect(type, op);
      for (Type type : op->getResultTypes())
        collect(type, op);
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (BlockArgument arg : block.getArguments())
            collect(arg.getType(), op);
      if (auto function = dyn_cast<triton::FuncOp>(op)) {
        for (Type type : function.getFunctionType().getInputs())
          collect(type, op);
        for (Type type : function.getFunctionType().getResults())
          collect(type, op);
      }
    });
    if (invalid) {
      signalPassFailure();
      return;
    }
    auto convert = [&](Type type) {
      auto found = converted.find(type);
      return found == converted.end() ? type : found->second;
    };
    module.walk([&](Operation *op) {
      for (Value result : op->getResults())
        result.setType(convert(result.getType()));
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (BlockArgument arg : block.getArguments())
            arg.setType(convert(arg.getType()));
      if (auto function = dyn_cast<triton::FuncOp>(op)) {
        SmallVector<Type> inputs, results;
        for (Type type : function.getFunctionType().getInputs())
          inputs.push_back(convert(type));
        for (Type type : function.getFunctionType().getResults())
          results.push_back(convert(type));
        function.setFunctionType(
            FunctionType::get(&getContext(), inputs, results));
      }
    });
  }
};

} // namespace mlir
