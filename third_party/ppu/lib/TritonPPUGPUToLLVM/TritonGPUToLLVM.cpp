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
#include "TritonPPUGPUToLLVM/Passes.h"
#include "TritonPPUGPUToLLVM/Utility.h"
#include "Utility.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Membar.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Gluon/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/Transforms/Passes.h"

#include "Allocation.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_CONVERTTRITONGPUTOLLVMPPU
#include "TritonPPUGPUToLLVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton::ppu;

namespace {

class TritonLLVMFunctionConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMFunctionConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<NVVM::NVVMDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
  }
};

class TritonLLVMConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<NVVM::NVVMDialect>();
    addLegalDialect<cf::ControlFlowDialect>();
    addLegalDialect<mlir::triton::ppugpu::PPUGPUDialect>();
    addIllegalDialect<triton::TritonDialect>();
    addDynamicallyLegalDialect<triton::gpu::TritonGPUDialect>(
        [](mlir::Operation *op) { return isa<triton::gpu::WarpIdOp>(op); });
    addIllegalDialect<triton::ppu_gpu::TritonPPUGPUDialect>();
    addIllegalDialect<mlir::gpu::GPUDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();

    // Warp specialization is lowered later.
    addLegalOp<triton::gpu::WarpSpecializeOp>();
    addLegalOp<triton::gpu::WarpYieldOp>();
    addLegalOp<triton::gpu::WarpSpecializePartitionsOp>();
    addLegalOp<triton::gpu::WarpReturnOp>();
  }
};

static void MarkChainedDot(ModuleOp mod) {
  SmallVector<triton::gpu::ConvertLayoutOp> cvtACandidates;

  mod.walk([&](triton::gpu::ConvertLayoutOp cvtOp) -> void {
    auto srcType = cast<RankedTensorType>(cvtOp.getSrc().getType());
    auto dstType = cast<RankedTensorType>(cvtOp.getType());
    auto dstDotOpEnc =
        dyn_cast<triton::gpu::DotOperandEncodingAttr>(dstType.getEncoding());
    auto srcPPUMma =
        dyn_cast<triton::gpu::PPUMmaEncodingAttr>(srcType.getEncoding());
    if (srcPPUMma && dstDotOpEnc &&
        mlir::LLVM::PPU::matchMmaV1AndDotOperandLayout(srcType, dstType)) {
      // only for PPU vecSize = 1, FP32_FP16_FP16_FP32
      if (srcPPUMma.getVecSize() == 1) {
        cvtACandidates.push_back(cvtOp);
      }
    }
  });

  for (unsigned i = 0; i < cvtACandidates.size(); i++) {
    auto cvtOp = cvtACandidates[i];
    auto dstType = cast<RankedTensorType>(cvtOp.getType());
    auto dstDotOpEnc =
        dyn_cast<triton::gpu::DotOperandEncodingAttr>(dstType.getEncoding());
    // handle the one use condition
    Value dotOpndA = cvtOp.getResult();
    if (dotOpndA.hasOneUse()) {
      auto useOp = dotOpndA.use_begin()->getOwner();
      if (!isa<DotOp>(useOp))
        continue;
      auto chainedDot = cast<DotOp>(useOp);
      Value dotOpndB = chainedDot.getB();
      // both A&B have one use
      if (dotOpndB.hasOneUse()) {
        auto BOp = dotOpndB.getDefiningOp();
        if (!isa<mlir::triton::gpu::LocalLoadOp>(BOp))
          continue;
        auto cvtBOp = cast<mlir::triton::gpu::LocalLoadOp>(BOp);
        Value src = cvtBOp.getSrc();
        auto descTy = cast<mlir::triton::gpu::MemDescType>(src.getType());
        auto encoding = descTy.getEncoding();
        if (auto srcSharedLayout =
                dyn_cast<triton::gpu::PPUAIUSharedEncodingAttr>(encoding)) {
          // TODO: temporarily disable DotOperand1 ChainedDot Optimiation for
          // AIU load if (srcSharedLayout.getOrder()[0] == 0)
          continue;
        } else if (auto srcSharedLayout =
                       dyn_cast<triton::gpu::SwizzledSharedEncodingAttr>(
                           encoding)) {
          if (srcSharedLayout.getOrder()[0] == 0)
            continue;
        } else {
          continue;
        }

        // needTrans = kOrder != order[0];
        // matrixB load opt only applied on untransposed B.
        auto dstBType = cast<RankedTensorType>(cvtBOp.getType());

        // workaround for datatypes like e5m3
        // The condition is extracted from SharedToDotOperandMMAPPUv1.cpp
        const int elemBytes = descTy.getElementTypeBitWidth() / 8;
        const int vecWidth = 4 / elemBytes;
        auto dstBEnc = cast<triton::gpu::DotOperandEncodingAttr>(
            cvtBOp.getType().getEncoding());
        int kWidth = dstBEnc.getKWidth();
        if (kWidth != vecWidth)
          continue;
        // records both A&B, which will go to the special handling in pair.
        // chainedCvtsA.insert(cvtOp);
        // chainedCvtsB.insert(cvtBOp);
        auto ctx = dstDotOpEnc.getContext();
        auto dotParentEnc = dstDotOpEnc.getParent();
        auto chainedEncA = triton::gpu::DotOperandEncodingAttr::get(
            ctx, dstDotOpEnc.getOpIdx(), dotParentEnc, dstDotOpEnc.getKWidth(),
            true);
        auto newAType = RankedTensorType::get(
            dstType.getShape(), dstType.getElementType(), chainedEncA);
        // auto dotBParentEnc = dstBEnc.getParent();
        auto chainedEncB = triton::gpu::DotOperandEncodingAttr::get(
            ctx, dstBEnc.getOpIdx(), dstBEnc.getParent(), dstBEnc.getKWidth(),
            true);
        auto newBType = RankedTensorType::get(
            dstBType.getShape(), dstBType.getElementType(), chainedEncB);

        OpBuilder builder(cvtOp);
        auto newCvtA = mlir::triton::gpu::ConvertLayoutOp::create(
            builder, cvtOp.getLoc(), newAType, cvtOp.getSrc());
        // Allocation has already run; operand A's linear layout is unchanged.
        if (auto offset = cvtOp->getAttr("allocation.offset"))
          newCvtA->setAttr("allocation.offset", offset);
        builder.setInsertionPointAfter(cvtBOp);
        auto newCvtB = mlir::triton::gpu::LocalLoadOp::create(
            builder, cvtBOp.getLoc(), newBType, cvtBOp.getSrc());
        cvtOp.replaceAllUsesWith(newCvtA.getResult());
        cvtBOp.replaceAllUsesWith(newCvtB.getResult());
        cvtOp.erase();
        cvtBOp.erase();
      }
    }
  }
}

struct ConvertTritonGPUToLLVMPPU
    : public triton::impl::ConvertTritonGPUToLLVMPPUBase<
          ConvertTritonGPUToLLVMPPU> {
  using ConvertTritonGPUToLLVMPPUBase::ConvertTritonGPUToLLVMPPUBase;

  ConvertTritonGPUToLLVMPPU(int32_t computeCapability, bool isFpSanInstrumented,
                            int32_t bulkReaderPlan,
                            bool enableConcurrencySanitizer)
      : ConvertTritonGPUToLLVMPPUBase({computeCapability, isFpSanInstrumented,
                                      bulkReaderPlan, enableConcurrencySanitizer}) {}

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();
    TargetInfo targetInfo(computeCapability);
    if (bulkReaderPlan < 0 || bulkReaderPlan > 1 ||
        (computeCapability != 89 && bulkReaderPlan != 0)) {
      mod.emitError("bulk-reader-plan must be 0 or 1; tuning requires PPU0015");
      return signalPassFailure();
    }
    bool invalidReaderPlan = false;
    mod.walk([&](triton::gpu::LocalLoadOp op) {
      auto attr = op->getAttr("ppu.bulk_reader_plan");
      if (!attr)
        return;
      auto plan = dyn_cast<IntegerAttr>(attr);
      if (!plan || plan.getInt() < -1 || plan.getInt() > 1 ||
          (computeCapability != 89 && plan.getInt() != -1)) {
        op.emitError("ppu.bulk_reader_plan must be -1, 0, or 1; tuning "
                     "requires PPU0015");
        invalidReaderPlan = true;
      }
    });
    if (invalidReaderPlan)
      return signalPassFailure();
    if (computeCapability == 89) {
      bool invalidSharedLayout = false;
      auto checkType = [&](Type type, Operation *owner) {
        auto mem = dyn_cast<triton::gpu::MemDescType>(type);
        if (mem &&
            isa<triton::gpu::SharedMemorySpaceAttr>(mem.getMemorySpace()) &&
            !isa<triton::gpu::SharedLinearEncodingAttr>(mem.getEncoding()) &&
            !triton::gpu::isPaddedEncoding(mem.getEncoding())) {
          owner->emitError("PPU0015 TSM must be canonicalized to SharedLinear "
                           "before LLVM lowering");
          invalidSharedLayout = true;
        }
      };
      mod.walk([&](Operation *op) {
        for (Type type : op->getOperandTypes())
          checkType(type, op);
        for (Type type : op->getResultTypes())
          checkType(type, op);
        for (Region &region : op->getRegions())
          for (Block &block : region)
            for (BlockArgument arg : block.getArguments())
              checkType(arg.getType(), op);
        if (auto function = dyn_cast<triton::FuncOp>(op)) {
          for (Type type : function.getFunctionType().getInputs())
            checkType(type, op);
          for (Type type : function.getFunctionType().getResults())
            checkType(type, op);
        }
      });
      if (invalidSharedLayout) {
        signalPassFailure();
        return;
      }
    }

    // Allocate shared memory and set barrier
    ModuleAllocation allocation(
        mod, mlir::triton::ppu_gpu::getPPUAllocationAnalysisScratchSizeFn(
                 targetInfo));
    ModuleMembarAnalysis membarPass(
        allocation, [](Operation *before, Operation *after, bool beforeIsRead,
                       bool afterIsRead, Allocation *allocation) {
          return canSkipBarSync(before, after, beforeIsRead, afterIsRead,
                                allocation);
        });
    membarPass.run();
    if (enableConcurrencySanitizer) {
      OpPassManager pm(ModuleOp::getOperationName());
      pm.addPass(
          triton::instrument::createTritonInstrumentConcurrencySanitizer());
      pm.addPass(triton::gluon::createGluonCanonicalize());
      pm.addPass(createCSEPass());
      if (failed(runPipeline(pm, mod)))
        return signalPassFailure();
    }
    bool hasGlobalScratchAlloc = false;
    mod.walk([&](triton::gpu::GlobalScratchAllocOp) {
      hasGlobalScratchAlloc = true;
    });
    if (hasGlobalScratchAlloc)
      mlir::triton::gpu::runGlobalScratchMemoryAllocation(mod);

    mlir::LowerToLLVMOptions option(context);
    option.overrideIndexBitwidth(32);
    TritonGPUToLLVMTypeConverter typeConverter(context, option, targetInfo);

    MarkChainedDot(mod);

    // Lower functions
    TritonLLVMFunctionConversionTarget funcTarget(*context);
    RewritePatternSet funcPatterns(context);
    mlir::triton::populateFuncOpConversionPattern(
        typeConverter, funcPatterns, targetInfo, patternBenefitDefault);
    if (failed(
            applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
      return signalPassFailure();

    // initSharedMemory is run before the conversion of call and ret ops,
    // because the call op has to know the shared memory base address of each
    // function
    initSharedMemory(typeConverter);
    ModuleAxisInfoAnalysis axisInfoAnalysis(mod);

    RewritePatternSet patterns(context);
    int benefit = patternBenefitPrioritizeOverLLVMConversions;
    mlir::triton::ppu::populateConvertLayoutOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, benefit, isFpSanInstrumented);
    mlir::triton::ppu::populateTMAToLLVMPatterns(typeConverter, targetInfo,
                                                 patterns, benefit);
    populateDotOpToLLVMPatterns(typeConverter, patterns, computeCapability,
                                benefit);
    populateElementwiseOpToLLVMPatterns(typeConverter, patterns,
                                        axisInfoAnalysis, computeCapability,
                                        targetInfo, benefit);
    populateClampFOpToLLVMPattern(typeConverter, patterns, axisInfoAnalysis,
                                  computeCapability,
                                  patternBenefitClampOptimizedPattern);
    populateLoadStoreOpToLLVMPatterns(typeConverter, targetInfo,
                                      computeCapability, patterns,
                                      axisInfoAnalysis, benefit);
    mlir::triton::populateReduceOpToLLVMPatterns(typeConverter, patterns,
                                                 targetInfo, benefit);
    mlir::triton::populateScanOpToLLVMPatterns(typeConverter, patterns,
                                               targetInfo, benefit);
    mlir::triton::populateGatherOpToLLVMPatterns(typeConverter, patterns,
                                                 targetInfo, benefit);
    populateBarrierOpToLLVMPatterns(typeConverter, patterns, benefit,
                                    targetInfo);
    populateClusterOpsToLLVMPatterns(typeConverter, patterns, benefit);
    mlir::triton::populateHistogramOpToLLVMPatterns(typeConverter, patterns,
                                                    targetInfo, benefit);
    mlir::triton::populatePrintOpToLLVMPattern(typeConverter, patterns,
                                               targetInfo, benefit);
    mlir::triton::populateControlFlowOpToLLVMPattern(typeConverter, patterns,
                                                     targetInfo, benefit);
    mlir::triton::ppu::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                                   benefit);
    mlir::triton::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                              targetInfo, benefit);
    // TODO(thomas): this should probably be done in a separate step to not
    // interfere with our own lowering of arith ops. Add arith/math's patterns
    // to help convert scalar expression to LLVM.
    mlir::arith::populateCeilFloorDivExpandOpsPatterns(patterns);
    mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
    mlir::populateMathToLLVMConversionPatterns(typeConverter, patterns);
    mlir::populateGpuToNVVMConversionPatterns(typeConverter, patterns);
    mlir::ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);
    mlir::triton::populateViewOpToLLVMPatterns(typeConverter, patterns,
                                               benefit);
    mlir::triton::populateAssertOpToLLVMPattern(typeConverter, patterns,
                                                targetInfo, benefit);
    mlir::triton::ppu::populateMemoryOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, axisInfoAnalysis, benefit,
        bulkReaderPlan);
    mlir::triton::populateMakeRangeOpToLLVMPattern(typeConverter, targetInfo,
                                                   patterns, benefit);
    mlir::triton::ppu::populateFp4ToFpToLLVMPatterns(typeConverter, patterns,
                                                     benefit);
    mlir::triton::populateInstrumentationToLLVMPatterns(typeConverter, patterns,
                                                        targetInfo);
    mlir::triton::populateFpSanToLLVMPatterns(typeConverter, patterns);

    TritonLLVMConversionTarget convTarget(*context);
    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();

    // Lower CF ops separately to avoid breaking analysis.
    TritonLLVMFunctionConversionTarget cfTarget(*context);
    cfTarget.markUnknownOpDynamicallyLegal([&](Operation *op) {
      return op->getDialect() !=
             context->getLoadedDialect<cf::ControlFlowDialect>();
    });
    RewritePatternSet cfPatterns(context);
    mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                          cfPatterns);
    if (failed(applyPartialConversion(mod, cfTarget, std::move(cfPatterns))))
      return signalPassFailure();

    // Fold CTAId when there is only 1 CTA.
    int numCTAs = triton::gpu::TritonGPUDialect::getNumCTAs(mod);
    if (numCTAs == 1) {
      mod.walk([](triton::ppugpu::ClusterCTAIdOp id) {
        OpBuilder b(id);
        Value zero = LLVM::createConstantI32(id->getLoc(), b, 0);
        id.replaceAllUsesWith(zero);
      });
    }
    fixUpLoopAnnotation(mod);

    // Ensure warp group code is isolated from above.
    makeAllWarpGroupsIsolatedFromAbove(mod);
  }

private:
  void initSharedMemory(LLVMTypeConverter &typeConverter) {
    ModuleOp mod = getOperation();
    OpBuilder b(mod.getBodyRegion());
    auto loc = mod.getLoc();
    auto elemTy = typeConverter.convertType(b.getIntegerType(8));
    // Set array size 0 and external linkage indicates that we use dynamic
    // shared allocation to allow a larger shared memory size for each kernel.
    //
    // Ask for 16B alignment on global_smem because that's the largest we should
    // ever need (4xi32).
    auto arrayTy = LLVM::LLVMArrayType::get(elemTy, 0);
    LLVM::GlobalOp::create(
        b, loc, arrayTy, /*isConstant=*/false, LLVM::Linkage::External,
        "global_smem", /*value=*/Attribute(), /*alignment=*/16,
        // Add ROCm support.
        static_cast<unsigned>(NVVM::NVVMMemorySpace::Shared));
  }
};

} // anonymous namespace

namespace mlir {
namespace triton {

std::unique_ptr<OperationPass<ModuleOp>> createConvertTritonGPUToLLVMPPUPass() {
  return std::make_unique<ConvertTritonGPUToLLVMPPU>();
}
std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonGPUToLLVMPPUPass(int32_t computeCapability,
                                    bool isFpSanInstrumented,
                                    int32_t bulkReaderPlan,
                                    bool enableConcurrencySanitizer) {
  return std::make_unique<ConvertTritonGPUToLLVMPPU>(
      computeCapability, isFpSanInstrumented, bulkReaderPlan,
      enableConcurrencySanitizer);
}

bool ppu::canSkipBarSync(Operation *before, Operation *after,
                         bool /*beforeIsRead*/, bool /*afterIsRead*/,
                         Allocation * /*allocation*/) {
  // These mbarrier ops are single threaded, so are always synchronized wrt.
  // each other.
  if (isa<triton::ppu_gpu::InitBarrierOp, triton::ppu_gpu::InvalBarrierOp,
          triton::ppu_gpu::BarrierExpectOp>(before) &&
      isa<triton::ppu_gpu::InitBarrierOp, triton::ppu_gpu::InvalBarrierOp,
          triton::ppu_gpu::BarrierExpectOp>(after))
    return true;

  // wait_barrier will never run ahead of the load it's waiting on
  if (isa<triton::ppu_gpu::AsyncTMACopyGlobalToLocalOp,
          triton::ppu_gpu::AsyncTMAGatherOp>(before) &&
      isa<triton::ppu_gpu::WaitBarrierOp>(after))
    return true;

  return false;
}

} // namespace triton
} // namespace mlir
