#include "TritonPPUGPUTransforms/MBarrierUtilities.h"

#include "Dialect/TritonPPUGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::ppu_gpu {

namespace ttg = mlir::triton::gpu;

bool isCrossCTALoadStore(ttg::MemDescType memDescTy, RankedTensorType regTy) {
  auto kRegister = StringAttr::get(memDescTy.getContext(), "register");
  auto kBlock = StringAttr::get(memDescTy.getContext(), "block");
  LinearLayout regLayout =
      ttg::toLinearLayout(regTy).removeZeroBasesAlongDim(kRegister);
  LinearLayout conversion = invertAndComposeLocal(
      ttg::toLinearLayoutIgnoringPadding(memDescTy), regLayout, {kBlock});
  return !conversion.isIdentityOnOutDim(kBlock);
}

bool isCrossCTAGatherScatter(ttg::MemDescType memDescTy, RankedTensorType regTy,
                             unsigned axis) {
  MLIRContext *ctx = memDescTy.getContext();
  LinearLayout sharedLayout = ttg::toLinearLayoutIgnoringPadding(memDescTy);
  SmallVector<StringAttr> allDims =
      standardOutDimNames(ctx, memDescTy.getRank());
  StringAttr axisDim = allDims[axis];
  auto kRegister = StringAttr::get(ctx, "register");
  auto kBlock = StringAttr::get(ctx, "block");

  // Runtime indices may select any shard of the indexed axis.
  if (!sharedLayout.sublayoutIsZero({kBlock}, {axisDim}))
    return true;

  LinearLayout regLayout = ttg::toLinearLayout(regTy)
                               .removeZeroBasesAlongDim(kRegister)
                               .transposeOuts(allDims);
  // Replace `axis` with a descriptor-sized input, then check whether the
  // remaining result coordinates select a remote CTA.
  SmallVector<StringAttr> nonIndexedDims = allDims;
  nonIndexedDims.erase(nonIndexedDims.begin() + axis);
  LinearLayout indexedLayout =
      regLayout.sublayout(llvm::to_vector(regLayout.getInDimNames()),
                          nonIndexedDims) *
      LinearLayout::identity1D(sharedLayout.getOutDimSize(axisDim), axisDim,
                               axisDim);
  indexedLayout = indexedLayout.transposeOuts(allDims);
  LinearLayout conversion =
      invertAndComposeLocal(sharedLayout, indexedLayout, {kBlock});
  return !conversion.isIdentityOnOutDim(kBlock);
}

bool requiresCrossCTAMBarrierInitSync(
    FunctionOpInterface funcOp, Value barrier, int numCTAs,
    llvm::function_ref<bool(Value)> aliasesBarrier) {
  // Barrier init sync is needed for barriers that are themselves cross-CTA,
  // and also for per-CTA barriers consumed by multi-CTA ops that multicast or
  // otherwise fan out barrier state across the cluster.
  auto barrierTy = dyn_cast<ttg::MemDescType>(barrier.getType());
  if (barrierTy && barrierTy.getShape()[0] != numCTAs)
    return true;

  return funcOp
      ->walk<WalkOrder::PreOrder>([&](ttg::MBarrierOpInterface user) {
        Operation *op = user.getOperation();
        bool crossCTA = false;
        if (auto tma = dyn_cast<AsyncTMACopyGlobalToLocalOp>(op))
          crossCTA = tma.getMulticast();

        return crossCTA && llvm::any_of(user.getBarriers(), aliasesBarrier)
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}

} // namespace mlir::triton::ppu_gpu
