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
#include "TritonPPUGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

namespace mlir {
#define GEN_PASS_DEF_TRITONPPUGPUHOISTTRANSPOSED8BITUNPERMUTEPASS
#include "TritonPPUGPUTransforms/Passes.h.inc"

namespace {

using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::ppu_gpu;

// Compute the bitmask of SMEM offsets touched by memdesc_subslice, matching
// SharedMemoryObject::getMaskSpanOffsets so eligibility stays in sync with
// lowerPPUTransposed8BitLdMatrix.
static uint64_t computeMaskSpanOffsets(MemDescType srcTy) {
  auto shape = srcTy.getShape();
  auto allocShape = srcTy.getAllocShape();
  if (allocShape.size() < shape.size() || allocShape.size() - shape.size() > 1)
    return ~uint64_t(0);
  allocShape = allocShape.take_back(shape.size());
  if (allocShape == shape)
    return 0;
  if (isa<PaddedSharedEncodingAttr>(srcTy.getEncoding()))
    return ~uint64_t(0);

  auto *ctx = srcTy.getContext();
  auto totalLl = toLinearLayout(allocShape, srcTy.getEncoding());
  auto dimNames = standardOutDimNames(ctx, shape.size());
  auto kOffset = StringAttr::get(ctx, "offset");
  totalLl = totalLl.sublayout({kOffset}, dimNames);
  auto invLl = totalLl.invert();

  SmallVector<std::pair<StringAttr, int32_t>> logicalOffsets;
  for (auto dim : dimNames)
    logicalOffsets.push_back({dim, 0});

  uint64_t ret = 0;
  for (auto [dim, shapes] : llvm::enumerate(llvm::zip(shape, allocShape))) {
    auto [s, allocS] = shapes;
    for (int j = llvm::Log2_32(s); j < llvm::Log2_32(allocS); ++j) {
      logicalOffsets[dim].second = 1 << j;
      ret |= static_cast<uint64_t>(invLl.apply(logicalOffsets)[0].second);
    }
    logicalOffsets[dim].second = 0;
  }
  return ret;
}

// Mirror MemoryOpToLLVM's 16-byte shared-memory base provenance check so we
// never tag a local_load that lowerPPUTransposed8BitLdMatrix would reject.
static bool isProven16ByteAlignedMemDescBase(
    Value memDescVal, llvm::SmallDenseSet<Value> &visited) {
  if (!visited.insert(memDescVal).second)
    return true;

  auto memDescTy = dyn_cast<MemDescType>(memDescVal.getType());
  if (!memDescTy)
    return false;
  auto sharedEnc = dyn_cast<SharedEncodingTrait>(memDescTy.getEncoding());
  if (!sharedEnc)
    return false;
  int32_t encAlign = sharedEnc.getAlignment();
  if (encAlign < 16 || (encAlign & 15) != 0)
    return false;

  if (auto arg = dyn_cast<BlockArgument>(memDescVal)) {
    Block *owner = arg.getOwner();
    Operation *parentOp = owner->getParentOp();
    if (auto forOp = dyn_cast<scf::ForOp>(parentOp)) {
      if (arg == forOp.getInductionVar())
        return false;
      unsigned iterIdx = arg.getArgNumber() - forOp.getNumInductionVars();
      if (iterIdx >= forOp.getInitArgs().size())
        return false;
      auto yieldOp = dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      if (!yieldOp || iterIdx >= yieldOp.getNumOperands())
        return false;
      return isProven16ByteAlignedMemDescBase(forOp.getInitArgs()[iterIdx],
                                             visited) &&
             isProven16ByteAlignedMemDescBase(yieldOp.getOperand(iterIdx),
                                             visited);
    }
    if (owner->isEntryBlock())
      return false;
    if (owner->hasNoPredecessors())
      return false;
    for (Block *pred : owner->getPredecessors()) {
      auto branch = dyn_cast<BranchOpInterface>(pred->getTerminator());
      if (!branch)
        return false;
      bool matched = false;
      for (unsigned i = 0, e = pred->getNumSuccessors(); i < e; ++i) {
        if (pred->getSuccessor(i) != owner)
          continue;
        auto operands = branch.getSuccessorOperands(i);
        if (arg.getArgNumber() >= operands.size() ||
            operands.isOperandProduced(arg.getArgNumber()))
          return false;
        if (!isProven16ByteAlignedMemDescBase(operands[arg.getArgNumber()],
                                             visited))
          return false;
        matched = true;
      }
      if (!matched)
        return false;
    }
    return true;
  }

  Operation *defOp = memDescVal.getDefiningOp();
  if (!defOp)
    return false;

  if (auto allocOp = dyn_cast<LocalAllocOp>(defOp)) {
    int32_t allocAlign = allocOp.getAlignmentOrDefault();
    if (!allocOp.isSharedMemoryAlloc() || allocAlign < 16 ||
        (allocAlign & 15) != 0)
      return false;
    if (auto offAttr =
            allocOp->getAttrOfType<IntegerAttr>("allocation.offset")) {
      if ((offAttr.getValue().getZExtValue() & 15) != 0)
        return false;
    }
    return true;
  }
  if (auto subsliceOp = dyn_cast<MemDescSubsliceOp>(defOp))
    return isProven16ByteAlignedMemDescBase(subsliceOp.getSrc(), visited);
  if (auto transOp = dyn_cast<MemDescTransOp>(defOp))
    return isProven16ByteAlignedMemDescBase(transOp.getSrc(), visited);
  if (auto reshapeOp = dyn_cast<MemDescReshapeOp>(defOp))
    return isProven16ByteAlignedMemDescBase(reshapeOp.getSrc(), visited);
  if (auto indexOp = dyn_cast<MemDescIndexOp>(defOp)) {
    if (isa<PaddedSharedEncodingAttr>(memDescTy.getEncoding()))
      return false;
    Type elemTy = memDescTy.getElementType();
    if (!elemTy.isIntOrFloat() || (elemTy.getIntOrFloatBitWidth() % 8) != 0)
      return false;
    int64_t strideElems = 1;
    for (int64_t d :
         getAllocationShapePerCTA(memDescTy.getEncoding(), memDescTy.getShape()))
      strideElems *= d;
    int64_t strideBytes = strideElems * (elemTy.getIntOrFloatBitWidth() / 8);
    if ((strideBytes & 15) != 0)
      return false;
    return isProven16ByteAlignedMemDescBase(indexOp.getSrc(), visited);
  }
  if (auto reinterpretOp = dyn_cast<MemDescReinterpretOp>(defOp)) {
    MemDescType srcTy = reinterpretOp.getSrc().getType();
    if (isa<PaddedSharedEncodingAttr>(srcTy.getEncoding()))
      return false;
    Type srcElemTy = srcTy.getElementType();
    if (!srcElemTy.isIntOrFloat() ||
        (srcElemTy.getIntOrFloatBitWidth() % 8) != 0)
      return false;
    uint64_t srcElemBytes = srcElemTy.getIntOrFloatBitWidth() / 8;
    if (!llvm::isPowerOf2_64(srcElemBytes))
      return false;
    uint64_t srcSpanElems = computeMaskSpanOffsets(srcTy);
    if (((srcSpanElems * srcElemBytes) & 15) != 0)
      return false;
    return isProven16ByteAlignedMemDescBase(reinterpretOp.getSrc(), visited);
  }
  if (auto selectOp = dyn_cast<arith::SelectOp>(defOp)) {
    return isProven16ByteAlignedMemDescBase(selectOp.getTrueValue(), visited) &&
           isProven16ByteAlignedMemDescBase(selectOp.getFalseValue(), visited);
  }
  if (auto ifOp = dyn_cast<scf::IfOp>(defOp)) {
    if (!ifOp.elseBlock())
      return false;
    unsigned resIdx = cast<OpResult>(memDescVal).getResultNumber();
    auto thenYield = dyn_cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
    auto elseYield = dyn_cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator());
    if (!thenYield || !elseYield || resIdx >= thenYield.getNumOperands() ||
        resIdx >= elseYield.getNumOperands())
      return false;
    return isProven16ByteAlignedMemDescBase(thenYield.getOperand(resIdx),
                                           visited) &&
           isProven16ByteAlignedMemDescBase(elseYield.getOperand(resIdx),
                                           visited);
  }
  if (auto forOp = dyn_cast<scf::ForOp>(defOp)) {
    unsigned resIdx = cast<OpResult>(memDescVal).getResultNumber();
    auto yieldOp = dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    if (!yieldOp || resIdx >= forOp.getInitArgs().size() ||
        resIdx >= yieldOp.getNumOperands())
      return false;
    return isProven16ByteAlignedMemDescBase(forOp.getInitArgs()[resIdx],
                                           visited) &&
           isProven16ByteAlignedMemDescBase(yieldOp.getOperand(resIdx), visited);
  }
  return false;
}

// Check that `ty` is a 2D PPUMmaV2Tile accumulator whose M dimension uses
// lane[2..4] -> {1, 2, 4} and a unique register basis -> (8, 0).
static bool isEligibleMmaAccumulatorType(Type ty) {
  auto tensorTy = dyn_cast<RankedTensorType>(ty);
  if (!tensorTy || tensorTy.getRank() != 2)
    return false;
  Type elemTy = tensorTy.getElementType();
  if (!elemTy.isIntOrFloat())
    return false;
  unsigned elemBits = elemTy.getIntOrFloatBitWidth();
  if (elemBits != 16 && elemBits != 32)
    return false;

  auto mmaEnc = dyn_cast<PPUMmaEncodingAttr>(tensorTy.getEncoding());
  if (!mmaEnc ||
      !(mmaEnc.isPPU0015() || mmaEnc.isPPU0017() || mmaEnc.isPPU0017Wgmma()))
    return false;

  auto *ctx = tensorTy.getContext();
  auto S = [ctx](StringRef v) { return StringAttr::get(ctx, v); };
  auto kReg = S("register");
  auto kLane = S("lane");
  auto kBlock = S("block");

  LinearLayout regL = toLinearLayout(tensorTy);
  if (regL.hasInDim(kBlock) && regL.getInDimSize(kBlock) > 1)
    return false;

  auto removeBroadcast = actionRemoveBroadcastedRegs(regL);
  LinearLayout uniqueRegL = removeBroadcast.apply(regL);

  const auto &regBases = uniqueRegL.getBases().lookup(kReg);
  const auto &laneBases = uniqueRegL.getBases().lookup(kLane);
  if (laneBases.size() != 5)
    return false;

  auto isBasis = [](ArrayRef<int32_t> b, int mVal, int nVal) {
    return b.size() == 2 && b[0] == mVal && b[1] == nVal;
  };
  if (!isBasis(laneBases[2], 1, 0) || !isBasis(laneBases[3], 2, 0) ||
      !isBasis(laneBases[4], 4, 0))
    return false;

  int m8Count = 0;
  for (const auto &rb : regBases) {
    if (isBasis(rb, 8, 0))
      ++m8Count;
  }
  return m8Count == 1;
}

// Check that `loadOp` matches lowerPPUTransposed8BitLdMatrix for opIdx == 0.
static bool isEligibleTransposed8BitOpALoad(LocalLoadOp loadOp) {
  if (!loadOp || !loadOp.getSrc())
    return false;
  MemDescType memDescType = loadOp.getSrc().getType();
  RankedTensorType tensorTy = loadOp.getType();

  if (isa<PaddedSharedEncodingAttr, PPUAIUSharedEncodingAttr>(
          memDescType.getEncoding()))
    return false;
  if (tensorTy.getRank() != 2)
    return false;

  auto dotEnc = dyn_cast<DotOperandEncodingAttr>(tensorTy.getEncoding());
  if (!dotEnc || dotEnc.getOpIdx() != 0 || dotEnc.getKWidth() != 4)
    return false;

  Type elemTy = tensorTy.getElementType();
  if (!elemTy.isIntOrFloat() || elemTy.getIntOrFloatBitWidth() != 8)
    return false;

  auto mmaEnc = dyn_cast<PPUMmaEncodingAttr>(dotEnc.getParent());
  if (!mmaEnc ||
      !(mmaEnc.isPPU0015() || mmaEnc.isPPU0017() || mmaEnc.isPPU0017Wgmma()))
    return false;

  llvm::SmallDenseSet<Value> visitedMemDescs;
  if (!isProven16ByteAlignedMemDescBase(loadOp.getSrc(), visitedMemDescs))
    return false;

  auto shape = tensorTy.getShape();
  if (shape[1] < 32 || shape[0] < 16)
    return false;

  auto *ctx = tensorTy.getContext();
  auto S = [ctx](StringRef v) { return StringAttr::get(ctx, v); };
  auto kReg = S("register");
  auto kLane = S("lane");
  auto kWarp = S("warp");
  auto kBlock = S("block");
  auto kOffset = S("offset");

  LinearLayout regL = toLinearLayout(tensorTy);
  if (regL.hasInDim(kBlock) && regL.getInDimSize(kBlock) > 1)
    return false;
  LinearLayout sharedLayout = toLinearLayout(memDescType);
  if (sharedLayout.hasInDim(kBlock) && sharedLayout.getInDimSize(kBlock) > 1)
    return false;

  auto removeBroadcast = actionRemoveBroadcastedRegs(regL);
  LinearLayout uniqueRegL = removeBroadcast.apply(regL);

  const auto &regBases = uniqueRegL.getBases().lookup(kReg);
  const auto &laneBases = uniqueRegL.getBases().lookup(kLane);
  const auto &warpBases = uniqueRegL.getBases().lookup(kWarp);
  if (regBases.size() < 4 || laneBases.size() != 5)
    return false;

  auto isBasis = [](ArrayRef<int32_t> b, int mVal, int kVal) {
    return b.size() == 2 && b[0] == mVal && b[1] == kVal;
  };
  if (!isBasis(regBases[0], 0, 1) || !isBasis(regBases[1], 0, 2) ||
      !isBasis(regBases[2], 8, 0) || !isBasis(regBases[3], 0, 16))
    return false;
  if (!isBasis(laneBases[0], 0, 4) || !isBasis(laneBases[1], 0, 8) ||
      !isBasis(laneBases[2], 1, 0) || !isBasis(laneBases[3], 2, 0) ||
      !isBasis(laneBases[4], 4, 0))
    return false;

  for (size_t i = 4; i < regBases.size(); ++i) {
    if ((regBases[i][0] & 15) != 0 || (regBases[i][1] & 31) != 0)
      return false;
  }
  for (const auto &wb : warpBases) {
    if ((wb[0] & 15) != 0 || (wb[1] & 31) != 0)
      return false;
  }

  std::vector<std::vector<int32_t>> addrRegBases = {
      {1, 0}, {2, 0}, {4, 0}, {8, 0}};
  for (size_t i = 4; i < regBases.size(); ++i)
    addrRegBases.push_back(regBases[i]);
  std::vector<std::vector<int32_t>> addrLaneBases = {
      {0, 1}, {0, 4}, {0, 8}, {0, 2}, {0, 16}};

  SmallVector<std::pair<StringAttr, std::vector<std::vector<int32_t>>>>
      addrInBases = {{kReg, std::move(addrRegBases)},
                     {kLane, std::move(addrLaneBases)},
                     {kWarp, warpBases}};
  if (sharedLayout.hasInDim(kBlock))
    addrInBases.push_back({kBlock, {}});

  LinearLayout addrLayout(addrInBases, uniqueRegL.getOutDims(),
                          /*requireSurjective=*/false);
  LinearLayout regToShared = addrLayout.invertAndCompose(sharedLayout);
  if (regToShared.hasInDim(kBlock)) {
    auto maybeSub = regToShared.quotient({kBlock});
    if (!maybeSub)
      return false;
    regToShared = *maybeSub;
  }

  if (regToShared.getNumOutDims() != 1 ||
      *regToShared.getOutDimNames().begin() != kOffset)
    return false;
  const auto &r2sReg = regToShared.getBases().lookup(kReg);
  if (r2sReg.size() < 4 || r2sReg[0][0] != 1 || r2sReg[1][0] != 2 ||
      r2sReg[2][0] != 4 || r2sReg[3][0] != 8)
    return false;
  for (size_t i = 4; i < r2sReg.size(); ++i) {
    if ((r2sReg[i][0] & 15) != 0)
      return false;
  }
  for (const auto &lb : regToShared.getBases().lookup(kLane)) {
    if ((lb[0] & 15) != 0)
      return false;
  }
  for (const auto &wb : regToShared.getBases().lookup(kWarp)) {
    if ((wb[0] & 15) != 0)
      return false;
  }
  if ((computeMaskSpanOffsets(memDescType) & 15) != 0)
    return false;

  return true;
}

// Verify that dot operand A and accumulator D agree on their M-dimension MMA
// geometry (version, instrShape[0], warpsPerCTA, and warp/outer-register M
// bases). Required for PPU0017Wgmma where inferDotOpEncoding is looser.
static bool hasMatchingMmaMGeometry(RankedTensorType aTy,
                                    RankedTensorType dTy) {
  auto dotEnc = dyn_cast<DotOperandEncodingAttr>(aTy.getEncoding());
  auto mmaD = dyn_cast<PPUMmaEncodingAttr>(dTy.getEncoding());
  if (!dotEnc || !mmaD)
    return false;
  auto mmaA = dyn_cast<PPUMmaEncodingAttr>(dotEnc.getParent());
  if (!mmaA)
    return false;
  if (mmaA.getVersionMajor() != mmaD.getVersionMajor() ||
      mmaA.getWarpsPerCTA() != mmaD.getWarpsPerCTA() ||
      aTy.getShape()[0] != dTy.getShape()[0])
    return false;
  auto shapeA = mmaA.getInstrShape();
  auto shapeD = mmaD.getInstrShape();
  if (shapeA.size() < 2 || shapeD.size() < 2 || shapeA[0] != shapeD[0])
    return false;

  auto *ctx = aTy.getContext();
  auto kWarp = StringAttr::get(ctx, "warp");
  LinearLayout aL = toLinearLayout(aTy);
  LinearLayout dL = toLinearLayout(dTy);
  const auto &warpA = aL.getBases().lookup(kWarp);
  const auto &warpD = dL.getBases().lookup(kWarp);
  if (warpA.size() != warpD.size())
    return false;
  for (size_t i = 0; i < warpA.size(); ++i) {
    if (warpA[i][0] != warpD[i][0])
      return false;
  }
  return true;
}

// Reject inline/extern elementwise ops: even when marked pure, inline asm can
// read %laneid or pack elements across M rows.
static bool isSafePureElementwise(Operation *op) {
  if (!op || !op->hasTrait<OpTrait::Elementwise>() || !mlir::isPure(op))
    return false;
  if (op->getNumOperands() == 0)
    return false;
  if (isa<triton::ElementwiseInlineAsmOp, triton::ExternElementwiseOp>(op))
    return false;
  return true;
}

// Module-scoped call graph summary + conservative M-uniformity checker
// (CTA-uniform for scalars, row-invariant along dim 0 for tensors).
struct UniformityContext {
  DenseSet<StringAttr> calledFuncs;
  bool hasIndirectCall = false;

  explicit UniformityContext(ModuleOp mod) {
    mod.walk([&](CallOpInterface callOp) {
      if (auto symRef = dyn_cast<SymbolRefAttr>(callOp.getCallableForCallee()))
        calledFuncs.insert(symRef.getRootReference());
      else
        hasIndirectCall = true;
    });
  }

  bool isKernelEntryArg(BlockArgument arg) const {
    if (hasIndirectCall)
      return false;
    auto funcOp =
        dyn_cast_or_null<FunctionOpInterface>(arg.getOwner()->getParentOp());
    if (!funcOp || funcOp.getFunctionBody().empty() ||
        arg.getOwner() != &funcOp.getFunctionBody().front() ||
        !funcOp.isPublic())
      return false;
    auto noinlineAttr = funcOp->getAttrOfType<BoolAttr>("noinline");
    if (noinlineAttr && noinlineAttr.getValue())
      return false;
    auto symName =
        funcOp->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
    return symName && !calledFuncs.contains(symName);
  }

  bool isMUniform(Value v) const {
    DenseSet<Value> inProgress;
    unsigned budget = 128;
    return isMUniformImpl(v, inProgress, budget, /*depth=*/0);
  }

private:
  bool isUniformMemDesc(Value md, DenseSet<Value> &inProgress, unsigned &budget,
                        unsigned depth) const {
    if (depth > 24 || budget == 0)
      return false;
    --budget;
    if (auto arg = dyn_cast<BlockArgument>(md)) {
      if (isKernelEntryArg(arg))
        return true;
      if (auto forOp =
              dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp())) {
        if (arg.getArgNumber() >= 1) {
          if (!inProgress.insert(md).second)
            return true;
          unsigned idx = arg.getArgNumber() - 1;
          auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
          bool ok = isUniformMemDesc(forOp.getInitArgs()[idx], inProgress,
                                     budget, depth + 1) &&
                    isUniformMemDesc(yieldOp.getOperand(idx), inProgress,
                                     budget, depth + 1);
          inProgress.erase(md);
          return ok;
        }
      }
      return false;
    }
    Operation *op = md.getDefiningOp();
    if (!op)
      return false;
    if (isa<LocalAllocOp>(op))
      return true;
    if (op->hasTrait<OpTrait::MemDescViewTrait>() ||
        isa<arith::SelectOp>(op)) {
      return llvm::all_of(op->getOperands(), [&](Value v) {
        return isa<MemDescType>(v.getType())
                   ? isUniformMemDesc(v, inProgress, budget, depth + 1)
                   : isMUniformImpl(v, inProgress, budget, depth + 1);
      });
    }
    return false;
  }

  bool isMUniformImpl(Value v, DenseSet<Value> &inProgress, unsigned &budget,
                      unsigned depth) const {
    if (depth > 24 || budget == 0)
      return false;
    --budget;
    auto tensorTy = dyn_cast<RankedTensorType>(v.getType());
    bool isRowInvariantShape =
        tensorTy &&
        (tensorTy.getRank() == 1 ||
         (tensorTy.getRank() == 2 && tensorTy.getShape()[0] == 1));

    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (tensorTy && !isRowInvariantShape)
        return false;
      if (isKernelEntryArg(arg))
        return true;
      if (auto forOp =
              dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp())) {
        if (!tensorTy && arg == forOp.getInductionVar()) {
          return isMUniformImpl(forOp.getLowerBound(), inProgress, budget,
                                depth + 1) &&
                 isMUniformImpl(forOp.getUpperBound(), inProgress, budget,
                                depth + 1) &&
                 isMUniformImpl(forOp.getStep(), inProgress, budget, depth + 1);
        }
        if (arg.getArgNumber() >= 1) {
          if (!inProgress.insert(v).second)
            return true;
          unsigned idx = arg.getArgNumber() - 1;
          auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
          bool ok = isMUniformImpl(forOp.getInitArgs()[idx], inProgress, budget,
                                   depth + 1) &&
                    isMUniformImpl(yieldOp.getOperand(idx), inProgress, budget,
                                   depth + 1);
          inProgress.erase(v);
          return ok;
        }
      }
      return false;
    }

    Operation *defOp = v.getDefiningOp();
    if (!defOp)
      return false;

    if (isSafePureElementwise(defOp)) {
      return llvm::all_of(defOp->getOperands(), [&](Value opnd) {
        return isMUniformImpl(opnd, inProgress, budget, depth + 1);
      });
    }

    if (!tensorTy) {
      return isa<arith::ConstantOp, triton::GetProgramIdOp,
                 triton::GetNumProgramsOp>(defOp);
    }

    if (auto cst = dyn_cast<arith::ConstantOp>(defOp))
      return isa<SplatElementsAttr>(cst.getValue());
    if (auto splat = dyn_cast<triton::SplatOp>(defOp))
      return isMUniformImpl(splat.getSrc(), inProgress, budget, depth + 1);
    if (auto bcast = dyn_cast<triton::BroadcastOp>(defOp))
      return isMUniformImpl(bcast.getSrc(), inProgress, budget, depth + 1);
    if (auto cvt = dyn_cast<ConvertLayoutOp>(defOp))
      return isMUniformImpl(cvt.getSrc(), inProgress, budget, depth + 1);
    if (!isRowInvariantShape)
      return false;
    if (isa<triton::MakeRangeOp>(defOp))
      return true;
    if (auto exp = dyn_cast<triton::ExpandDimsOp>(defOp))
      return exp.getAxis() == 0 &&
             isMUniformImpl(exp.getSrc(), inProgress, budget, depth + 1);
    if (auto loadOp = dyn_cast<triton::LoadOp>(defOp)) {
      if (loadOp.getIsVolatile())
        return false;
      return llvm::all_of(loadOp->getOperands(), [&](Value opnd) {
        return isMUniformImpl(opnd, inProgress, budget, depth + 1);
      });
    }
    if (auto localLoad = dyn_cast<LocalLoadOp>(defOp))
      return isUniformMemDesc(localLoad.getSrc(), inProgress, budget,
                              depth + 1);
    if (auto redOp = dyn_cast<triton::ReduceOp>(defOp)) {
      for (Operation &op : redOp.getBody()->getOperations()) {
        if (!isa<triton::ReduceReturnOp>(op) && !isSafePureElementwise(&op))
          return false;
        for (Value opnd : op.getOperands()) {
          if (opnd.getParentBlock() != redOp.getBody() &&
              !isMUniformImpl(opnd, inProgress, budget, depth + 1))
            return false;
        }
      }
      return llvm::all_of(redOp.getOperands(), [&](Value src) {
        if (isMUniformImpl(src, inProgress, budget, depth + 1))
          return true;
        auto srcTy = dyn_cast<RankedTensorType>(src.getType());
        return redOp.getAxis() == 0 && srcTy && srcTy.getRank() == 2 &&
               srcTy.getShape()[0] > 1 && toLinearLayout(srcTy).isInjective();
      });
    }
    return false;
  }
};

static bool hasIdenticalLinearLayout(RankedTensorType a, RankedTensorType b) {
  return toLinearLayout(a) == toLinearLayout(b);
}

// Trace a dot operand A back to an eligible transposed 8-bit LocalLoadOp
// inside `forOp`, optionally stepping through a K-only no-op split chain
// (`tt.reshape -> tt.trans -> tt.split* -> ttg.convert_layout`) emitted by
// async RS-WGMMA K-splitting. Every intermediate op is recorded in `chainOps`
// so the closure check rejects any escaping intermediate user.
static LocalLoadOp traceTransposed8BitOpALoad(
    Value aVal, scf::ForOp forOp, SmallVectorImpl<Operation *> &chainOps) {
  chainOps.clear();
  auto aTy = dyn_cast<RankedTensorType>(aVal.getType());
  if (!aTy || aTy.getRank() != 2)
    return nullptr;

  Value cur = aVal;
  for (unsigned depth = 0; depth < 12; ++depth) {
    if (auto loadOp = cur.getDefiningOp<LocalLoadOp>()) {
      if (!forOp->isAncestor(loadOp) ||
          !isEligibleTransposed8BitOpALoad(loadOp))
        return nullptr;
      if (loadOp.getType().getShape()[0] != aTy.getShape()[0])
        return nullptr;
      return loadOp;
    }

    Operation *defOp = cur.getDefiningOp();
    if (!defOp || !forOp->isAncestor(defOp))
      return nullptr;

    if (auto cvt = dyn_cast<ConvertLayoutOp>(defOp)) {
      if (!hasIdenticalLinearLayout(cvt.getType(), cvt.getSrc().getType()))
        return nullptr;
      chainOps.push_back(cvt);
      cur = cvt.getSrc();
      continue;
    }

    if (auto split = dyn_cast<triton::SplitOp>(defOp)) {
      auto srcTy = split.getSrc().getType();
      auto dstTy = cast<RankedTensorType>(cur.getType());
      if (srcTy.getRank() < 3 || srcTy.getShape()[0] != dstTy.getShape()[0])
        return nullptr;
      auto *ctx = srcTy.getContext();
      auto kReg = StringAttr::get(ctx, "register");
      auto dim0 = StringAttr::get(ctx, "dim0");
      LinearLayout srcL = toLinearLayout(srcTy);
      LinearLayout dstL = toLinearLayout(dstTy);
      for (StringAttr dim : srcL.getInDimNames()) {
        if (dim == kReg)
          continue;
        if (!dstL.hasInDim(dim) ||
            srcL.sublayout({dim}, {dim0}) != dstL.sublayout({dim}, {dim0}))
          return nullptr;
      }
      int splitDim = srcTy.getRank() - 1;
      const auto &srcReg = srcL.getBases().lookup(kReg);
      const auto &dstReg = dstL.getBases().lookup(kReg);
      if (srcReg.size() != dstReg.size() + 1)
        return nullptr;
      bool skipped = false;
      size_t dstIdx = 0;
      for (const auto &b : srcReg) {
        if (!skipped && b[splitDim] == 1) {
          if (b[0] != 0)
            return nullptr;
          skipped = true;
          continue;
        }
        if (dstIdx >= dstReg.size() || b[0] != dstReg[dstIdx][0])
          return nullptr;
        ++dstIdx;
      }
      if (!skipped || dstIdx != dstReg.size())
        return nullptr;
      chainOps.push_back(split);
      cur = split.getSrc();
      continue;
    }

    if (auto trans = dyn_cast<triton::TransOp>(defOp)) {
      auto order = trans.getOrder();
      if (order.size() < 3 || order[0] != 0)
        return nullptr;
      chainOps.push_back(trans);
      cur = trans.getSrc();
      continue;
    }

    if (auto reshape = dyn_cast<triton::ReshapeOp>(defOp)) {
      if (reshape.getAllowReorder())
        return nullptr;
      auto srcTy = reshape.getSrc().getType();
      auto dstTy = reshape.getType();
      if (srcTy.getRank() != 2 || dstTy.getRank() < 3 ||
          srcTy.getShape()[0] != dstTy.getShape()[0] ||
          isExpensiveView(srcTy, dstTy))
        return nullptr;
      auto dim0 = StringAttr::get(srcTy.getContext(), "dim0");
      LinearLayout srcL = toLinearLayout(srcTy);
      LinearLayout dstL = toLinearLayout(dstTy);
      if (srcL.sublayout(llvm::to_vector(srcL.getInDimNames()), {dim0}) !=
          dstL.sublayout(llvm::to_vector(dstL.getInDimNames()), {dim0}))
        return nullptr;
      chainOps.push_back(reshape);
      cur = reshape.getSrc();
      continue;
    }

    return nullptr;
  }
  return nullptr;
}

// Compute static trip count when scf.for bounds and positive step are constant.
static std::optional<int64_t> getStaticTripCount(scf::ForOp forOp) {
  std::optional<llvm::APInt> trips = forOp.getStaticTripCount();
  if (!trips)
    return std::nullopt;
  if (trips->ugt(std::numeric_limits<int64_t>::max()))
    return std::numeric_limits<int64_t>::max();
  return static_cast<int64_t>(trips->getZExtValue());
}

// Shuffles per warp executed by lowerPPUTransposed8BitLdMatrix for one
// eligible transposed 8-bit opA local_load (6 shuffles per 16 unique regs).
static int64_t getLoadUnpermuteShufflesPerWarp(LocalLoadOp loadOp) {
  RankedTensorType tensorTy = loadOp.getType();
  auto kReg = StringAttr::get(tensorTy.getContext(), "register");
  LinearLayout regL = toLinearLayout(tensorTy);
  LinearLayout uniqueRegL = actionRemoveBroadcastedRegs(regL).apply(regL);
  int64_t totalUniqueRegs = uniqueRegL.getInDimSize(kReg);
  return (totalUniqueRegs / 16) * 6;
}

// Shuffles per warp executed by UnpermuteMmaRowsOpConversion for one
// accumulator tensor at loop exit (3 shuffles per i32 pair; 16-bit elements
// pack 2 adjacent N columns when reg[0] == (0, 1) and m8RegBit >= 1).
static int64_t getExitUnpermuteShufflesPerWarp(RankedTensorType tensorTy) {
  auto *ctx = tensorTy.getContext();
  auto kReg = StringAttr::get(ctx, "register");
  LinearLayout regL = toLinearLayout(tensorTy);
  LinearLayout uniqueRegL = actionRemoveBroadcastedRegs(regL).apply(regL);
  const auto &regBases = uniqueRegL.getBases().lookup(kReg);

  auto isBasis = [](ArrayRef<int32_t> b, int mVal, int nVal) {
    return b.size() == 2 && b[0] == mVal && b[1] == nVal;
  };
  int m8RegBit = -1;
  for (size_t i = 0; i < regBases.size(); ++i) {
    if (isBasis(regBases[i], 8, 0)) {
      m8RegBit = static_cast<int>(i);
      break;
    }
  }
  int64_t totalUniqueRegs = uniqueRegL.getInDimSize(kReg);
  unsigned elemBits = tensorTy.getElementType().getIntOrFloatBitWidth();
  bool packTwo16Bit =
      elemBits == 16 && m8RegBit >= 1 && isBasis(regBases[0], 0, 1);
  int64_t numPairs =
      packTwo16Bit ? (totalUniqueRegs / 4) : (totalUniqueRegs / 2);
  return numPairs * 3;
}

// Trace a standalone transposed 8-bit opA dot with M-uniform C inside `forOp`
// (e.g. `acc = acc + dot(V_trans, P, 0)`). Returns every SSA value along the
// chain so the caller validates all forward uses of the standalone subgraph.
static bool traceStandalonePermutedDot(
    Value v, scf::ForOp forOp, SmallVectorImpl<LocalLoadOp> &loads,
    DenseSet<Operation *> &dotUsers, DenseSet<Operation *> &loadChainOps,
    SmallVectorImpl<Value> &chainVals, const UniformityContext &uctx,
    unsigned depth = 0) {
  if (depth > 6)
    return false;
  Operation *defOp = v.getDefiningOp();
  if (!defOp || defOp->getBlock() != forOp.getBody())
    return false;
  if (auto cvt = dyn_cast<ConvertLayoutOp>(defOp)) {
    if (!isEligibleMmaAccumulatorType(cvt.getType()) ||
        !isEligibleMmaAccumulatorType(cvt.getSrc().getType()) ||
        !hasIdenticalLinearLayout(cvt.getType(), cvt.getSrc().getType()))
      return false;
    if (!traceStandalonePermutedDot(cvt.getSrc(), forOp, loads, dotUsers,
                                    loadChainOps, chainVals, uctx, depth + 1))
      return false;
    chainVals.push_back(v);
    return true;
  }
  if (auto waitOp = dyn_cast<WarpGroupDotWaitOp>(defOp)) {
    auto res = cast<OpResult>(v);
    unsigned idx = res.getResultNumber();
    if (idx >= waitOp->getNumOperands())
      return false;
    if (!traceStandalonePermutedDot(waitOp->getOperand(idx), forOp, loads,
                                    dotUsers, loadChainOps, chainVals, uctx,
                                    depth + 1))
      return false;
    chainVals.push_back(v);
    return true;
  }
  if (auto dotOp = dyn_cast<triton::DotOp>(defOp)) {
    if (!isEligibleMmaAccumulatorType(dotOp.getType()) ||
        !uctx.isMUniform(dotOp.getC()))
      return false;
    SmallVector<Operation *> aChainOps;
    LocalLoadOp loadOp =
        traceTransposed8BitOpALoad(dotOp.getA(), forOp, aChainOps);
    if (!loadOp)
      return false;
    auto aTy = cast<RankedTensorType>(dotOp.getA().getType());
    if (!hasMatchingMmaMGeometry(aTy, dotOp.getType()) ||
        !hasMatchingMmaMGeometry(loadOp.getType(), dotOp.getType()))
      return false;
    loads.push_back(loadOp);
    dotUsers.insert(dotOp);
    dotUsers.insert(aChainOps.begin(), aChainOps.end());
    loadChainOps.insert(aChainOps.begin(), aChainOps.end());
    chainVals.push_back(v);
    return true;
  }
  if (auto wgmmaOp = dyn_cast<WarpGroupDotOp>(defOp)) {
    if (!isEligibleMmaAccumulatorType(wgmmaOp.getType()) ||
        !uctx.isMUniform(wgmmaOp.getC()))
      return false;
    SmallVector<Operation *> aChainOps;
    LocalLoadOp loadOp =
        traceTransposed8BitOpALoad(wgmmaOp.getA(), forOp, aChainOps);
    if (!loadOp)
      return false;
    auto aTy = cast<RankedTensorType>(wgmmaOp.getA().getType());
    if (!hasMatchingMmaMGeometry(aTy, wgmmaOp.getType()) ||
        !hasMatchingMmaMGeometry(loadOp.getType(), wgmmaOp.getType()))
      return false;
    loads.push_back(loadOp);
    dotUsers.insert(wgmmaOp);
    dotUsers.insert(aChainOps.begin(), aChainOps.end());
    loadChainOps.insert(aChainOps.begin(), aChainOps.end());
    chainVals.push_back(v);
    return true;
  }
  return false;
}

struct HoistCandidate {
  unsigned iterIdx;
  SmallVector<LocalLoadOp> candidateLoads;
  DenseSet<Operation *> allowedLoadUsers;
  DenseSet<Operation *> candidateChainOps;
  Value targetVal;
  Operation *insertAfterOp;
  bool active = true;
};

// Resolve where to place ttpg.unpermute_mma_rows after `forOp`, stepping past
// any single-use post-loop ttpg.warp_group_dot_wait chain so we never shuffle
// an async WGMMA accumulator before wait_group 0 completes.
static bool resolveExitUnpermuteSite(scf::ForOp forOp, unsigned iterIdx,
                                     bool hasPendingAsyncAtExit,
                                     Value &targetVal,
                                     Operation *&insertAfterOp) {
  targetVal = forOp.getResult(iterIdx);
  insertAfterOp = forOp;
  bool sawZeroWait = false;

  while (true) {
    WarpGroupDotWaitOp waitUser = nullptr;
    unsigned waitOperandIdx = 0;
    unsigned numUsers = 0;
    for (OpOperand &use : targetVal.getUses()) {
      ++numUsers;
      if (auto w = dyn_cast<WarpGroupDotWaitOp>(use.getOwner())) {
        waitUser = w;
        waitOperandIdx = use.getOperandNumber();
      }
    }
    if (!waitUser)
      break;
    // If targetVal feeds both a wait and another consumer, we cannot push
    // unpermute past the wait without leaving the side consumer permuted.
    if (numUsers != 1 || waitUser->getBlock() != forOp->getBlock() ||
        waitOperandIdx >= waitUser->getNumResults())
      return false;
    if (waitUser.getPendings() == 0)
      sawZeroWait = true;
    targetVal = waitUser->getResult(waitOperandIdx);
    insertAfterOp = waitUser;
  }

  if (hasPendingAsyncAtExit && !sawZeroWait)
    return false;
  return true;
}

static void tryHoistForLoop(scf::ForOp forOp, const UniformityContext &uctx) {
  auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  auto *ctx = forOp.getContext();

  SmallVector<HoistCandidate> candidates;

  for (unsigned iterIdx = 0; iterIdx < forOp.getNumRegionIterArgs();
       ++iterIdx) {
    BlockArgument iterArg = forOp.getRegionIterArg(iterIdx);
    if (!isEligibleMmaAccumulatorType(iterArg.getType()))
      continue;
    if (!uctx.isMUniform(forOp.getInitArgs()[iterIdx]))
      continue;

    DenseSet<Value> permutedVals;
    DenseSet<Operation *> validatedOps;
    SmallVector<LocalLoadOp> candidateLoads;
    DenseSet<LocalLoadOp> candidateLoadSet;
    DenseSet<Operation *> allowedLoadUsers;
    DenseSet<Operation *> candidateChainOps;

    auto addLoad = [&](LocalLoadOp loadOp) {
      if (candidateLoadSet.insert(loadOp).second)
        candidateLoads.push_back(loadOp);
    };

    permutedVals.insert(iterArg);

    // Fixed-point forward scan over forOp's body:
    // - Forward block order handles diamond DAGs (e.g. x = mulf(acc, c);
    //   y = addf(acc, x)) without use-list LIFO sensitivity.
    // - Re-scanning when standalone dot subgraphs add earlier SSA values
    //   ensures every side consumer of those values is validated.
    bool valid = true;
    bool changed = true;
    while (changed && valid) {
      changed = false;
      for (Operation &op : forOp.getBody()->without_terminator()) {
        bool usesPermuted = false;
        for (Value opnd : op.getOperands()) {
          if (permutedVals.contains(opnd)) {
            usesPermuted = true;
            break;
          }
        }
        if (!usesPermuted || validatedOps.contains(&op))
          continue;

        if (auto dotOp = dyn_cast<triton::DotOp>(&op)) {
          if (permutedVals.contains(dotOp.getA()) ||
              permutedVals.contains(dotOp.getB()) ||
              !permutedVals.contains(dotOp.getC())) {
            valid = false;
            break;
          }
          SmallVector<Operation *> aChainOps;
          LocalLoadOp loadOp =
              traceTransposed8BitOpALoad(dotOp.getA(), forOp, aChainOps);
          if (!loadOp || !isEligibleMmaAccumulatorType(dotOp.getType()) ||
              !hasMatchingMmaMGeometry(
                  cast<RankedTensorType>(dotOp.getA().getType()),
                  dotOp.getType()) ||
              !hasMatchingMmaMGeometry(loadOp.getType(), dotOp.getType())) {
            valid = false;
            break;
          }
          addLoad(loadOp);
          allowedLoadUsers.insert(dotOp);
          allowedLoadUsers.insert(aChainOps.begin(), aChainOps.end());
          candidateChainOps.insert(aChainOps.begin(), aChainOps.end());
          validatedOps.insert(dotOp);
          if (permutedVals.insert(dotOp.getResult()).second)
            changed = true;
          continue;
        }

        if (auto wgmmaOp = dyn_cast<WarpGroupDotOp>(&op)) {
          if (permutedVals.contains(wgmmaOp.getA()) ||
              permutedVals.contains(wgmmaOp.getB()) ||
              !permutedVals.contains(wgmmaOp.getC())) {
            valid = false;
            break;
          }
          SmallVector<Operation *> aChainOps;
          LocalLoadOp loadOp =
              traceTransposed8BitOpALoad(wgmmaOp.getA(), forOp, aChainOps);
          if (!loadOp || !isEligibleMmaAccumulatorType(wgmmaOp.getType()) ||
              !hasMatchingMmaMGeometry(
                  cast<RankedTensorType>(wgmmaOp.getA().getType()),
                  wgmmaOp.getType()) ||
              !hasMatchingMmaMGeometry(loadOp.getType(), wgmmaOp.getType())) {
            valid = false;
            break;
          }
          addLoad(loadOp);
          allowedLoadUsers.insert(wgmmaOp);
          allowedLoadUsers.insert(aChainOps.begin(), aChainOps.end());
          candidateChainOps.insert(aChainOps.begin(), aChainOps.end());
          validatedOps.insert(wgmmaOp);
          if (permutedVals.insert(wgmmaOp.getResult()).second)
            changed = true;
          continue;
        }

        if (auto waitOp = dyn_cast<WarpGroupDotWaitOp>(&op)) {
          bool waitValid = true;
          for (OpOperand &opnd : waitOp->getOpOperands()) {
            if (!permutedVals.contains(opnd.get()))
              continue;
            unsigned idx = opnd.getOperandNumber();
            if (idx >= waitOp->getNumResults()) {
              waitValid = false;
              break;
            }
            Value res = waitOp->getResult(idx);
            if (permutedVals.insert(res).second)
              changed = true;
          }
          if (!waitValid) {
            valid = false;
            break;
          }
          // Wait ops can carry unrelated operands that may become permuted in a
          // later fixed-point pass (e.g. via standalone dot discovery), so keep
          // them eligible for re-visiting.
          continue;
        }

        if (auto cvtOp = dyn_cast<ConvertLayoutOp>(&op)) {
          if (!isEligibleMmaAccumulatorType(cvtOp.getType()) ||
              !isEligibleMmaAccumulatorType(cvtOp.getSrc().getType()) ||
              !hasIdenticalLinearLayout(cvtOp.getType(),
                                        cvtOp.getSrc().getType())) {
            valid = false;
            break;
          }
          validatedOps.insert(cvtOp);
          if (permutedVals.insert(cvtOp.getResult()).second)
            changed = true;
          continue;
        }

        if (isSafePureElementwise(&op) && op.getNumResults() == 1 &&
            isEligibleMmaAccumulatorType(op.getResult(0).getType())) {
          auto resTy = cast<RankedTensorType>(op.getResult(0).getType());
          bool allOperandsValid = true;
          SmallVector<LocalLoadOp> extraLoads;
          DenseSet<Operation *> extraDotUsers;
          DenseSet<Operation *> extraLoadChainOps;
          SmallVector<Value> extraChainVals;

          for (OpOperand &opnd : op.getOpOperands()) {
            Value v = opnd.get();
            if (auto opndTy = dyn_cast<RankedTensorType>(v.getType())) {
              if (!hasIdenticalLinearLayout(opndTy, resTy)) {
                allOperandsValid = false;
                break;
              }
            }
            if (permutedVals.contains(v) || uctx.isMUniform(v))
              continue;
            if (traceStandalonePermutedDot(v, forOp, extraLoads, extraDotUsers,
                                           extraLoadChainOps, extraChainVals,
                                           uctx))
              continue;
            allOperandsValid = false;
            break;
          }
          if (!allOperandsValid) {
            valid = false;
            break;
          }
          for (LocalLoadOp loadOp : extraLoads)
            addLoad(loadOp);
          allowedLoadUsers.insert(extraDotUsers.begin(), extraDotUsers.end());
          candidateChainOps.insert(extraLoadChainOps.begin(),
                                   extraLoadChainOps.end());
          for (Value cv : extraChainVals) {
            if (permutedVals.insert(cv).second)
              changed = true;
          }
          validatedOps.insert(&op);
          if (permutedVals.insert(op.getResult(0)).second)
            changed = true;
          continue;
        }

        // Any other user (tt.reduce, tt.trans, tt.store, nested loop, etc.)
        // cannot be traversed safely.
        valid = false;
        break;
      }
    }

    if (!valid || candidateLoads.empty())
      continue;
    if (!permutedVals.contains(yieldOp.getOperand(iterIdx)))
      continue;

    // Verify no permuted value escapes into a nested region or another
    // yield operand.
    for (Value pv : permutedVals) {
      for (OpOperand &use : pv.getUses()) {
        Operation *user = use.getOwner();
        if (user->getBlock() != forOp.getBody()) {
          valid = false;
          break;
        }
        if (user == yieldOp) {
          if (use.getOperandNumber() != iterIdx) {
            valid = false;
            break;
          }
          continue;
        }
        if (!validatedOps.contains(user) && !isa<WarpGroupDotWaitOp>(user)) {
          valid = false;
          break;
        }
      }
      if (!valid)
        break;
    }
    if (!valid)
      continue;

    // Track in-flight async WGMMA groups in FIFO order together with SSA-tied
    // waits. WGMMAWaitGroupOp only ties registers for its explicit SSA operands,
    // so a yielded value is considered retired only when every async group it
    // depends on has been popped from `inFlightGroups` AND the value passed
    // through a wait op after that retirement.
    SmallVector<Operation *> inFlightGroups;
    DenseMap<Value, llvm::SmallDenseSet<Operation *, 2>> pendingGroups;
    bool hasNestedWgmma = false;

    auto isInFlight = [&](Operation *groupOp) {
      return llvm::is_contained(inFlightGroups, groupOp);
    };

    for (Operation &op : forOp.getBody()->without_terminator()) {
      if (auto waitOp = dyn_cast<WarpGroupDotWaitOp>(&op)) {
        int pendings = std::max<int>(0, waitOp.getPendings());
        if (pendings == 0) {
          inFlightGroups.clear();
        } else if (!hasNestedWgmma &&
                   inFlightGroups.size() > static_cast<size_t>(pendings)) {
          size_t toPop = inFlightGroups.size() - static_cast<size_t>(pendings);
          inFlightGroups.erase(inFlightGroups.begin(),
                               inFlightGroups.begin() + toPop);
        }
        for (OpOperand &opnd : waitOp->getOpOperands()) {
          unsigned idx = opnd.getOperandNumber();
          if (idx >= waitOp->getNumResults())
            continue;
          auto it = pendingGroups.find(opnd.get());
          if (it == pendingGroups.end())
            continue;
          llvm::SmallDenseSet<Operation *, 2> remaining;
          for (Operation *g : it->second) {
            if (isInFlight(g))
              remaining.insert(g);
          }
          if (!remaining.empty())
            pendingGroups[waitOp->getResult(idx)] = std::move(remaining);
        }
        continue;
      }

      if (auto wgmmaOp = dyn_cast<WarpGroupDotOp>(&op)) {
        if (wgmmaOp.getIsAsync()) {
          inFlightGroups.push_back(wgmmaOp);
          if (permutedVals.contains(wgmmaOp.getResult())) {
            auto &groups = pendingGroups[wgmmaOp.getResult()];
            if (auto it = pendingGroups.find(wgmmaOp.getC());
                it != pendingGroups.end())
              groups.insert(it->second.begin(), it->second.end());
            groups.insert(wgmmaOp);
          }
        } else {
          // Synchronous WGMMA emits wait_group 0 on completion.
          inFlightGroups.clear();
        }
        continue;
      }

      if (auto scaledOp = dyn_cast<WarpGroupDotScaledOp>(&op)) {
        if (scaledOp.getIsAsync())
          inFlightGroups.push_back(scaledOp);
        else
          inFlightGroups.clear();
        continue;
      }

      if (op.getNumRegions() > 0) {
        op.walk([&](Operation *nested) {
          if (isa<WarpGroupDotOp, WarpGroupDotScaledOp>(nested))
            hasNestedWgmma = true;
        });
      }

      llvm::SmallDenseSet<Operation *, 2> merged;
      for (Value opnd : op.getOperands()) {
        if (auto it = pendingGroups.find(opnd); it != pendingGroups.end())
          merged.insert(it->second.begin(), it->second.end());
      }
      if (!merged.empty()) {
        for (Value res : op.getResults()) {
          if (permutedVals.contains(res))
            pendingGroups[res] = merged;
        }
      }
    }

    auto yieldIt = pendingGroups.find(yieldOp.getOperand(iterIdx));
    bool hasPendingAsyncAtExit =
        yieldIt != pendingGroups.end() && !yieldIt->second.empty();
    Value targetVal;
    Operation *insertAfterOp = nullptr;
    if (!resolveExitUnpermuteSite(forOp, iterIdx, hasPendingAsyncAtExit,
                                  targetVal, insertAfterOp))
      continue;

    candidates.push_back(HoistCandidate{iterIdx, std::move(candidateLoads),
                                        std::move(allowedLoadUsers),
                                        std::move(candidateChainOps), targetVal,
                                        insertAfterOp, /*active=*/true});
  }

  // Compute the maximal closed subset of active candidates whose local_loads
  // (and any intermediate K-split chain ops) are exclusively consumed within
  // the subset. This allows shared-LHS multi-accumulator loops (e.g. dual-GEMM)
  // to hoist together while rejecting any load or split chain with a side
  // consumer.
  bool pruned = true;
  while (pruned) {
    pruned = false;
    DenseSet<Operation *> unionAllowedUsers;
    for (const HoistCandidate &c : candidates) {
      if (c.active)
        unionAllowedUsers.insert(c.allowedLoadUsers.begin(),
                                 c.allowedLoadUsers.end());
    }
    auto hasDisallowedUser = [&](Operation *op) {
      for (OpOperand &use : op->getUses()) {
        Operation *user = use.getOwner();
        if (unionAllowedUsers.contains(user))
          continue;
        // Allow WarpGroupDotWaitOp as a pure live-range pin for RS-WGMMA
        // operand A when its corresponding wait result is unused.
        if (auto waitOp = dyn_cast<WarpGroupDotWaitOp>(user)) {
          unsigned idx = use.getOperandNumber();
          if (idx < waitOp->getNumResults() &&
              waitOp->getResult(idx).use_empty())
            continue;
        }
        return true;
      }
      return false;
    };
    for (HoistCandidate &c : candidates) {
      if (!c.active)
        continue;
      for (LocalLoadOp loadOp : c.candidateLoads) {
        if (loadOp->hasAttr(kPermutedNonKAttr) || hasDisallowedUser(loadOp)) {
          c.active = false;
          pruned = true;
          break;
        }
      }
      if (!c.active)
        continue;
      for (Operation *chainOp : c.candidateChainOps) {
        if (hasDisallowedUser(chainOp)) {
          c.active = false;
          pruned = true;
          break;
        }
      }
    }
  }

  // Evaluate shuffle profitability per connected component of active candidates
  // sharing any LocalLoadOp (counting each unique load once). Skip components
  // whose exit unpermute cost meets or exceeds the saved in-loop load shuffles.
  constexpr int64_t kDefaultDynamicTripCount = 16;
  std::optional<int64_t> staticTrips = getStaticTripCount(forOp);
  int64_t effectiveTrips = staticTrips.value_or(kDefaultDynamicTripCount);

  DenseMap<LocalLoadOp, SmallVector<size_t, 2>> loadToCandidates;
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (!candidates[i].active)
      continue;
    for (LocalLoadOp loadOp : candidates[i].candidateLoads)
      loadToCandidates[loadOp].push_back(i);
  }

  SmallVector<bool> visitedCand(candidates.size(), false);
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (!candidates[i].active || visitedCand[i])
      continue;
    SmallVector<size_t> comp;
    SmallVector<size_t> worklist = {i};
    visitedCand[i] = true;
    while (!worklist.empty()) {
      size_t cur = worklist.pop_back_val();
      comp.push_back(cur);
      for (LocalLoadOp loadOp : candidates[cur].candidateLoads) {
        for (size_t neighbor : loadToCandidates[loadOp]) {
          if (!visitedCand[neighbor]) {
            visitedCand[neighbor] = true;
            worklist.push_back(neighbor);
          }
        }
      }
    }

    DenseSet<LocalLoadOp> compLoads;
    int64_t savedPerIter = 0;
    int64_t exitShuffles = 0;
    for (size_t idx : comp) {
      const HoistCandidate &c = candidates[idx];
      for (LocalLoadOp loadOp : c.candidateLoads) {
        if (compLoads.insert(loadOp).second)
          savedPerIter += getLoadUnpermuteShufflesPerWarp(loadOp);
      }
      if (!c.targetVal.use_empty()) {
        exitShuffles += getExitUnpermuteShufflesPerWarp(
            cast<RankedTensorType>(c.targetVal.getType()));
      }
    }

    uint64_t savedShuffles =
        (effectiveTrips > 0 && savedPerIter > 0)
            ? llvm::SaturatingMultiply<uint64_t>(
                  static_cast<uint64_t>(savedPerIter),
                  static_cast<uint64_t>(effectiveTrips))
            : 0;
    if (savedShuffles <= static_cast<uint64_t>(exitShuffles)) {
      for (size_t idx : comp)
        candidates[idx].active = false;
    }
  }

  // Commit hoisting for all surviving candidates.
  for (HoistCandidate &c : candidates) {
    if (!c.active)
      continue;
    for (LocalLoadOp loadOp : c.candidateLoads)
      loadOp->setAttr(kPermutedNonKAttr, UnitAttr::get(ctx));

    if (!c.targetVal.use_empty()) {
      OpBuilder builder(ctx);
      builder.setInsertionPointAfter(c.insertAfterOp);
      auto unpermOp =
          UnpermuteMmaRowsOp::create(builder, forOp.getLoc(), c.targetVal);
      c.targetVal.replaceAllUsesExcept(unpermOp.getResult(), unpermOp);
    }
  }
}

static bool isSupportedTarget(ModuleOp mod) {
  if (TritonGPUDialect::getThreadsPerWarp(mod) != 32)
    return false;
  auto targetAttr = mod->getAttrOfType<StringAttr>("ttg.target");
  if (!targetAttr)
    return false;
  StringRef target = targetAttr.getValue();
  if (!target.consume_front("ppu:"))
    return false;
  int cc = 0;
  if (target.getAsInteger(10, cc))
    return false;
  return cc >= 89 && cc < 100;
}

} // namespace

struct TritonPPUGPUHoistTransposed8BitUnpermutePass
    : public ::mlir::impl::TritonPPUGPUHoistTransposed8BitUnpermutePassBase<
          TritonPPUGPUHoistTransposed8BitUnpermutePass> {
  using ::mlir::impl::TritonPPUGPUHoistTransposed8BitUnpermutePassBase<
      TritonPPUGPUHoistTransposed8BitUnpermutePass>::
      TritonPPUGPUHoistTransposed8BitUnpermutePassBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    if (!isSupportedTarget(mod))
      return;
    UniformityContext uctx(mod);
    mod.walk([&](scf::ForOp forOp) { tryHoistForLoop(forOp, uctx); });
  }
};

} // namespace mlir
