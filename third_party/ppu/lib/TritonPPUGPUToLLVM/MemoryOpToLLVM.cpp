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
#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "Utility.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include <array>

namespace SharedToDotOperandPPUAIUV1 {
Value convertLayout(int opIdx, ConversionPatternRewriter &rewriter,
                    Location loc, Value tensor, DotOperandEncodingAttr encoding,
                    const SharedMemoryObject &smemObj,
                    const LLVMTypeConverter *typeConverter, Value thread,
                    ArrayRef<unsigned> aiuLoad);
}

namespace SharedToDotOperandPPUAIUV1m8 {
Value convertLayout(int opIdx, ConversionPatternRewriter &rewriter,
                    Location loc, Value tensor, DotOperandEncodingAttr encoding,
                    const SharedMemoryObject &smemObj,
                    const LLVMTypeConverter *typeConverter, Value thread,
                    ArrayRef<unsigned> aiuLoad);
}

namespace SharedToDotOperandPPUAIUV2 {
Value convertLayout(int opIdx, ConversionPatternRewriter &rewriter,
                    Location loc, Value tensor,
                    DotOperandEncodingAttr bEncoding,
                    const SharedMemoryObject &smemObj,
                    const LLVMTypeConverter *typeConverter, Value thread,
                    ArrayRef<unsigned> aiuLoad);
}

namespace {

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::ppu;
using namespace mlir::LLVM::PPU;

LogicalResult lowerLdStMatrix(
    Location loc, const LinearLayout &regLayout, MemDescType memDescType,
    SmallVector<Value> &vals, // Input for stmatrix, output for ldmatrix
    SharedMemoryObject smemObj, ConversionPatternRewriter &rewriter,
    const ppu::TargetInfo &targetInfo, const LLVMTypeConverter *typeConverter) {
  bool isStore = !vals.empty();
  if ((isStore && !targetInfo.supportStMatrix()) ||
      (!isStore && !targetInfo.supportLdMatrix()))
    return failure();

  // Remove broadcasting from regLayout
  auto removeBroadcast = actionRemoveBroadcastedRegs(regLayout);
  if (!removeBroadcast.isIdentity()) {
    if (isStore) {
      auto newRegLayout = removeBroadcast.apply(regLayout);
      vals = removeBroadcast.apply(vals);
      return lowerLdStMatrix(loc, newRegLayout, memDescType, vals, smemObj,
                             rewriter, targetInfo, typeConverter);
    } else {
      auto newRegLayout = removeBroadcast.apply(regLayout);
      auto result =
          lowerLdStMatrix(loc, newRegLayout, memDescType, vals, smemObj,
                          rewriter, targetInfo, typeConverter);
      if (succeeded(result)) {
        vals = broadcastAs(vals, regLayout);
      }
      return result;
    }
  }
  if (isa<PaddedSharedEncodingAttr>(memDescType.getEncoding())) {
    return failure();
  }
  auto memLayout = toLinearLayout(memDescType);
  auto cvt = regLayout.invertAndCompose(memLayout);
  auto kBlock = StringAttr::get(loc.getContext(), "block");
  auto maybeSublayout = cvt.quotient({kBlock});
  if (!maybeSublayout) {
    return failure();
  }
  cvt = maybeSublayout.value();
  auto smemBase = smemObj.getBase();
  auto affineOffset = smemObj.getShmemOffset(loc, rewriter, memDescType);
  auto maskSpanAffineOffset = smemObj.getMaskSpanOffsets(memDescType);
  auto llvmElemTy = typeConverter->convertType(memDescType.getElementType());
  for (bool transpose : {false, true}) {
    auto result = LLVM::PPU::lowerLdStMatrix(
        loc, cvt, transpose, vals, smemBase, affineOffset, maskSpanAffineOffset,
        llvmElemTy, rewriter, targetInfo);
    if (succeeded(result)) {
      return result;
    }
  }
  return failure();
}

LogicalResult lowerPPULdMatrix(
    Location loc, RankedTensorType tensorTy, MemDescType memDescType,
    bool transpose, Value &src, // Output for ldmatrix
    SharedMemoryObject smemObj, Type llvmElemTy,
    ConversionPatternRewriter &rewriter, const ppu::TargetInfo &targetInfo, const LLVMTypeConverter *typeConverter,
    std::pair<size_t, Type> *const llvmOpCount = nullptr) {
  // Lower load via ppu.ldmatrix
  if (!targetInfo.supportLdMatrix())
    return failure();

  bool isPPU0010 = false;
  bool isPPU0015 = false;
  bool useM8MMA = false;
  bool useN8MMA = false;
  bool isPPU0017 = false;
  bool isPPU0017Wgmma = false;
  auto dotEnc = dyn_cast<DotOperandEncodingAttr>(tensorTy.getEncoding());
  if (dotEnc) {
    auto mmaEncoding =
        dyn_cast<triton::gpu::PPUMmaEncodingAttr>(dotEnc.getParent());
    if (mmaEncoding &&
        (mmaEncoding.isPPU0010() || mmaEncoding.isPPU0015() ||
         mmaEncoding.isPPU0017() || mmaEncoding.isPPU0017Wgmma())) {
      isPPU0010 = mmaEncoding.isPPU0010();
      isPPU0015 = mmaEncoding.isPPU0015();
      useM8MMA =
          mmaEncoding.getInstrShape().size() >= 2 &&
          mmaEncoding.getInstrShape()[mmaEncoding.getInstrShape().size() - 2] ==
              8;
      isPPU0017 = mmaEncoding.isPPU0017();
      useN8MMA = isPPU0017 && mmaEncoding.getInstrShape().size() >= 2 &&
                 mmaEncoding.getInstrShape().back() == 8;
      isPPU0017Wgmma = mmaEncoding.isPPU0017Wgmma();
    }
  }
  if (!isPPU0010 && !isPPU0015 && !isPPU0017)
    return failure();

  auto rank = tensorTy.getRank();
  auto kOrder = dotEnc.getOpIdx() == 0 ? rank - 1 : rank - 2;
  auto nonKOrder = dotEnc.getOpIdx() == 0 ? rank - 2 : rank - 1;
  auto bitwidth = tensorTy.getElementTypeBitWidth();
  auto shape = tensorTy.getShape();

  // Limitation: check kWidth * bitwidth
  if (dotEnc.getKWidth() * bitwidth != 32)
    return failure();

  // Limitation: Only support 2d matrices now but we should
  // be able to support 3D minor changes
  if (rank > 2)
    return failure();

  // Limitation: Minimum tile size
  if (bitwidth == 8) {
    if (shape[kOrder] < 32 || shape[nonKOrder] < 16)
      return failure();
  } else {
    if (shape[kOrder] < (8 * 16 / bitwidth) || shape[nonKOrder] < 8)
      return failure();
  }

  if (useN8MMA && dotEnc.getOpIdx() == 1 && shape[kOrder] < 16 * 16 / bitwidth)
    return failure();

  assert(llvmOpCount == nullptr && "NYI");
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto smemBase = smemObj.getBase();
  auto *ctx = tensorTy.getContext();
  auto regL = toLinearLayout(tensorTy.getShape(), tensorTy.getEncoding());
  auto memL = toLinearLayout(memDescType.getShape(), memDescType.getEncoding());
  auto cvt = minimalCvtLayout(memDescType, tensorTy);

  auto S = [ctx](StringRef v) { return StringAttr::get(ctx, v); };
  auto kReg = S("register");
  auto kLane = S("lane");
  auto kWarp = S("warp");
  auto kBlock = S("block");
  auto kOffset = S("offset");
  auto smemPtrTy = ptr_ty(ctx, 3);
  // In the transpose case, consecutive elements are not stored contiguously
  // so we cannot split an fp32
  // We could support bitwidth == 8, but it'd be a rather weird layout
  // so we don't do that for now
  // if ((!transpose && bitwidth > 32) || (transpose && bitwidth != 16))

  // support bitwidth == 8 on PPU
  if ((!transpose && bitwidth > 32) ||
      (transpose && bitwidth != 16 && bitwidth != 8))
    return failure();

  bool Opb8bLdmatrix = isPPU0010 && !useM8MMA && bitwidth == 8 &&
                       dotEnc.getOpIdx() == 1 && transpose;
  if (bitwidth == 8 && transpose && !Opb8bLdmatrix)
    return failure();

  // Inter block stmatrix is not supported
  if (cvt.hasInDim(kBlock))
    return failure();

  auto srcVals = SmallVector<Value>{};

  // Remove broadcasting on the register dimension
  auto removeBroadcast = actionRemoveBroadcastedRegs(cvt);
  cvt = removeBroadcast.apply(cvt);

  std::optional<ColumnAction> maybePermutation;
  LinearLayout tile;
  if (!transpose) {
    tile = LinearLayout::identity1D(32 / bitwidth, kReg, kOffset) *
           LinearLayout::identity1D(4, kLane, kOffset);

    // Find if there is a register permutation that allows us to divideLeft
    // We need to pass the map from regs to offsets, as is cvt
    // maybePermutation = regPermForDivideLeft(cvt, tile);
    maybePermutation = regPermForDivide(cvt, tile, /*left=*/true);
    if (!maybePermutation.has_value()) {
      return failure();
    }
    auto permutation = maybePermutation.value();
    // Check if the action indeed allows us to divideLeft
    cvt = permutation.apply(cvt);
  }

  LinearLayout reps;
  if (!transpose) {
    auto maybeQuot = divideLeft(cvt, tile);
    if (!maybeQuot.has_value()) {
      return failure();
    }
    reps = zerosLike(tile) * maybeQuot.value();
  } else {
    // Division does not quite work here. To define this properly, we would need
    // to define a different multiplication that does:
    // A *' B = [[0, A], [B, 0]] and define leftDivision for it
    // We do it ad-hoc for now, as I beleive there's not much demand for this op
    // outside of this lowering.

    // We implement leftDivision as above for B = identity1D(8, kLane, kOffset)
    // Divisibility in the sense above is the same as regular divisibility
    // You need to see that the tile A is a sublayout of the matrix, and that
    // it has zeros above it and to its right.

    // In particular, offsets lanes 4, 8, 16 map to offsets 1, 2, 4...
    const auto &laneBases = cvt.getBases().find(kLane)->second;
    for (int i = 0; i < 3; ++i) {
      if (laneBases[i + 2][0] != (1 << i))
        return failure();
    }
    // ... and no other basis should depend on 1, 2, 4
    // Note that this gives us the usual alignment condition, but we have
    // translated it to checking that the matrix to the left of A is all zeros
    for (auto dim : cvt.getInDimNames()) {
      const auto &bases = cvt.getBases().find(dim)->second;
      for (auto [i, basis] : llvm::enumerate(bases)) {
        if (dim == kLane && i >= 2)
          continue;
        if (basis[0] & 0b111)
          return failure();
      }
    }

    // Hack: We are not going to use in the rest of the function reps[kLane][2:]
    // so we don't need to zero them out
    reps = cvt;
  }

  // We must have at least 2 register elements to use stmatrix.trans
  if (transpose && reps.getInDimSizeLog2(kReg) < llvm::Log2_32(32 / bitwidth)) {
    return failure();
  }

  // Choose up to 4 packs of 32-bit elements indexed by the next (at most) two
  // bases as the vectorisation factor. We don't consider the basis of the tile
  // for vectorisation so we substract them
  auto vec = std::min<int32_t>(2, reps.getInDimSizeLog2(kReg) -
                                      llvm::Log2_32(32 / bitwidth));

  // Map from kReg, kLane, kWarp to beginning of each tile
  assert(reps.getOutDimSize(kOffset) == cvt.getOutDimSize(kOffset));

  LinearLayout addrLayout = choosePPULdMatrixLayout(dotEnc, shape, transpose,
                                                    bitwidth, Opb8bLdmatrix);
  LinearLayout sharedLayout =
      triton::gpu::toLinearLayout(shape, memDescType.getEncoding());
  LinearLayout regToSharedLayout = addrLayout.invertAndCompose(sharedLayout);
  std::optional<int32_t> maxVecElems = 8 * 16 / bitwidth;
  LinearLayout dynamicAddrLayout =
      regToSharedLayout.sublayout({kLane, kWarp, kBlock}, {kOffset});
  auto i8Tile =
      zerosLike(LinearLayout::identity1D(bitwidth / 8, kReg, kOffset));
  auto i8AddrLayout = i8Tile * dynamicAddrLayout;
  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  Value regBase = applyLinearLayout(loc, rewriter, i8AddrLayout,
                                    {{kReg, b.i32_val(0)},
                                     {kLane, laneId},
                                     {kWarp, warpId},
                                     {kBlock, b.i32_val(0)}})[0]
                      .second;
  Value shmemOffset = smemObj.getShmemOffset(loc, rewriter, memDescType);
  Value shmemOffsetI8 = b.mul(shmemOffset, b.i32_val(bitwidth / 8));
  regBase = b.xor_(regBase, shmemOffsetI8);

  // Elements per op
  auto nVecs = 1 << vec;
  bool useLDmatx2 = false;
  if (useM8MMA || useN8MMA) {
    const int vecElems =
        std::min(regToSharedLayout.getNumConsecutiveInOut(),
                 maxVecElems.value_or(std::numeric_limits<int>::max()));
    auto vecTy = vec_ty(llvmElemTy, vecElems);
    auto numElems = vecTy.getNumElements();
    auto numElemsI32 = numElems * bitwidth / 32;
    // use ppu.ldmatrix.x2 for PPUv1m8 and the narrow N8 B tile
    useLDmatx2 = numElemsI32 == 2;
  }
  if (useN8MMA && dotEnc.getOpIdx() == 1 && shape[kOrder] < 32 * 16 / bitwidth)
    useLDmatx2 = true;
  if (((useM8MMA || useN8MMA) && useLDmatx2) ||
      (isPPU0010 && !useM8MMA && Opb8bLdmatrix))
    nVecs = 2;
  auto elemsPerVec = 32 / bitwidth;
  auto step = nVecs * elemsPerVec;
  auto [nAdditive, permStrides] = actionAdditiveStrides(
      reps, dynamicAddrLayout, smemObj.getMaskSpanOffsets(memDescType), step);
  reps = permStrides.apply(reps);
  for (int i = 0; i < cvt.getInDimSize(kReg); i += nAdditive) {
    auto regIdx = reps.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second;
    auto regIdxI8 = regIdx * (bitwidth / 8);
    Value offset = b.xor_(regBase, b.i32_val(regIdxI8));
    for (int i2 = 0; i2 < nAdditive; i2 += step) {
      auto regIdxAdd =
          reps.apply({{kReg, i2}, {kLane, 0}, {kWarp, 0}})[0].second;
      auto regIdxAddI8 = regIdxAdd * (bitwidth / 8);
      Value innerOffset = b.add(offset, b.i32_val(regIdxAddI8));
      auto vecAddr = b.gep(smemPtrTy, i8_ty, smemBase, innerOffset,
                           LLVM::GEPNoWrapFlags::inbounds);
      Type packedTy = vec_ty(llvmElemTy, 32 / bitwidth);
      Type matTy = nVecs == 1
                       ? i32_ty
                       : static_cast<Type>(LLVM::LLVMStructType::getLiteral(
                             ctx, SmallVector<Type>(nVecs, i32_ty)));
      auto ldmatrixOp = rewriter.create<triton::ppugpu::PPULoadMatrixOp>(
          loc, matTy, vecAddr,
          /*needTrans=*/transpose, Opb8bLdmatrix);
      // v1.5 and later load transposed four-vector operands with the x4 form
      // instead of the legacy m16n16.x1.trans instruction.
      if (isPPU0015 || isPPU0017 || isPPU0017Wgmma)
        ldmatrixOp->setAttr("is_gte_0015", rewriter.getUnitAttr());
      if (useN8MMA)
        ldmatrixOp->setAttr("is_n8_mma", rewriter.getUnitAttr());
      Value res = ldmatrixOp.getResult();

      // Extract result into srcVals
      bool needExchange = false;
      if ((isPPU0015 || isPPU0017 || isPPU0017Wgmma) && dotEnc &&
          dotEnc.getOpIdx() == 1) {
        needExchange = true;
      }
      // The exchange reorders the four sub-matrices of an x4 load; the x2 form
      // returns its two sub-matrices already in layout order.
      if (nVecs != 4)
        needExchange = false;
      if (useN8MMA)
        needExchange = false;

      if (needExchange) {
        auto resultType = cast<LLVM::LLVMStructType>(res.getType());
        assert(resultType.getBody().size() == 4 && "Unexpected vector size");
        SmallVector<Value> elemsI32;
        elemsI32.push_back(b.extract_val(i32_ty, res, 0));
        elemsI32.push_back(b.extract_val(i32_ty, res, 2));
        elemsI32.push_back(b.extract_val(i32_ty, res, 1));
        elemsI32.push_back(b.extract_val(i32_ty, res, 3));
        for (int j = 0; j < 4; j++) {
          Value output =
              b.bitcast(elemsI32[j], vec_ty(llvmElemTy, elemsPerVec));
          for (int k = 0; k < elemsPerVec; k++) {
            srcVals.push_back(
                b.extract_element(llvmElemTy, output, b.i32_val(k)));
          }
        }
      } else {
        for (int j = 0; j < nVecs; j++) {
          Value output = nVecs == 1 ? res : b.extract_val(i32_ty, res, j);
          output = b.bitcast(output, vec_ty(llvmElemTy, elemsPerVec));
          for (int k = 0; k < elemsPerVec; k++) {
            srcVals.push_back(
                b.extract_element(llvmElemTy, output, b.i32_val(k)));
          }
        }
      }
    }
  }
  srcVals = permStrides.inverse().apply(srcVals);

  // Undo the permutation and the removeBroadcast
  if (maybePermutation.has_value()) {
    auto invPerm = maybePermutation.value().inverse();
    srcVals = invPerm.apply(srcVals);
  }
  srcVals = broadcastAs(srcVals, regL);
  auto structTy = LLVM::LLVMStructType::getLiteral(
      ctx, SmallVector<Type>(srcVals.size(), llvmElemTy));
  src = packLLElements(loc, typeConverter, srcVals, rewriter, structTy);
  return success();
}

// Prove that the base pointer of a shared-memory memdesc is aligned to
// `requiredAlign` bytes (a power of two) by checking both its
// SharedEncodingTrait alignment and its allocation/view provenance. Returns
// false conservatively for unproven producers.
static bool isProvenAlignedMemDescBase(Value memDescVal, uint32_t requiredAlign,
                                       llvm::SmallDenseSet<Value> &visited) {
  assert(llvm::isPowerOf2_32(requiredAlign) && "alignment must be power of 2");
  const uint64_t alignMask = requiredAlign - 1;
  if (!visited.insert(memDescVal).second)
    return true;

  auto memDescTy = dyn_cast<MemDescType>(memDescVal.getType());
  if (!memDescTy)
    return false;
  auto sharedEnc = dyn_cast<SharedEncodingTrait>(memDescTy.getEncoding());
  if (!sharedEnc)
    return false;
  int32_t encAlign = sharedEnc.getAlignment();
  if (encAlign < static_cast<int32_t>(requiredAlign) ||
      (encAlign & alignMask) != 0)
    return false;

  if (auto arg = dyn_cast<BlockArgument>(memDescVal)) {
    Block *owner = arg.getOwner();
    Operation *parentOp = owner->getParentOp();
    if (auto forOp = dyn_cast<scf::ForOp>(parentOp);
        forOp && owner->isEntryBlock()) {
      if (arg == forOp.getInductionVar())
        return false;
      unsigned iterIdx = arg.getArgNumber() - forOp.getNumInductionVars();
      if (iterIdx >= forOp.getInitArgs().size())
        return false;
      auto yieldOp = dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      if (!yieldOp || iterIdx >= yieldOp.getNumOperands())
        return false;
      return isProvenAlignedMemDescBase(forOp.getInitArgs()[iterIdx],
                                        requiredAlign, visited) &&
             isProvenAlignedMemDescBase(yieldOp.getOperand(iterIdx),
                                        requiredAlign, visited);
    }
    if (auto wsOp = dyn_cast<WarpSpecializePartitionsOp>(parentOp);
        wsOp && owner->isEntryBlock()) {
      auto captures = wsOp.getParentOp().getExplicitCaptures();
      if (arg.getArgNumber() >= captures.size())
        return false;
      return isProvenAlignedMemDescBase(captures[arg.getArgNumber()],
                                        requiredAlign, visited);
    }
    // Reject unproven entry-block arguments (function parameters, RegionBranchOp
    // region args, etc.); allow non-entry CFG block args by checking edges.
    if (owner->isEntryBlock())
      return false;
    // CFG block argument (e.g. after scf-to-cf): check all predecessor edges.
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
        if (!isProvenAlignedMemDescBase(operands[arg.getArgNumber()],
                                        requiredAlign, visited))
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
    if (!allocOp.isSharedMemoryAlloc() ||
        allocAlign < static_cast<int32_t>(requiredAlign) ||
        (allocAlign & alignMask) != 0)
      return false;
    if (auto offAttr =
            allocOp->getAttrOfType<IntegerAttr>("allocation.offset")) {
      if ((offAttr.getValue().getZExtValue() & alignMask) != 0)
        return false;
    }
    return true;
  }
  if (auto subsliceOp = dyn_cast<MemDescSubsliceOp>(defOp)) {
    // MemDescSubsliceOp preserves smemObj.base; subslice offset alignment is
    // checked separately via getMaskSpanOffsets.
    return isProvenAlignedMemDescBase(subsliceOp.getSrc(), requiredAlign,
                                      visited);
  }
  if (auto transOp = dyn_cast<MemDescTransOp>(defOp)) {
    return isProvenAlignedMemDescBase(transOp.getSrc(), requiredAlign, visited);
  }
  if (auto reshapeOp = dyn_cast<MemDescReshapeOp>(defOp)) {
    return isProvenAlignedMemDescBase(reshapeOp.getSrc(), requiredAlign,
                                      visited);
  }
  if (auto indexOp = dyn_cast<MemDescIndexOp>(defOp)) {
    if (isa<PaddedSharedEncodingAttr>(memDescTy.getEncoding()))
      return false;
    Type elemTy = memDescTy.getElementType();
    if (!elemTy.isIntOrFloat() || (elemTy.getIntOrFloatBitWidth() % 8) != 0)
      return false;
    int64_t strideElems = product(
        getAllocationShapePerCTA(memDescTy.getEncoding(), memDescTy.getShape()));
    int64_t strideBytes = strideElems * (elemTy.getIntOrFloatBitWidth() / 8);
    if ((strideBytes & alignMask) != 0)
      return false;
    return isProvenAlignedMemDescBase(indexOp.getSrc(), requiredAlign, visited);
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
    uint64_t srcSpanElems = SharedMemoryObject::getMaskSpanOffsets(srcTy);
    if (((srcSpanElems * srcElemBytes) & alignMask) != 0)
      return false;
    return isProvenAlignedMemDescBase(reinterpretOp.getSrc(), requiredAlign,
                                      visited);
  }
  if (auto selectOp = dyn_cast<arith::SelectOp>(defOp)) {
    return isProvenAlignedMemDescBase(selectOp.getTrueValue(), requiredAlign,
                                      visited) &&
           isProvenAlignedMemDescBase(selectOp.getFalseValue(), requiredAlign,
                                      visited);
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
    return isProvenAlignedMemDescBase(thenYield.getOperand(resIdx),
                                      requiredAlign, visited) &&
           isProvenAlignedMemDescBase(elseYield.getOperand(resIdx),
                                      requiredAlign, visited);
  }
  if (auto forOp = dyn_cast<scf::ForOp>(defOp)) {
    unsigned resIdx = cast<OpResult>(memDescVal).getResultNumber();
    auto yieldOp = dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    if (!yieldOp || resIdx >= forOp.getInitArgs().size() ||
        resIdx >= yieldOp.getNumOperands())
      return false;
    return isProvenAlignedMemDescBase(forOp.getInitArgs()[resIdx],
                                      requiredAlign, visited) &&
           isProvenAlignedMemDescBase(yieldOp.getOperand(resIdx), requiredAlign,
                                      visited);
  }
  return false;
}

// Route (2*gid, 2*gid + 1) -> (gid, gid + 8) within a warp using 3 shuffles.
struct NonKUnpermuteHelper {
  Value half;
  Value rotLane;

  NonKUnpermuteHelper(TritonLLVMOpBuilder &b, Value laneId) {
    half = b.icmp_uge(laneId, b.i32_val(16));
    Value gid = b.lshr(laneId, b.i32_val(2));
    Value tid4 = b.and_(laneId, b.i32_val(3));
    Value gidRot = b.or_(b.lshr(gid, b.i32_val(1)),
                         b.shl(b.and_(gid, b.i32_val(1)), b.i32_val(2)));
    rotLane = b.or_(b.shl(gidRot, b.i32_val(2)), tid4);
  }

  std::pair<Value, Value> apply(Location loc, RewriterBase &rewriter,
                                TritonLLVMOpBuilder &b, Value aEven,
                                Value aOdd) const {
    Value send = b.select(half, aEven, aOdd);
    Value recv = shuffleXor(loc, rewriter, send, 16);
    Value c0 = b.select(half, recv, aEven);
    Value c1 = b.select(half, aOdd, recv);
    Value u0 = shuffleIdx(loc, rewriter, c0, rotLane);
    Value u1 = shuffleIdx(loc, rewriter, c1, rotLane);
    return {u0, u1};
  }
};

// Lower transposed 8-bit shared -> PPUMmaV2Tile dot_op<kWidth=4> loads for
// PPU0015 (MMA v2), PPU0017 (MMA v3), and PPU0017Wgmma (WGMMA v4) via:
//   1. ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 (loading a 16(nonK)
//      x 32(K) 8-bit tile as four 8x8 b16 transposed submatrices with
//      lane-permuted K rows {1, 4, 8, 2, 16})
//   2. ppu.prmt.b32 (0x6420 / 0x7531) to unpack 16-bit pairs into contiguous
//      4-byte K chunks for nonK = 2*gid and 2*gid+1
//   3. Unless `skipUnpermute` is set (hoisted out of a K-loop), 3 warp shuffles
//      per (even, odd) register pair to route nonK from (2*gid, 2*gid+1) to
//      PPUMmaV2Tile's exact (gid, gid+8) lane layout.
LogicalResult lowerPPUTransposed8BitLdMatrix(
    Location loc, RankedTensorType tensorTy, Value memDescVal,
    MemDescType memDescType, SharedMemoryObject smemObj, Value &src,
    Type llvmElemTy, ConversionPatternRewriter &rewriter,
    const ppu::TargetInfo &targetInfo, const LLVMTypeConverter *typeConverter,
    bool skipUnpermute = false) {
  if (!targetInfo.supportLdMatrix() || targetInfo.getComputeCapability() < 89 ||
      targetInfo.supportLdStMatrixB8() ||
      triton::gpu::lookupThreadsPerWarp(rewriter) != 32)
    return failure();

  if (isa<PaddedSharedEncodingAttr, PPUAIUSharedEncodingAttr>(
          memDescType.getEncoding()))
    return failure();

  if (tensorTy.getRank() != 2)
    return failure();

  auto dotEnc = dyn_cast<DotOperandEncodingAttr>(tensorTy.getEncoding());
  if (!dotEnc || dotEnc.getKWidth() != 4 ||
      (dotEnc.getOpIdx() != 0 && dotEnc.getOpIdx() != 1))
    return failure();

  Type elemTy = tensorTy.getElementType();
  if (!elemTy.isIntOrFloat() || elemTy.getIntOrFloatBitWidth() != 8)
    return failure();

  auto mmaEncoding = dyn_cast<PPUMmaEncodingAttr>(dotEnc.getParent());
  if (!mmaEncoding ||
      !(mmaEncoding.isPPU0015() || mmaEncoding.isPPU0017() ||
        mmaEncoding.isPPU0017Wgmma()))
    return failure();

  // PPU0017 WGMMA only accepts operand A in dot_op registers; operand B lives
  // in shared memory.
  if (mmaEncoding.isPPU0017Wgmma() && dotEnc.getOpIdx() != 0)
    return failure();

  // PPU0017 N8 MMA operand B uses a [32, 8] tile without the (nonK: 8) inner
  // register basis; skip it here.
  bool useN8MMA = mmaEncoding.isPPU0017() &&
                  mmaEncoding.getInstrShape().size() >= 2 &&
                  mmaEncoding.getInstrShape().back() == 8;
  if (useN8MMA && dotEnc.getOpIdx() == 1)
    return failure();

  llvm::SmallDenseSet<Value> visitedMemDescs;
  if (!isProvenAlignedMemDescBase(memDescVal, /*requiredAlign=*/16,
                                  visitedMemDescs))
    return failure();

  const int kDim = dotEnc.getOpIdx() == 0 ? 1 : 0;
  const int nonKDim = 1 - kDim;
  auto shape = tensorTy.getShape();
  if (shape[kDim] < 32 || shape[nonKDim] < 16)
    return failure();

  auto *ctx = tensorTy.getContext();
  auto S = [ctx](StringRef v) { return StringAttr::get(ctx, v); };
  auto kReg = S("register");
  auto kLane = S("lane");
  auto kWarp = S("warp");
  auto kBlock = S("block");
  auto kOffset = S("offset");

  LinearLayout regL = toLinearLayout(tensorTy);
  if (regL.hasInDim(kBlock) && regL.getInDimSize(kBlock) > 1)
    return failure();

  LinearLayout sharedLayout = toLinearLayout(memDescType);
  if (sharedLayout.hasInDim(kBlock) && sharedLayout.getInDimSize(kBlock) > 1)
    return failure();

  auto removeBroadcast = actionRemoveBroadcastedRegs(regL);
  LinearLayout uniqueRegL = removeBroadcast.apply(regL);

  const auto &regBases = uniqueRegL.getBases().lookup(kReg);
  const auto &laneBases = uniqueRegL.getBases().lookup(kLane);
  const auto &warpBases = uniqueRegL.getBases().lookup(kWarp);
  if (regBases.size() < 4 || laneBases.size() != 5)
    return failure();

  auto isBasis = [](ArrayRef<int32_t> b, int d0, int v0, int d1, int v1) {
    return b.size() == 2 && b[d0] == v0 && b[d1] == v1;
  };
  // Verify exact PPUMmaV2Tile 16(nonK) x 32(K) inner bases.
  if (!isBasis(regBases[0], kDim, 1, nonKDim, 0) ||
      !isBasis(regBases[1], kDim, 2, nonKDim, 0) ||
      !isBasis(regBases[2], kDim, 0, nonKDim, 8) ||
      !isBasis(regBases[3], kDim, 16, nonKDim, 0))
    return failure();
  if (!isBasis(laneBases[0], kDim, 4, nonKDim, 0) ||
      !isBasis(laneBases[1], kDim, 8, nonKDim, 0) ||
      !isBasis(laneBases[2], kDim, 0, nonKDim, 1) ||
      !isBasis(laneBases[3], kDim, 0, nonKDim, 2) ||
      !isBasis(laneBases[4], kDim, 0, nonKDim, 4))
    return failure();

  // Outer register and warp tile origins must align to 16(nonK) x 32(K).
  for (size_t i = 4; i < regBases.size(); ++i) {
    if ((regBases[i][nonKDim] & 15) != 0 || (regBases[i][kDim] & 31) != 0)
      return failure();
  }
  for (const auto &wb : warpBases) {
    if ((wb[nonKDim] & 15) != 0 || (wb[kDim] & 31) != 0)
      return failure();
  }

  auto makeVec = [&](int kVal, int nonKVal) {
    std::vector<int32_t> v(2, 0);
    v[kDim] = kVal;
    v[nonKDim] = nonKVal;
    return v;
  };

  // Build the SMEM address layout for m8n8.x4.trans.shared.b16:
  //   - reg[0..3]: 16 contiguous bytes along nonKDim (one 8-element b16 row)
  //   - lane[0..4]: K rows {1, 4, 8, 2, 16} so prmt(r0, r1) / prmt(r2, r3)
  //     yields contiguous 4-byte K chunks for each tid4 = lane % 4.
  //   - reg[4..] and warp: copied directly from uniqueRegL.
  std::vector<std::vector<int32_t>> addrRegBases;
  addrRegBases.reserve(regBases.size());
  addrRegBases.push_back(makeVec(0, 1));
  addrRegBases.push_back(makeVec(0, 2));
  addrRegBases.push_back(makeVec(0, 4));
  addrRegBases.push_back(makeVec(0, 8));
  for (size_t i = 4; i < regBases.size(); ++i)
    addrRegBases.push_back(regBases[i]);

  std::vector<std::vector<int32_t>> addrLaneBases = {
      makeVec(1, 0), makeVec(4, 0), makeVec(8, 0), makeVec(2, 0),
      makeVec(16, 0)};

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
      return failure();
    regToShared = *maybeSub;
  }

  // Verify the shared layout actually stores 16 contiguous bytes along nonKDim
  // and keeps all lane/warp/tile/subview base addresses 16-byte aligned.
  if (regToShared.getNumOutDims() != 1 ||
      *regToShared.getOutDimNames().begin() != kOffset)
    return failure();
  const auto &r2sReg = regToShared.getBases().lookup(kReg);
  if (r2sReg.size() < 4 || r2sReg[0][0] != 1 || r2sReg[1][0] != 2 ||
      r2sReg[2][0] != 4 || r2sReg[3][0] != 8)
    return failure();
  for (size_t i = 4; i < r2sReg.size(); ++i) {
    if ((r2sReg[i][0] & 15) != 0)
      return failure();
  }
  for (const auto &lb : regToShared.getBases().lookup(kLane)) {
    if ((lb[0] & 15) != 0)
      return failure();
  }
  for (const auto &wb : regToShared.getBases().lookup(kWarp)) {
    if ((wb[0] & 15) != 0)
      return failure();
  }
  uint64_t maskSpanAffineOffset = smemObj.getMaskSpanOffsets(memDescType);
  if ((maskSpanAffineOffset & 15) != 0)
    return failure();

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto smemPtrTy = ptr_ty(ctx, 3);
  Value smemBase = smemObj.getBase();
  Value affineOffset = smemObj.getShmemOffset(loc, rewriter, memDescType);

  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  Value regBase = applyLinearLayout(loc, rewriter, regToShared,
                                    {{kReg, b.i32_val(0)},
                                     {kLane, laneId},
                                     {kWarp, warpId}})[0]
                      .second;
  regBase = b.xor_(regBase, affineOffset);

  // Precompute lane-routing values for un-permuting nonK unless hoisted.
  std::optional<NonKUnpermuteHelper> unpermuteHelper;
  if (!skipUnpermute)
    unpermuteHelper.emplace(b, laneId);
  Value maskEven = b.i32_val(0x6420);
  Value maskOdd = b.i32_val(0x7531);

  Type matTy =
      LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(4, i32_ty));
  Type vecTy = vec_ty(llvmElemTy, 4);
  const int totalUniqueRegs = uniqueRegL.getInDimSize(kReg);
  SmallVector<Value> tileMats;
  tileMats.reserve(totalUniqueRegs / 16);

  // Issue all ldmatrix instructions before convergent warp shuffles so
  // multi-tile shared-memory latency can overlap.
  for (int i = 0; i < totalUniqueRegs; i += 16) {
    int32_t tileOff =
        regToShared.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second;
    Value offset = b.xor_(regBase, b.i32_val(tileOff));
    Value vecAddr = b.gep(smemPtrTy, i8_ty, smemBase, offset,
                          LLVM::GEPNoWrapFlags::inbounds);
    auto ldmatrixOp = triton::ppugpu::PPULoadMatrixOp::create(
        rewriter, loc, matTy, vecAddr, /*trans=*/true, /*Opb8bLdmatrix=*/false);
    ldmatrixOp->setAttr("is_gte_0015", rewriter.getUnitAttr());
    tileMats.push_back(ldmatrixOp.getResult());
  }

  SmallVector<Value> srcVals;
  srcVals.reserve(totalUniqueRegs);
  for (Value res : tileMats) {
    Value r0 = b.extract_val(i32_ty, res, 0);
    Value r1 = b.extract_val(i32_ty, res, 1);
    Value r2 = b.extract_val(i32_ty, res, 2);
    Value r3 = b.extract_val(i32_ty, res, 3);

    Value a0 = permute(loc, rewriter, r0, r1, maskEven);
    Value a1 = permute(loc, rewriter, r0, r1, maskOdd);
    Value a2 = permute(loc, rewriter, r2, r3, maskEven);
    Value a3 = permute(loc, rewriter, r2, r3, maskOdd);

    auto [u0, u1] = skipUnpermute
                        ? std::make_pair(a0, a1)
                        : unpermuteHelper->apply(loc, rewriter, b, a0, a1);
    auto [u2, u3] = skipUnpermute
                        ? std::make_pair(a2, a3)
                        : unpermuteHelper->apply(loc, rewriter, b, a2, a3);

    for (Value u : {u0, u1, u2, u3}) {
      Value packed = b.bitcast(u, vecTy);
      for (int k = 0; k < 4; ++k)
        srcVals.push_back(b.extract_element(llvmElemTy, packed, b.i32_val(k)));
    }
  }

  srcVals = broadcastAs(srcVals, regL);
  src = packLLElements(loc, typeConverter, srcVals, rewriter, tensorTy);
  return success();
}

struct LocalLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp> {
public:
  LocalLoadOpConversion(const LLVMTypeConverter &converter,
                        const ppu::TargetInfo &targetInfo,
                        PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp>(converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getSrc())
      return failure();
    MemDescType memDescType = op.getSrc().getType();
    RankedTensorType dstTy = op.getType();
    Type llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getSrc(), llvmElemTy, rewriter);
    Value smemBase = smemObj.getBase();
    Attribute srcLayout = memDescType.getEncoding();

    // Try to lower to ppu.ldmatrix.swzl for AIU load
    if (auto sharedEnc = dyn_cast<PPUAIUSharedEncodingAttr>(srcLayout)) {
      Attribute dstLayout = dstTy.getEncoding();
      if (isa<DotOperandEncodingAttr>(dstLayout) &&
          isa<PPUMmaEncodingAttr>(
              cast<DotOperandEncodingAttr>(dstLayout).getParent())) {
        return lowerAIUSharedToPPUDotOperand(op, adaptor, getTypeConverter(),
                                             rewriter);
      } else {
        return lowerAIUSharedToDistributed(op, adaptor, getTypeConverter(),
                                           rewriter);
      }
    }

    bool skipUnpermute = op->hasAttr(triton::ppu_gpu::kPermutedNonKAttr);
    Value val;
    if (!skipUnpermute) {
      // Try to lower to ppu.ldmatrix
      for (bool transpose : {false, true}) {
        if (succeeded(lowerPPULdMatrix(op.getLoc(), dstTy, memDescType,
                                       transpose, val, smemObj, llvmElemTy,
                                       rewriter, targetInfo,
                                       getTypeConverter()))) {
          rewriter.replaceOp(op, val);
          return success();
        }
      }
    }

    // Try to lower transposed 8-bit dot_op loads via ldmatrix.x4.trans.b16 +
    // ppu.prmt.b32 for PPU0015 / PPU0017 / PPU0017Wgmma.
    if (succeeded(lowerPPUTransposed8BitLdMatrix(
            op.getLoc(), dstTy, op.getSrc(), memDescType, smemObj, val,
            llvmElemTy, rewriter, targetInfo, getTypeConverter(),
            skipUnpermute))) {
      rewriter.replaceOp(op, val);
      return success();
    }
    if (skipUnpermute) {
      llvm::report_fatal_error(
          "Failed to lower ppu.permuted_nonk local_load via transposed 8-bit "
          "ldmatrix");
    }

    // Try to lower to ldmatrix
    auto *typeConverter = getTypeConverter();
    llvm::SmallVector<Value> values;
    auto regLayout = toLinearLayout(dstTy);
    auto result =
        lowerLdStMatrix(op.getLoc(), regLayout, memDescType, values, smemObj,
                        rewriter, targetInfo, getTypeConverter());
    if (failed(result)) {
      return failure();
    }
    auto structTy = LLVM::LLVMStructType::getLiteral(
        op.getLoc().getContext(), SmallVector<Type>(values.size(), llvmElemTy));
    auto value =
        packLLElements(op.getLoc(), typeConverter, values, rewriter, structTy);
    rewriter.replaceOp(op, value);
    return success();
  }

  LogicalResult
  lowerAIUSharedToDistributed(triton::gpu::LocalLoadOp op,
                              triton::gpu::LocalLoadOpAdaptor adaptor,
                              const LLVMTypeConverter *typeConverter,
                              ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto srcTy = op.getSrc().getType();
    auto dstTy = op.getResult().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getSrc(),
        typeConverter->convertType(srcTy.getElementType()), rewriter);
    auto elemTy = typeConverter->convertType(dstTy.getElementType());

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto dstShape = dstTy.getShape();
    assert(dstShape.size() <= 2 &&
           "Unexpected rank of loadSharedToDistributed");
    auto dstDistributedLayout = dstTy.getEncoding();
    auto srcSharedLayout =
        cast<triton::gpu::PPUAIUSharedEncodingAttr>(srcTy.getEncoding());
    auto srcElemTy = srcTy.getElementType();
    auto dstElemTy = dstTy.getElementType();
    LDBG("loadSharedToDistributed elemTy "
         << elemTy << " srcElemTy " << srcElemTy << " dstElemTy " << dstElemTy);

    auto inOrd = llvm::to_vector(srcSharedLayout.getOrder());
    auto outOrd = triton::gpu::getOrder(dstTy);
    unsigned outVec =
        inOrd == outOrd ? triton::gpu::getContigPerThread(dstTy)[outOrd[0]] : 1;

    unsigned inVec = 128 / elemTy.getIntOrFloatBitWidth();
    unsigned minVec = std::min(outVec, inVec);
    unsigned outElems = triton::gpu::getTotalElemsPerThread(dstTy);
    SmallVector<Value> offsetVals = {
        LLVM::PPU::getStrides(smemObj, srcTy, loc, rewriter).size(),
        b.i32_val(0)};

    DenseMap<unsigned, Value> sharedPtrs;
    sharedPtrs = LLVM::PPU::getAIUSwizzledSharedPtrs(
        loc, targetInfo, outVec, dstTy, srcTy, srcSharedLayout, elemTy, smemObj,
        rewriter, offsetVals);

    assert(outElems % minVec == 0 && "Unexpected number of elements");
    unsigned numVecs = outElems / minVec;
    auto wordTy = vec_ty(elemTy, minVec);
    SmallVector<Value> outVals(outElems);
    for (unsigned i = 0; i < numVecs; ++i) {
      Value smemAddr = sharedPtrs[i * minVec];
      smemAddr = b.bitcast(smemAddr, ptr_ty(rewriter.getContext(), 3));
      auto valVec = b.load(wordTy, smemAddr);
      valVec.setAlignment(minVec * elemTy.getIntOrFloatBitWidth() / 8);
      for (unsigned v = 0; v < minVec; ++v) {
        Value currVal = b.extract_element(elemTy, valVec, b.i32_val(v));
        outVals[i * minVec + v] = currVal;
      }
    }

    Value result = packLLElements(loc, typeConverter, outVals, rewriter, dstTy);
    rewriter.replaceOp(op, result);
    return success();
  }

  LogicalResult
  lowerAIUSharedToPPUDotOperand(triton::gpu::LocalLoadOp op,
                                triton::gpu::LocalLoadOpAdaptor adaptor,
                                const LLVMTypeConverter *typeConverter,
                                ConversionPatternRewriter &rewriter) const {
    auto ctx = rewriter.getContext();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto src = op.getSrc();
    auto dstTy = cast<RankedTensorType>(op.getType());
    auto srcTy = cast<MemDescType>(op.getSrc().getType());
    auto dotEnc = cast<DotOperandEncodingAttr>(dstTy.getEncoding());
    auto mmaEncoding =
        dyn_cast<triton::gpu::PPUMmaEncodingAttr>(dotEnc.getParent());
    auto llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    auto bitwidth = llvmElemTy.getIntOrFloatBitWidth();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);
    Value res;
    if (auto sharedEnc = cast<PPUAIUSharedEncodingAttr>(srcTy.getEncoding())) {
      auto aiuLoad = sharedEnc.getAIUStrategy();
      auto instrShape = mmaEncoding.getInstrShape();
      bool isM8MMA =
          instrShape.size() >= 2 && instrShape[instrShape.size() - 2] == 8;
      if (mmaEncoding.isPPU0010() && !isM8MMA) {
        res = SharedToDotOperandPPUAIUV1::convertLayout(
            dotEnc.getOpIdx(), rewriter, loc, src, dotEnc, smemObj,
            getTypeConverter(), getThreadId(rewriter, loc), aiuLoad);
      } else if (mmaEncoding.isPPU0010() && isM8MMA) {
        res = SharedToDotOperandPPUAIUV1m8::convertLayout(
            dotEnc.getOpIdx(), rewriter, loc, src, dotEnc, smemObj,
            getTypeConverter(), getThreadId(rewriter, loc), aiuLoad);
      } else if (mmaEncoding.isPPU0015()) {
        res = SharedToDotOperandPPUAIUV2::convertLayout(
            dotEnc.getOpIdx(), rewriter, loc, src, dotEnc, smemObj,
            getTypeConverter(), getThreadId(rewriter, loc), aiuLoad);
      } else {
        assert(false && "Unsupported mma layout found");
      }
    } else if (auto sharedEnc =
                   cast<SwizzledSharedEncodingAttr>(srcTy.getEncoding())) {
      // TODO old version for compute the address
      assert(false && "Unsupported mma layout found");
    }

    auto elemsI32 = unpackLLElements(loc, res, rewriter);
    // Unpack i32 values to the original type
    SmallVector<Value> elems;
    auto numElemsPerVec = 32 / bitwidth;
    auto vecTy = vec_ty(llvmElemTy, numElemsPerVec);
    for (int v = 0; v < static_cast<int>(elemsI32.size()); ++v) {
      auto vec = b.bitcast(elemsI32[v], vecTy);
      for (int i = 0; i < numElemsPerVec; ++i)
        elems.push_back(b.extract_element(llvmElemTy, vec, b.i32_val(i)));
    }

    auto structTy = LLVM::LLVMStructType::getLiteral(
        ctx, SmallVector<Type>(elems.size(), llvmElemTy));
    auto ret = packLLElements(loc, typeConverter, elems, rewriter, structTy);
    rewriter.replaceOp(op, ret);
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;
};

// Lower orthogonal 8-bit register -> shared-memory stores via zero-scratch,
// zero-barrier warp-local butterfly transposes and aligned i32/i16 stores.
// Swaps lane bits mapping to byte offsets 1 (and 2) with register bits chosen
// to maximize 32-bank GF(2) rank across all swizzle widths (0/32/64/128).
LogicalResult lowerPPUVectorized8BitStore(
    Location loc, RankedTensorType regTy, Value memDescVal,
    MemDescType memDescType, ArrayRef<Value> inVals, SharedMemoryObject smemObj,
    ConversionPatternRewriter &rewriter) {
  Type elemTy = regTy.getElementType();
  Attribute enc = memDescType.getEncoding();
  if (triton::gpu::lookupThreadsPerWarp(rewriter) != 32 ||
      regTy.getRank() != 2 || memDescType.getRank() != 2 ||
      !elemTy.isIntOrFloat() || elemTy.getIntOrFloatBitWidth() != 8 ||
      !isa<SharedEncodingTrait>(enc) ||
      isa<PaddedSharedEncodingAttr, PPUAIUSharedEncodingAttr>(enc))
    return failure();
  if (auto nvmma = dyn_cast<NVMMASharedEncodingAttr>(enc))
    if (nvmma.getFp4Padded())
      return failure();

  auto *ctx = regTy.getContext();
  auto S = [ctx](StringRef v) { return StringAttr::get(ctx, v); };
  auto kReg = S("register"), kLane = S("lane"), kWarp = S("warp");
  auto kBlock = S("block"), kOffset = S("offset");

  LinearLayout regLayout = toLinearLayout(regTy);
  LinearLayout sharedLayout = toLinearLayout(memDescType);
  if ((regLayout.hasInDim(kBlock) && regLayout.getInDimSize(kBlock) > 1) ||
      (sharedLayout.hasInDim(kBlock) &&
       sharedLayout.getInDimSize(kBlock) > 1) ||
      !sharedLayout.isInvertible())
    return failure();

  LinearLayout cvt = regLayout.invertAndCompose(sharedLayout);
  if (!cvt.isTrivialOver({kBlock}))
    return failure();
  cvt = cvt.sublayout({kReg, kLane, kWarp}, {kOffset});
  if (cvt.getNumOutDims() != 1 || *cvt.getOutDimNames().begin() != kOffset)
    return failure();

  if (static_cast<int32_t>(inVals.size()) != cvt.getInDimSize(kReg))
    return failure();
  SmallVector<Value> vals(inVals.begin(), inVals.end());
  if (auto rmBcast = actionRemoveBroadcastedRegs(cvt); !rmBcast.isIdentity()) {
    cvt = rmBcast.apply(cvt);
    vals = rmBcast.apply(vals);
  }
  const auto &regBases = cvt.getBases().lookup(kReg);
  const auto &laneBases = cvt.getBases().lookup(kLane);
  const auto &warpBases = cvt.getBases().lookup(kWarp);
  const int numRegBits = static_cast<int>(regBases.size());
  if (static_cast<int32_t>(vals.size()) != cvt.getInDimSize(kReg) ||
      laneBases.size() != 5 || numRegBits < 1)
    return failure();

  int lBit1 = -1, lBit2 = -1;
  for (int i = 0; i < 5; ++i) {
    if (laneBases[i][0] == 1) {
      if (lBit1 != -1)
        return failure();
      lBit1 = i;
    } else if (laneBases[i][0] == 2) {
      if (lBit2 != -1)
        return failure();
      lBit2 = i;
    }
  }
  if (lBit1 < 0)
    return failure();

  uint64_t maskSpanAffineOffset = smemObj.getMaskSpanOffsets(memDescType);
  auto canUseVec = [&](uint32_t v) -> bool {
    const uint32_t mask = v - 1;
    const int skipB = v == 4 ? lBit2 : -1;
    auto unaligned = [mask](const auto &b) { return (b[0] & mask) != 0; };
    if ((v == 4 && (lBit2 < 0 || numRegBits < 2)) ||
        (maskSpanAffineOffset & mask) != 0 ||
        llvm::any_of(regBases, unaligned) || llvm::any_of(warpBases, unaligned))
      return false;
    for (int i = 0; i < 5; ++i)
      if (i != lBit1 && i != skipB && (laneBases[i][0] & mask) != 0)
        return false;
    llvm::SmallDenseSet<Value> visited;
    return isProvenAlignedMemDescBase(memDescVal, v, visited);
  };
  const int vec = canUseVec(4) ? 4 : (canUseVec(2) ? 2 : 0);
  if (vec == 0)
    return failure();

  // Choose register bit(s) maximizing GF(2) rank of 32-bank index (off>>2)&31.
  auto evalRank = [&](int i, int j) -> int {
    int basis[5] = {}, rank = 0;
    for (int k = 0; k < 5; ++k) {
      int32_t off = (k == lBit1)             ? regBases[i][0]
                    : (k == lBit2 && j >= 0) ? regBases[j][0]
                                             : laneBases[k][0];
      for (int x = (off >> 2) & 0x1f, bit = 4; bit >= 0 && x; --bit) {
        if (!(x & (1 << bit)))
          continue;
        if (!basis[bit]) {
          basis[bit] = x;
          ++rank;
          break;
        }
        x ^= basis[bit];
      }
    }
    return rank;
  };
  int rA = 0, rB = -1, bestRank = -1;
  for (int i = 0; i < numRegBits; ++i)
    for (int j = vec == 4 ? i + 1 : -1; j < (vec == 4 ? numRegBits : 0); ++j)
      if (int rank = evalRank(i, j); rank > bestRank)
        bestRank = rank, rA = i, rB = j;

  std::vector<std::vector<int32_t>> addrLaneBases = laneBases;
  addrLaneBases[lBit1] = regBases[rA];
  if (vec == 4)
    addrLaneBases[lBit2] = regBases[rB];

  LinearLayout addrLayout({{kLane, addrLaneBases}, {kWarp, warpBases}},
                          cvt.getOutDims(), /*requireSurjective=*/false);
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto smemPtrTy = ptr_ty(ctx, 3);
  Value smemBase = smemObj.getBase();
  Value affineOffset = smemObj.getShmemOffset(loc, rewriter, memDescType);
  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  Value regBase = b.xor_(
      applyLinearLayout(loc, rewriter, addrLayout,
                        {{kLane, laneId}, {kWarp, warpId}})[0]
          .second,
      affineOffset);

  uint64_t dynamicMask = maskSpanAffineOffset;
  for (const auto &v : addrLaneBases)
    dynamicMask |= static_cast<uint64_t>(v[0]);
  for (const auto &v : warpBases)
    dynamicMask |= static_cast<uint64_t>(v[0]);

  SmallVector<int> remBits;
  for (int k = 0; k < numRegBits; ++k)
    if (k != rA && k != rB)
      remBits.push_back(k);
  const int numGroups = 1 << remBits.size();

  auto getGroupInfo = [&](int g) -> std::pair<int, Value> {
    int baseRegIdx = 0;
    int32_t tileOff = 0;
    for (auto [bit, rk] : llvm::enumerate(remBits))
      if ((g >> bit) & 1)
        baseRegIdx |= (1 << rk), tileOff ^= regBases[rk][0];
    Value off = regBase;
    if (tileOff != 0)
      off = (static_cast<uint64_t>(tileOff) & dynamicMask) == 0
                ? Value(b.add(regBase, b.i32_val(tileOff)))
                : Value(b.xor_(regBase, b.i32_val(tileOff)));
    return {baseRegIdx, b.gep(smemPtrTy, i8_ty, smemBase, off,
                              LLVM::GEPNoWrapFlags::inbounds)};
  };

  Type vec4I8Ty = vec_ty(i8_ty, 4);
  auto pack4 = [&](std::array<Value, 4> bytes) -> Value {
    Value v = b.undef(vec4I8Ty);
    for (auto [i, byte] : llvm::enumerate(bytes)) {
      Value b8 = byte.getType() == i8_ty ? byte : b.bitcast(byte, i8_ty);
      v = b.insert_element(vec4I8Ty, v, b8, b.i32_val(i));
    }
    return b.bitcast(v, i32_ty);
  };
  auto selImm = [&](Value p, int32_t t, int32_t f) -> Value {
    return b.select(p, b.i32_val(t), b.i32_val(f));
  };
  auto prmt = [&](Value x, Value y, Value s) {
    return permute(loc, rewriter, x, y, s);
  };
  auto shfl = [&](Value x, int m) { return shuffleXor(loc, rewriter, x, m); };

  const int maskA = 1 << lBit1, bitA = 1 << rA;
  Value pA = b.icmp_ne(b.and_(laneId, b.i32_val(maskA)), b.i32_val(0));

  if (vec == 4) {
    const int maskB = 1 << lBit2, bitB = 1 << rB;
    Value pB = b.icmp_ne(b.and_(laneId, b.i32_val(maskB)), b.i32_val(0));
    auto packQuad = [&](int r) {
      return pack4(
          {vals[r], vals[r | bitA], vals[r | bitB], vals[r | bitA | bitB]});
    };
    if (numGroups >= 2) {
      // Ship-paired 4-byte transpose: 2 shfl.sync.bfly + 6 prmt.b32 per 8B.
      Value selShipA = selImm(pA, 0x6420, 0x7531);
      Value selUnpA0 = selImm(pA, 0x3514, 0x5240);
      Value selUnpA1 = selImm(pA, 0x3716, 0x7260);
      Value selShipB = selImm(pB, 0x5410, 0x7632);
      Value selUnpB0 = selImm(pB, 0x3254, 0x5410);
      Value selUnpB1 = selImm(pB, 0x3276, 0x7610);
      for (int g = 0; g < numGroups; g += 2) {
        auto [r0, ptr0] = getGroupInfo(g);
        auto [r1, ptr1] = getGroupInfo(g + 1);
        Value v0 = packQuad(r0), v1 = packQuad(r1);
        Value recvA = shfl(prmt(v0, v1, selShipA), maskA);
        Value w0 = prmt(v0, recvA, selUnpA0), w1 = prmt(v1, recvA, selUnpA1);
        Value recvB = shfl(prmt(w0, w1, selShipB), maskB);
        b.store(prmt(w0, recvB, selUnpB0), ptr0, /*alignment=*/4);
        b.store(prmt(w1, recvB, selUnpB1), ptr1, /*alignment=*/4);
      }
    } else {
      auto [r0, ptr0] = getGroupInfo(0);
      Value v0 = packQuad(r0);
      Value w = prmt(v0, shfl(v0, maskA), selImm(pA, 0x3715, 0x6240));
      b.store(prmt(w, shfl(w, maskB), selImm(pB, 0x3276, 0x5410)), ptr0,
              /*alignment=*/4);
    }
    return success();
  }

  // vec == 2: 2-byte aligned stores (i16, align 2).
  Value selA = selImm(pA, 0x3715, 0x6240);
  Value zero8 = numGroups == 1 ? b.i8_val(0) : Value();
  for (int g = 0; g < numGroups; g += 2) {
    bool hasSecond = (g + 1) < numGroups;
    auto [r0, ptr0] = getGroupInfo(g);
    auto [r1, ptr1] =
        hasSecond ? getGroupInfo(g + 1) : std::pair<int, Value>{0, Value()};
    Value v = pack4({vals[r0], vals[r0 | bitA], hasSecond ? vals[r1] : zero8,
                     hasSecond ? vals[r1 | bitA] : zero8});
    Value w = prmt(v, shfl(v, maskA), selA);
    b.store(b.trunc(i16_ty, w), ptr0, /*alignment=*/2);
    if (hasSecond)
      b.store(b.trunc(i16_ty, b.lshr(w, b.i32_val(16))), ptr1,
              /*alignment=*/2);
  }
  return success();
}

LogicalResult lowerPPUSharedStore(Location loc, RankedTensorType regTy,
                                  Value memDescVal, MemDescType memDescType,
                                  Value llvmSrc, SharedMemoryObject smemObj,
                                  ConversionPatternRewriter &rewriter,
                                  const ppu::TargetInfo &targetInfo,
                                  const LLVMTypeConverter *typeConverter) {
  auto values = unpackLLElements(loc, llvmSrc, rewriter);
  Type elemTy = regTy.getElementType();
  if (elemTy.isIntOrFloat() && elemTy.getIntOrFloatBitWidth() == 8 &&
      !targetInfo.supportLdStMatrixB8() &&
      succeeded(lowerPPUVectorized8BitStore(loc, regTy, memDescVal, memDescType,
                                            values, smemObj, rewriter))) {
    return success();
  }
  return lowerLdStMatrix(loc, toLinearLayout(regTy), memDescType, values,
                         smemObj, rewriter, targetInfo, typeConverter);
}

struct LocalAllocOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalAllocOp> {
  LocalAllocOpConversion(const LLVMTypeConverter &converter,
                         const ppu::TargetInfo &targetInfo,
                         PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalAllocOp>(converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalAllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getSrc() || !op.isSharedMemoryAlloc())
      return failure();
    MemDescType memDescType = op.getType();
    RankedTensorType regTy = op.getSrc().getType();
    Type llvmElemTy = typeConverter->convertType(regTy.getElementType());
    Value smemBase =
        LLVM::getSharedMemoryBase(op.getLoc(), rewriter, targetInfo, op);
    auto smemObj = SharedMemoryObject(
        smemBase, llvmElemTy, memDescType.getRank(), op.getLoc(), rewriter);
    if (failed(lowerPPUSharedStore(op.getLoc(), regTy, op.getResult(),
                                   memDescType, adaptor.getSrc(), smemObj,
                                   rewriter, targetInfo, getTypeConverter())))
      return failure();
    rewriter.replaceOp(
        op, getStructFromSharedMemoryObject(op.getLoc(), smemObj, rewriter));
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;
};

struct LocalStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalStoreOp> {
  LocalStoreOpConversion(const LLVMTypeConverter &converter,
                         const ppu::TargetInfo &targetInfo,
                         PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalStoreOp>(converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemDescType memDescType = op.getDst().getType();
    RankedTensorType srcTy = op.getSrc().getType();
    Type llvmElemTy = typeConverter->convertType(srcTy.getElementType());
    SharedMemoryObject smemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getDst(), llvmElemTy, rewriter);
    if (failed(lowerPPUSharedStore(op.getLoc(), srcTy, op.getDst(), memDescType,
                                   adaptor.getSrc(), smemObj, rewriter,
                                   targetInfo, getTypeConverter())))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;
};
struct UnpermuteMmaRowsOpConversion
    : public ConvertOpToLLVMPattern<triton::ppu_gpu::UnpermuteMmaRowsOp> {
public:
  using ConvertOpToLLVMPattern<
      triton::ppu_gpu::UnpermuteMmaRowsOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::ppu_gpu::UnpermuteMmaRowsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    RankedTensorType tensorTy = op.getType();
    if (tensorTy.getRank() != 2 ||
        triton::gpu::lookupThreadsPerWarp(rewriter) != 32)
      return failure();
    Type elemTy = tensorTy.getElementType();
    if (!elemTy.isIntOrFloat())
      return failure();
    unsigned elemBits = elemTy.getIntOrFloatBitWidth();
    if (elemBits != 16 && elemBits != 32)
      return failure();

    auto *ctx = tensorTy.getContext();
    auto S = [ctx](StringRef v) { return StringAttr::get(ctx, v); };
    auto kReg = S("register");
    auto kLane = S("lane");
    auto kBlock = S("block");

    LinearLayout regL = toLinearLayout(tensorTy);
    if (regL.hasInDim(kBlock) && regL.getInDimSize(kBlock) > 1)
      return failure();

    auto removeBroadcast = actionRemoveBroadcastedRegs(regL);
    LinearLayout uniqueRegL = removeBroadcast.apply(regL);

    const auto &regBases = uniqueRegL.getBases().lookup(kReg);
    const auto &laneBases = uniqueRegL.getBases().lookup(kLane);
    if (laneBases.size() != 5)
      return failure();
    auto isBasis = [](ArrayRef<int32_t> b, int mVal, int nVal) {
      return b.size() == 2 && b[0] == mVal && b[1] == nVal;
    };
    if (!isBasis(laneBases[2], 1, 0) || !isBasis(laneBases[3], 2, 0) ||
        !isBasis(laneBases[4], 4, 0))
      return failure();

    int m8RegBit = -1;
    for (size_t i = 0; i < regBases.size(); ++i) {
      if (isBasis(regBases[i], 8, 0)) {
        if (m8RegBit != -1)
          return failure();
        m8RegBit = static_cast<int>(i);
      }
    }
    if (m8RegBit == -1)
      return failure();

    Type llvmElemTy = typeConverter->convertType(elemTy);
    SmallVector<Value> vals = unpackLLElements(loc, adaptor.getSrc(), rewriter);
    vals = removeBroadcast.apply(vals);

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value laneId = getLaneAndWarpId(rewriter, loc).first;
    NonKUnpermuteHelper unpermuteHelper(b, laneId);

    SmallVector<Value> outVals(vals.size());
    const size_t stride = size_t(1) << m8RegBit;
    const bool packTwo16Bit =
        elemBits == 16 && m8RegBit >= 1 && isBasis(regBases[0], 0, 1);

    if (packTwo16Bit) {
      Type vec2Ty = vec_ty(llvmElemTy, 2);
      auto pack2 = [&](Value lo, Value hi) -> Value {
        Value v = b.undef(vec2Ty);
        v = b.insert_element(vec2Ty, v, lo, b.i32_val(0));
        v = b.insert_element(vec2Ty, v, hi, b.i32_val(1));
        return b.bitcast(v, i32_ty);
      };
      auto unpack2 = [&](Value packed) -> std::pair<Value, Value> {
        Value v = b.bitcast(packed, vec2Ty);
        return {b.extract_element(llvmElemTy, v, b.i32_val(0)),
                b.extract_element(llvmElemTy, v, b.i32_val(1))};
      };
      for (size_t r = 0; r < vals.size(); ++r) {
        if ((r & stride) != 0 || (r & 1) != 0)
          continue;
        size_t rOdd = r | stride;
        Value evenPack = pack2(vals[r], vals[r | 1]);
        Value oddPack = pack2(vals[rOdd], vals[rOdd | 1]);
        auto [u0, u1] =
            unpermuteHelper.apply(loc, rewriter, b, evenPack, oddPack);
        std::tie(outVals[r], outVals[r | 1]) = unpack2(u0);
        std::tie(outVals[rOdd], outVals[rOdd | 1]) = unpack2(u1);
      }
    } else {
      auto toI32 = [&](Value v) -> Value {
        if (elemBits == 32)
          return v.getType() == i32_ty ? v : b.bitcast(v, i32_ty);
        Value v16 = v.getType() == i16_ty ? v : b.bitcast(v, i16_ty);
        return b.zext(i32_ty, v16);
      };
      auto fromI32 = [&](Value v) -> Value {
        if (elemBits == 32)
          return llvmElemTy == i32_ty ? v : b.bitcast(v, llvmElemTy);
        Value v16 = b.trunc(i16_ty, v);
        return llvmElemTy == i16_ty ? v16 : b.bitcast(v16, llvmElemTy);
      };
      for (size_t r = 0; r < vals.size(); ++r) {
        if ((r & stride) != 0)
          continue;
        size_t rOdd = r | stride;
        auto [u0, u1] = unpermuteHelper.apply(loc, rewriter, b, toI32(vals[r]),
                                              toI32(vals[rOdd]));
        outVals[r] = fromI32(u0);
        outVals[rOdd] = fromI32(u1);
      }
    }

    outVals = broadcastAs(outVals, regL);
    Value packed =
        packLLElements(loc, getTypeConverter(), outVals, rewriter, tensorTy);
    rewriter.replaceOp(op, packed);
    return success();
  }
};
} // namespace

void mlir::triton::ppu::populateMemoryOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    RewritePatternSet &patterns, PatternBenefit benefit) {
  // Backend optimized memory ops get higher benefit
  patterns.add<LocalAllocOpConversion>(typeConverter, targetInfo,
                                       benefit.getBenefit() + 1);
  patterns.add<LocalStoreOpConversion>(typeConverter, targetInfo,
                                       benefit.getBenefit() + 1);
  patterns.add<LocalLoadOpConversion>(typeConverter, targetInfo,
                                      benefit.getBenefit() + 1);
  patterns.add<UnpermuteMmaRowsOpConversion>(typeConverter,
                                             benefit.getBenefit() + 1);
  mlir::triton::populateMemoryOpToLLVMPatterns(typeConverter, targetInfo,
                                               patterns, benefit);
}
