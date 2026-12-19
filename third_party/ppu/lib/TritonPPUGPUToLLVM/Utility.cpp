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

#include "Utility.h"
#include "Dialect/PPUGPU/IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace LLVM {
namespace PPU {
using namespace mlir::triton;

static Value shuffleCommonImpl(Location loc, RewriterBase &rewriter, Value val,
                               Value i, NVVM::ShflKind mode, Value clamp) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned bits = val.getType().getIntOrFloatBitWidth();

  if (bits == 64) {
    Type vecTy = vec_ty(f32_ty, 2);
    Value vec = b.bitcast(val, vecTy);
    Value val0 = b.extract_element(f32_ty, vec, b.i32_val(0));
    Value val1 = b.extract_element(f32_ty, vec, b.i32_val(1));
    val0 = shuffleCommonImpl(loc, rewriter, val0, i, mode, clamp);
    val1 = shuffleCommonImpl(loc, rewriter, val1, i, mode, clamp);
    vec = b.undef(vecTy);
    vec = b.insert_element(vecTy, vec, val0, b.i32_val(0));
    vec = b.insert_element(vecTy, vec, val1, b.i32_val(1));
    return b.bitcast(vec, val.getType());
  }
  Type type = val.getType();
  if (type != i32_ty) {
    val = b.bitcast(val, int_ty(bits));
    if (bits < 32)
      val = b.zext(i32_ty, val);
  }
  Value mask = b.i32_val(0xFFFFFFFF);
  Value result = NVVM::ShflOp::create(rewriter, loc, i32_ty, mask, val, i,
                                      clamp, mode, UnitAttr());
  if (type != i32_ty) {
    if (bits < 32)
      result = b.trunc(int_ty(bits), result);
    result = b.bitcast(result, type);
  }
  return result;
}

static Value shuffleCommon(Location loc, RewriterBase &rewriter, Value val,
                           Value i, NVVM::ShflKind mode, Value clamp) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // To shuffle pointers, convert them to i64.
  Type valTy = val.getType();
  if (isa<LLVM::LLVMPointerType>(valTy))
    val = b.ptrtoint(i64_ty, val);
  Value result = shuffleCommonImpl(loc, rewriter, val, i, mode, clamp);
  if (isa<LLVM::LLVMPointerType>(valTy))
    result = b.inttoptr(valTy, result);
  return result;
}

Value shuffleXor(Location loc, RewriterBase &rewriter, Value val, int i) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleCommon(loc, rewriter, val, b.i32_val(i), NVVM::ShflKind::bfly,
                       b.i32_val(0x1f));
}

Value shuffleUp(Location loc, RewriterBase &rewriter, Value val, int i) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleCommon(loc, rewriter, val, b.i32_val(i), NVVM::ShflKind::up,
                       b.i32_val(0x0));
}

Value shuffleIdx(Location loc, RewriterBase &rewriter, Value val, int i) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleIdx(loc, rewriter, val, b.i32_val(i));
}

Value shuffleIdx(Location loc, RewriterBase &rewriter, Value val, Value i) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleCommon(loc, rewriter, val, i, NVVM::ShflKind::idx,
                       b.i32_val(0x1f));
}

Value llGetPid(Location loc, RewriterBase &rewriter, ModuleOp moduleOp,
               ProgramIDDim axis) {
  assert(moduleOp);

  // It is not easy to get the compute capability here, so we use numCTAs to
  // decide the semantic of GetProgramIdOp. If numCTAs = 1, then
  // GetProgramIdOp is converted to "%ctaid", otherwise it is converted to
  // "%clusterid".
  int numCTAs = triton::gpu::TritonGPUDialect::getNumCTAs(moduleOp);

  if (numCTAs == 1) {
    switch (axis) {
    case ProgramIDDim::X:
      return NVVM::BlockIdXOp::create(rewriter, loc, i32_ty);
    case ProgramIDDim::Y:
      return NVVM::BlockIdYOp::create(rewriter, loc, i32_ty);
    case ProgramIDDim::Z:
      return NVVM::BlockIdZOp::create(rewriter, loc, i32_ty);
    }
  } else {
    switch (axis) {
    case ProgramIDDim::X:
      return NVVM::ClusterIdXOp::create(rewriter, loc, i32_ty);
    case ProgramIDDim::Y:
      return NVVM::ClusterIdYOp::create(rewriter, loc, i32_ty);
    case ProgramIDDim::Z:
      return NVVM::ClusterIdZOp::create(rewriter, loc, i32_ty);
    }
  }
  llvm_unreachable("invalid axis");
}

Value permute(Location loc, RewriterBase &rewriter, Value a, Value b,
              Value selector) {
  mlir::triton::ppu::TIXBuilder builder;
  auto &prmt = *builder.create("ppu.prmt.b32");
  auto res = builder.newOperand("=r");
  auto opA = builder.newOperand(a, "r");
  auto opB = builder.newOperand(b, "r");
  auto opSelector = builder.newOperand(selector, "r");
  prmt(res, opA, opB, opSelector);
  return builder.launch(rewriter, loc, i32_ty, false);
}

/// Create a predicate with just single active thread.
Value createElectPredicate(Location loc, RewriterBase &rewriter) {
  return NVVM::ElectSyncOp::create(rewriter, loc, i1_ty,
                                   /*membermask=*/Value());
}

void createSyncWarp(Location loc, OpBuilder &rewriter) {
  TritonLLVMOpBuilder b(loc, rewriter);
  NVVM::SyncWarpOp::create(rewriter, loc, b.i32_val(0xffffffff));
}

Value createElectPredicateWarp0(Location loc, RewriterBase &rewriter) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value warpId = getLaneAndWarpId(rewriter, loc).second;
  Value warp0 = b.icmp_eq(warpId, b.i32_val(0));
  return b.and_(warp0, createElectPredicate(loc, rewriter));
}

LogicalResult lowerLdStMatrix(
    Location loc, LinearLayout cvt, bool transpose,
    SmallVector<Value> &vals, // Input for stmatrix, output for ldmatrix
    Value smemBase, Value affineOffset, uint64_t maskSpanAffineOffset,
    Type llvmElemTy, ConversionPatternRewriter &rewriter,
    const ::triton::ppu::TargetInfo &targetInfo, bool nativePPU) {
  // Lower load via ldmatrix, store via stmatrix

  bool isStore = !vals.empty();
  if (nativePPU && (isStore || targetInfo.getComputeCapability() != 89))
    return failure();
  if (isStore && !targetInfo.supportStMatrix())
    return failure();
  if (!isStore && !targetInfo.supportLdMatrix())
    return failure();

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto *ctx = rewriter.getContext();

  auto S = [ctx](StringRef v) { return StringAttr::get(ctx, v); };
  auto kReg = S("register");
  auto kLane = S("lane");
  auto kWarp = S("warp");
  auto kBlock = S("block");
  auto kOffset = S("offset");
  auto kAddr = S("addr");
  auto smemPtrTy = ptr_ty(ctx, 3);
  auto bitwidth = getIntOrFloatOrPtrBitWidth(llvmElemTy);
  // In the contiguous case we can pack elements <= 32 bits
  // In the transpose case we just have the b8 and b16 cases
  if ((!transpose && bitwidth > 32) ||
      (transpose && !(bitwidth == 16 ||
                      (bitwidth == 8 && targetInfo.supportLdStMatrixB8()))))
    return failure();
  // Inter block stmatrix is not supported
  if (cvt.hasInDim(kBlock))
    return failure();

  // Native PPU0015 only has m8n8.b16 primitives. Non-transposed loads
  // may reinterpret a word of 8/16/32-bit elements; transposed loads
  // require actual 16-bit elements. Check the planner's dimensions before
  // constructing permutations, without excluding broadcast lane bases.
  if (nativePPU) {
    auto baseTy = dyn_cast<LLVM::LLVMPointerType>(smemBase.getType());
    if (!isa<IntegerType, FloatType>(llvmElemTy) ||
        (bitwidth != 8 && bitwidth != 16 && bitwidth != 32) ||
        (transpose && bitwidth != 16) || !baseTy ||
        baseTy.getAddressSpace() != 3 ||
        !affineOffset.getType().isInteger(32) || cvt.getNumInDims() != 3 ||
        !cvt.hasInDim(kReg) || !cvt.hasInDim(kLane) || !cvt.hasInDim(kWarp) ||
        *cvt.getInDimNames().begin() != kReg || cvt.getInDimSize(kLane) != 32 ||
        cvt.getNumOutDims() != 1 || !cvt.hasOutDim(kOffset))
      return failure();
    if (cvt.getInDimSize(kReg) < 32 / bitwidth ||
        cvt.getOutDimSize(kOffset) < (transpose ? 8 : 128 / bitwidth))
      return failure();
  }

  // Map onto offsets (contiguous part) and addr (non-contiguous part)
  LinearLayout fullTile;
  // Contiguous tile
  LinearLayout tile;
  // Just used in the transpose case
  ColumnAction permLanes, permReg;
  // Accumulate the permutations to apply the inverse for loads
  ColumnAction accPermReg =
      ColumnAction::identity(kReg, cvt.getInDimSizeLog2(kReg));
  if (!transpose) {
    tile = LinearLayout::identity1D(32 / bitwidth, kReg, kOffset) *
           LinearLayout::identity1D(4, kLane, kOffset);
    fullTile = tile * LinearLayout::identity1D(8, kLane, kAddr);
  } else {
    // We permute the lanes and registers of the layout to the front as to be
    // able to divideLeft by the relevant tile

    auto contigRegs = (isStore && bitwidth == 8 ? 16 : 32) / bitwidth;
    fullTile = LinearLayout::identity1D(contigRegs, kReg, kAddr) *
               LinearLayout::identity1D(4, kLane, kAddr) *
               LinearLayout::identity1D(8, kLane, kOffset) *
               LinearLayout::identity1D(16 / bitwidth, kReg, kOffset);
    // Not enough registers to cover the full tile
    if (cvt.getInDimSize(kReg) < fullTile.getInDimSize(kReg)) {
      return failure();
    }
    // Move offset to the front
    std::vector<size_t> regBases, laneBases;
    auto bases = fullTile.invert().getBases().lookup(kOffset);
    for (const auto &basis : bases) {
      assert(basis.size() == 2);
      if (basis[0] != 0) {
        regBases.push_back(llvm::Log2_32(basis[0]));
      } else {
        laneBases.push_back(llvm::Log2_32(basis[1]));
      }
    }
    // quadratic but who cares
    for (int i = 0; i < cvt.getInDimSizeLog2(kReg); i++) {
      if (!llvm::is_contained(regBases, i)) {
        regBases.push_back(i);
      }
    }
    for (int i = 0; i < cvt.getInDimSizeLog2(kLane); i++) {
      if (!llvm::is_contained(laneBases, i)) {
        laneBases.push_back(i);
      }
    }
    assert(laneBases == std::vector<size_t>({2, 3, 4, 0, 1}));
    // Register depends on our beloved contigRegs
    permReg = ColumnAction(regBases, kReg, cvt.getInDimSizeLog2(kReg));
    permLanes = ColumnAction(laneBases, kLane, cvt.getInDimSizeLog2(kLane));
    cvt = permReg.apply(cvt);
    cvt = permLanes.apply(cvt);
    if (isStore) {
      vals = permReg.apply(vals);
    } else {
      accPermReg = accPermReg.leftCompose(permReg);
    }

    // This is the same as permuting the lanes and registers to the front in
    // fullTile and taking the kOffset sublayout.
    tile = (LinearLayout::identity1D(8, kLane, kOffset) *
            LinearLayout::identity1D(16 / bitwidth, kReg, kOffset))
               .transposeIns({kReg, kLane});
  }

  // Find if there is a register permutation that allows us to divideLeft
  ColumnAction permDivide;
  if (auto maybePermutation = regPermForDivide(cvt, tile, /*left=*/true)) {
    permDivide = maybePermutation.value();
  } else {
    return failure();
  }

  cvt = permDivide.apply(cvt);
  if (isStore) {
    vals = permDivide.apply(vals);
  } else {
    accPermReg = accPermReg.leftCompose(permDivide);
  }
  auto maybeQuot = divideLeft(cvt, tile);
  if (!maybeQuot.has_value()) {
    return failure();
  }

  // From here on we perform the lowering
  auto reps = zerosLike(tile) * maybeQuot.value();

  // We revert all the permutations that we performed to be able to divideLeft
  if (transpose) {
    reps = permLanes.inverse().apply(reps);
    reps = permReg.inverse().apply(reps);
    if (isStore) {
      vals = permReg.inverse().apply(vals);
    } else {
      accPermReg = accPermReg.leftCompose(permReg.inverse());
    }
  }
  // Sanity check (of the asymmetry between ldmatrix.b8 and stmatrix.b8):
  // All the instructions move 32 bytes of data on .x1 but ldmatrix.b8 which
  // moves 64 bytes...
  auto regsPerCoreTile = fullTile.getInDimSize(kReg);
  assert(regsPerCoreTile * bitwidth ==
         ((!isStore && bitwidth == 8 && transpose) ? 64 : 32));

  // If we are lowering a subslice, the subslice offsets shall not touch the
  // contiguous part of the tile
  // Native row alignment needs the mask of offset bits, not log2(size).
  // Preserve the existing NVVM/store check for callers that do not opt in.
  auto tileOffsetMask = nativePPU ? tile.getOutDimSize(kOffset) - 1
                                  : tile.getOutDimSizeLog2(kOffset) - 1;
  if (maskSpanAffineOffset & tileOffsetMask) {
    return failure();
  }

  // Choose the vectorisation factor
  // We want to send at most 128 bits of data per thread as that's the maximum
  // vectorisation for all the instructions (even the weird ldmatrix.b8)
  auto vec = std::min<int32_t>(128 / bitwidth, reps.getInDimSize(kReg)) /
             regsPerCoreTile;
  if (nativePPU && (vec != 1 && vec != 2 && vec != 4))
    return failure();
  assert(vec == 1 || vec == 2 || vec == 4);
  auto fullTileVec = fullTile * LinearLayout::identity1D(vec, kReg, kAddr);
  // just add warps as compose belowe requires the dimensions of both layouts to
  // agree
  fullTileVec *= LinearLayout::identity1D(1, kWarp, kAddr);
  // fullTile.invert() is a map from kOffset, kAddr into kReg, kLane, kWarp
  // addrToOffset gives us a map from kAddr into kOffset, which is the map of
  // the addresses each lane should hold
  auto addrToOffset = fullTileVec.invert().compose(reps);
  if (nativePPU &&
      addrToOffset.getInDimSizeLog2(kAddr) != 3 + llvm::Log2_32(vec))
    return failure();
  // sanity check
  assert(addrToOffset.getInDimSizeLog2(kAddr) >= 3 &&
         addrToOffset.getInDimSizeLog2(kAddr) <= 5);

  LinearLayout addrLayout =
      LinearLayout({{kLane, addrToOffset.getBases().lookup(kAddr)},
                    {kWarp, reps.getBases().lookup(kWarp)}},
                   {{kOffset, reps.getOutDimSize(kOffset)}}, false);
  // Matrix accesses are CTA-local. Model that with a trivial block output so
  // additive stride analysis always compares (offset, block) components:
  // actionAdditiveStrides asserts the layout has exactly two output dims.
  reps =
      reps.reshapeOuts({{kOffset, reps.getOutDimSize(kOffset)}, {kBlock, 1}});
  addrLayout = addrLayout.reshapeOuts(reps.getOutDims());
  // Compute the bits that are moved by one instruction
  // Compute elements for which we can swap the xor by an add
  auto [nAdditive, permStrides] = actionAdditiveStrides(
      reps, addrLayout, maskSpanAffineOffset, /*maskSpanBlocks=*/0,
      fullTileVec.getInDimSize(kReg));
  if (isStore) {
    reps = permStrides.apply(reps);
    vals = permStrides.apply(vals);
  }
  // For loads we deliberately keep `reps` in register order and do NOT fold
  // permStrides into accPermReg. Each ldmatrix packet is then emitted at its
  // own constant offset (regBase ^ reps[i]) in register order, instead of
  // being grouped into additive runs. Grouping reorders the issue sequence so
  // that all packets of one additive run are emitted before the next; the
  // backend then splits them into separate batches and reuses the first
  // batch's registers for the second (WAR), serialising the waits. Emitting
  // every packet as an independent constant offset from the shared base keeps
  // them all in flight and lets the backend schedule batched waits.

  // Validate the complete native packet before emitting even address IR.
  auto elemsPerInstr = fullTileVec.getInDimSize(kReg);
  auto elemsPerVec = 32 / bitwidth;
  if (nativePPU) {
    unsigned nVecs = elemsPerInstr / elemsPerVec;
    if (regsPerCoreTile * bitwidth != 32 ||
        fullTile.getOutDimSize(kAddr) != 8 ||
        fullTile.getOutDimSize(kOffset) * bitwidth != 128 ||
        elemsPerInstr % elemsPerVec != 0 || nVecs != vec ||
        (nVecs != 1 && nVecs != 2 && nVecs != 4) || nAdditive < elemsPerInstr ||
        nAdditive % elemsPerInstr != 0 ||
        cvt.getInDimSize(kReg) % nAdditive != 0)
      return failure();
    // The caller supplies the same aligned base as for NVVM. Every planned
    // relative row address must preserve its 16-byte alignment.
    if ((getOutputBasisMask(addrLayout, {kLane, kWarp}, kOffset) &
         tileOffsetMask) ||
        (getOutputBasisMask(reps, {kReg}, kOffset) & tileOffsetMask))
      return failure();
  }

  // TIX expects the address increments to be done in bytes
  // If we don't perform the computations in i8, the compiler would
  // have to divide the computation by bitwdith / 8 and then lift this
  // shl, which often it's not able to do.
  // Adding a kReg dimension is a convenient hack.
  // We should just multiply all the bases by bitwidth / 8
  // and then remove the kReg dimension.
  assert(bitwidth >= 8);
  auto i8Tile =
      zerosLike(LinearLayout::identity1D(bitwidth / 8, kReg, kOffset));
  auto i8AddrLayout = i8Tile * addrLayout;

  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  auto regBase =
      applyLinearLayout(
          loc, rewriter, i8AddrLayout,
          {{kReg, b.i32_val(0)}, {kLane, laneId}, {kWarp, warpId}})[0]
          .second;

  // It's fine that we don't compute the offset in bytes as affineOffset
  // will be folded into a constant
  auto affineOffsetI8 = b.mul(affineOffset, b.i32_val(bitwidth / 8));
  regBase = b.xor_(regBase, affineOffsetI8);

  // Instruction params
  auto layout = transpose ? NVVM::MMALayout::col : NVVM::MMALayout::row;
  auto eltType = transpose && bitwidth == 8 ? NVVM::LdStMatrixEltType::B8
                                            : NVVM::LdStMatrixEltType::B16;
  int m = fullTile.getOutDimSize(kAddr);
  int n = fullTile.getOutDimSize(kOffset) * bitwidth /
          (eltType == NVVM::LdStMatrixEltType::B8 ? 8 : 16);
  if (transpose) {
    std::swap(m, n);
  }
  auto shape = NVVM::LdStMatrixShapeAttr::get(ctx, m, n);

  // Elements per op
  auto vecTy = vec_ty(llvmElemTy, elemsPerVec);
  // Loads: fold the accumulated register permutation into reps so packets are
  // emitted directly in target register order, each at an independent constant
  // offset from the shared base (no WAR register reuse, no post-emission value
  // shuffle). Stores keep the additive-run grouping (nAdditive).
  if (!isStore)
    reps = accPermReg.apply(reps);
  const int groupElems = isStore ? nAdditive : elemsPerInstr;
  for (int i = 0; i < cvt.getInDimSize(kReg); i += groupElems) {
    auto regIdx = reps.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second;
    auto regIdxI8 = regIdx * (bitwidth / 8);
    Value offset = b.xor_(regBase, b.i32_val(regIdxI8));
    for (int i2 = 0; i2 < groupElems; i2 += elemsPerInstr) {
      // all these constants will go as immediate values to LDSM/STSM
      auto regIdxAdd =
          reps.apply({{kReg, i2}, {kLane, 0}, {kWarp, 0}})[0].second;
      auto regIdxAddI8 = regIdxAdd * (bitwidth / 8);
      Value innerOffset = b.add(offset, b.i32_val(regIdxAddI8));
      auto vecAddr = b.gep(smemPtrTy, i8_ty, smemBase, innerOffset,
                           LLVM::GEPNoWrapFlags::inbounds);
      if (isStore) {
        // Pack into vector of i32
        SmallVector<Value> inputs;
        for (int j = 0; j < elemsPerInstr; j += elemsPerVec) {
          Value input = b.undef(vecTy);
          for (int k = 0; k < elemsPerVec; k++) {
            input = b.insert_element(vecTy, input, vals[i + i2 + j + k],
                                     b.i32_val(k));
          }
          inputs.push_back(b.bitcast(input, i32_ty));
        }
        NVVM::StMatrixOp::create(rewriter, loc, vecAddr, inputs, layout, shape,
                                 eltType);
      } else {
        unsigned numLdMatrix = elemsPerInstr / elemsPerVec;
        assert(numLdMatrix > 0 &&
               "ldmatrix must load at least one 8x8 tile per instruction");
        Type ldResultTy =
            elemsPerInstr == elemsPerVec
                ? i32_ty
                : static_cast<Type>(LLVM::LLVMStructType::getLiteral(
                      ctx, SmallVector<Type>(numLdMatrix, i32_ty)));
        Value res;
        if (nativePPU) {
          ::triton::ppu::TIXBuilder builder;
          auto outputs = builder.newListOperand(numLdMatrix, "=r");
          auto address =
              builder.newAddrOperand(b.ptrtoint(i32_ty, vecAddr), "r");
          auto &ldmatrix = builder.create("ppu.ldmatrix.sync.aligned.m8n8")
                               ->o("x" + std::to_string(numLdMatrix))
                               .o("shared")
                               .o("trans", transpose)
                               .o("b16");
          ldmatrix(outputs, address);
          res = builder.launch(rewriter, loc, ldResultTy);
        } else {
          res = NVVM::LdMatrixOp::create(rewriter, loc, ldResultTy, vecAddr,
                                         vec, layout, shape, eltType)
                    .getResult();
        }
        // Extract native words in natural order before undoing register
        // permutations; the NVVM path retains its existing extraction.
        for (int j = 0; j < elemsPerInstr / elemsPerVec; j++) {
          Value output = elemsPerInstr == elemsPerVec
                             ? res
                             : b.extract_val(i32_ty, res, j);
          output = b.bitcast(output, vecTy);
          for (int k = 0; k < elemsPerVec; k++) {
            vals.push_back(b.extract_element(llvmElemTy, output, b.i32_val(k)));
          }
        }
      }
    }
  }
  if (!isStore) {
    // reps was pre-permuted by accPermReg, so vals already land in target
    // register order; no inverse shuffle is needed.
    assert(vals.size() == cvt.getInDimSize(kReg));
  }
  return success();
}

bool matchMmaV1AndDotOperandLayout(RankedTensorType srcTy,
                                   RankedTensorType dstTy) {
  auto mmaLayout = dyn_cast<PPUMmaEncodingAttr>(srcTy.getEncoding());
  auto dotOperandLayout = dyn_cast<DotOperandEncodingAttr>(dstTy.getEncoding());
  if (!mmaLayout || !dotOperandLayout) {
    return false;
  }
  int elementTypeSize = srcTy.getElementType().getIntOrFloatBitWidth();

  auto instrShape = mmaLayout.getInstrShape();
  bool isM8MMA =
      instrShape.size() >= 2 && instrShape[instrShape.size() - 2] == 8;
  auto ans = mmaLayout.getVersionMajor() == 1 && !isM8MMA &&
             dotOperandLayout.getOpIdx() == 0 &&
             mmaLayout.getWarpsPerCTA()[1] == 1 &&
             mmaLayout.getVecSize() == 1 && !srcTy.getElementType().isF32() &&
             dotOperandLayout.getKWidth() == 32 / elementTypeSize;
  return ans;
}

Value toUniformB32(Location loc, PatternRewriter &rewriter, Value val) {
  std::string tixInst = "ppu.to.uniform.b32 $0, $1;";
  mlir::triton::ppu::TIXBuilder tixBuilder;
  SmallVector<mlir::triton::ppu::TIXBuilder::Operand *> opnds;
  opnds.push_back(tixBuilder.newOperand("=r")); // return value
  opnds.push_back(tixBuilder.newOperand(val, "r"));
  auto &uniform = *tixBuilder.create<>(tixInst);
  uniform(opnds, /*onlyAttachMLIRArgs=*/true);

  return tixBuilder.launch(rewriter, loc, i32_ty);
}

Value toUniformB64(Location loc, PatternRewriter &rewriter, Value val) {
  std::string tixInst = "ppu.to.uniform.b64 $0, $1;";
  mlir::triton::ppu::TIXBuilder tixBuilder;
  SmallVector<mlir::triton::ppu::TIXBuilder::Operand *> opnds;
  opnds.push_back(tixBuilder.newOperand("=r")); // return value
  opnds.push_back(tixBuilder.newOperand(val, "r"));
  auto &uniform = *tixBuilder.create<>(tixInst);
  uniform(opnds, /*onlyAttachMLIRArgs=*/true);

  return tixBuilder.launch(rewriter, loc, i64_ty);
}

} // namespace PPU
} // namespace LLVM
} // namespace mlir
