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

#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"

namespace mlir {
namespace LLVM {
namespace PPU {

SmallVector<unsigned> getOrderForShape(ArrayRef<int64_t> shape,
                                       ArrayRef<unsigned> layoutOrder) {
  SmallVector<unsigned> order(shape.size());
  // Default minor-to-major order
  std::iota(order.rbegin(), order.rend(), 0);
  if (layoutOrder.size() > 0) {
    // If a layout order is provided, we assume it specifies the order in
    // which the dimensions are first accessed, and unspecified dimensions
    // retain the minor-to-major order. For example, if order = [2, 1, 0] and
    // layoutOrder = [0, 1], we need to shift `layoutOrder`
    // by -1 (move them right). The resulting order will then be [1, 2, 0].
    int rankDiff = layoutOrder.size() - shape.size();
    auto minRank = std::min<size_t>(shape.size(), layoutOrder.size());
    for (size_t i = 0; i < minRank; ++i)
      order[i] = layoutOrder[i] - rankDiff;
  }
  assert(isPermutationOfIota(order) && "Invalid order");
  return order;
}

SmallVector<Value> getStrides(const SharedMemoryObject &smemObj,
                              triton::gpu::MemDescType memDesc, Location loc,
                              RewriterBase &rewriter) {
  auto allocShape = memDesc.getAllocShape();
  auto allocShapePerCTA =
      triton::gpu::getShapePerCTA(memDesc.getEncoding(), allocShape);
  auto layoutOrder = triton::gpu::getOrder(memDesc);
  SmallVector<Value> allocStrides(allocShapePerCTA.size());
  auto order = getOrderForShape(allocShapePerCTA, layoutOrder);

  int64_t stride = 1;
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  for (auto idx : order) {
    allocStrides[idx] = b.i32_val(stride);
    stride *= allocShapePerCTA[idx];
  }
  return SmallVector<Value>(allocStrides.end() - smemObj.getOffsets().size(),
                            allocStrides.end());
}

template <typename T>
SmallVector<T> insertValue(ArrayRef<T> vec, unsigned index, T value) {
  SmallVector<T> res(vec.begin(), vec.end());
  res.insert(res.begin() + index, value);
  return res;
}
template <typename T>
SmallVector<T> insertValue(const SmallVector<T> &vec, unsigned index, T value) {
  SmallVector<T> res(vec.begin(), vec.end());
  res.insert(res.begin() + index, value);
  return res;
}

Attribute getExpandedEncoding(Attribute encoding) {
  auto ctx = encoding.getContext();
  if (auto sharedEncoding =
          mlir::dyn_cast<triton::gpu::PPUAIUSharedEncodingAttr>(encoding)) {
    auto order = sharedEncoding.getOrder();
    auto rank = order.size();
    if (rank == 3) {
      return encoding;
    }
    auto expandedOrder = SmallVector<unsigned>(3, 0);
    expandedOrder[0] = order[0] + 1;
    expandedOrder[1] = order[1] + 1;
    ArrayRef<unsigned> expandedOrderArr(expandedOrder);
    auto expandedEncoding = triton::gpu::PPUAIUSharedEncodingAttr::get(
        ctx, sharedEncoding.getVersionMajor(), sharedEncoding.getAIUStrategy(),
        expandedOrderArr, sharedEncoding.getCGALayout());
    return expandedEncoding;
  } else if (auto mmaEncoding = mlir::dyn_cast<PPUMmaEncodingAttr>(encoding)) {
    // auto warpsPerCTA = triton::gpu::getWarpsPerCTA(mmaEncoding);
    auto warpsPerCTA = mmaEncoding.getWarpsPerCTA();
    auto rank = warpsPerCTA.size();
    if (rank == 3) {
      return encoding;
    }
    auto expandedWarpsPerCTA = insertValue<unsigned>(warpsPerCTA, 0, 1);
    auto instrShape = mmaEncoding.getInstrShape();
    auto expandedInstrShape = insertValue<unsigned>(instrShape, 0, 1);
    auto expandedMmaEncoding = PPUMmaEncodingAttr::get(
        ctx, mmaEncoding.getVersionMajor(), mmaEncoding.getVersionMinor(),
        expandedWarpsPerCTA, mmaEncoding.getCGALayout(), expandedInstrShape, 2);
    return expandedMmaEncoding;
  } else if (auto dotOperandEncoding =
                 mlir::dyn_cast<DotOperandEncodingAttr>(encoding)) {
    auto mmaEncoding =
        mlir::cast<PPUMmaEncodingAttr>(dotOperandEncoding.getParent());
    auto expandedMMAEncoding = getExpandedEncoding(mmaEncoding);
    auto expandedEncoding = DotOperandEncodingAttr::get(
        ctx, dotOperandEncoding.getOpIdx(), expandedMMAEncoding,
        dotOperandEncoding.getKWidth());
    return expandedEncoding;
  } else
    llvm_unreachable("unsupported encoding");
}

triton::gpu::MemDescType getExpandedDesc(triton::gpu::MemDescType descTy) {
  auto shapePerCTA = getShapePerCTA(descTy);
  auto rank = shapePerCTA.size();
  if (rank == 3)
    return descTy;

  auto elTy = descTy.getElementType();
  auto shape = descTy.getShape();
  auto expandedShape = SmallVector<int64_t>(3, 1);
  expandedShape[1] = shape[0];
  expandedShape[2] = shape[1];
  auto encoding = descTy.getEncoding();
  auto expandedEncoding = getExpandedEncoding(encoding);
  auto expandedDesc = triton::gpu::MemDescType::get(
      expandedShape, elTy, expandedEncoding, descTy.getMemorySpace());
  return expandedDesc;
}

SharedMemoryObject
getExpandedSharedMemoryObject(ConversionPatternRewriter &rewriter, Location loc,
                              SharedMemoryObject smemObj,
                              ArrayRef<int64_t> shape) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  assert(shape.size() == 2 || shape.size() == 3);
  auto offsets = smemObj.getOffsets();
  auto rank = offsets.size();
  assert(rank == shape.size());
  if (rank == 3)
    return smemObj;
  offsets.insert(offsets.begin(), b.i32_val(0));
  auto expandedSmemObj =
      SharedMemoryObject(smemObj.getBase(), smemObj.getBaseElemType(), offsets);
  return expandedSmemObj;
}

Value getSliceKOffset(ConversionPatternRewriter &rewriter, Location loc,
                      Value tensor, int opIdx) {
  auto builder = TritonLLVMOpBuilder(loc, rewriter);
  if (auto subView =
          dyn_cast<triton::gpu::MemDescIndexOp>(tensor.getDefiningOp())) {
    // channel offset is always the last dimension of builder.sub memory slice
    auto memTy = subView.getType();
    auto aiuEnc =
        cast<triton::gpu::PPUAIUSharedEncodingAttr>(memTy.getEncoding());
    auto kOffset = aiuEnc.getKOffset();
    Value baseOff = builder.i32_val(kOffset);
    return baseOff;
  } else {
    return builder.i32_val(0);
  }
}

// AIU copies tile the channel dimension first, with one cube per warp.
// Each version swizzles elements within a cube differently.
static Value getCubeOffset(TritonLLVMOpBuilder &b, Value col, Value row,
                           ArrayRef<unsigned> strategy, unsigned cubeElems) {
  unsigned warpsC = strategy[2], warpsW = strategy[3];
  Value cubeCol = b.udiv(col, b.i32_val(strategy[0]));
  Value cubeRow = b.udiv(row, b.i32_val(strategy[1]));
  Value copy = b.udiv(cubeCol, b.i32_val(warpsC));
  Value warpC = b.urem(cubeCol, b.i32_val(warpsC));
  Value warpW = b.urem(cubeRow, b.i32_val(warpsW));
  Value warp = b.add(b.mul(warpW, b.i32_val(warpsC)), warpC);
  Value cube = b.add(b.mul(copy, b.i32_val(warpsC * warpsW)), warp);
  return b.mul(cube, b.i32_val(cubeElems));
}

static Value getAIUV1Offset(TritonLLVMOpBuilder &b, Value col, Value row,
                            ArrayRef<unsigned> strategy, unsigned elemBytes) {
  unsigned cubeC = strategy[0], cubeW = strategy[1];
  Value base = getCubeOffset(b, col, row, strategy, cubeC * cubeW);
  unsigned sliceElems = 32 / elemBytes;
  unsigned vec = sliceElems / 2;
  Value innerRow = b.urem(row, b.i32_val(cubeW));
  Value innerCol = b.urem(col, b.i32_val(cubeC));
  Value slice = b.udiv(innerCol, b.i32_val(sliceElems));
  Value sliceOffset = b.mul(slice, b.i32_val(sliceElems * cubeW));

  // Rotate the eight 16-byte groups of each four-row block by 0, 4, 2
  // or 6 groups for channel slices 0, 1, 2 and 3, respectively.
  Value block = b.udiv(innerRow, b.i32_val(4));
  Value group =
      b.add(b.mul(b.urem(innerRow, b.i32_val(4)), b.i32_val(2)),
            b.udiv(b.urem(innerCol, b.i32_val(sliceElems)), b.i32_val(vec)));
  Value rotation = b.or_(b.shl(b.and_(slice, b.i32_val(1)), b.i32_val(2)),
                         b.and_(slice, b.i32_val(2)));
  Value rotated = b.urem(b.add(group, rotation), b.i32_val(8));
  Value swizzled = b.xor_(rotated, b.urem(block, b.i32_val(2)));
  Value offset = b.add(b.mul(block, b.i32_val(4 * sliceElems)),
                       b.mul(swizzled, b.i32_val(vec)));
  return b.add(b.add(base, sliceOffset),
               b.add(offset, b.urem(col, b.i32_val(vec))));
}

static Value getAIUV2Offset(TritonLLVMOpBuilder &b, Value col, Value row,
                            ArrayRef<unsigned> strategy, unsigned elemBytes) {
  unsigned cubeC = strategy[0], cubeW = strategy[1];
  unsigned swizzledBytes = strategy[4];
  unsigned rowElems = swizzledBytes / elemBytes;
  unsigned vec = 16 / elemBytes;
  Value base = getCubeOffset(b, col, row, strategy, rowElems * cubeW);

  // Narrow channel tiles use a padded row. Apply the phase to the 16-byte
  // group index and preserve the element position within the group.
  Value innerCol = b.urem(col, b.i32_val(rowElems));
  Value innerRow =
      b.add(b.urem(row, b.i32_val(cubeW)), b.udiv(innerCol, b.i32_val(cubeC)));
  innerCol = b.urem(innerCol, b.i32_val(cubeC));
  Value phase = b.urem(b.udiv(innerRow, b.i32_val(swizzledBytes == 64 ? 2 : 1)),
                       b.i32_val(swizzledBytes / 16));
  Value colOffset = b.xor_(innerCol, b.mul(phase, b.i32_val(vec)));
  return b.add(base, b.add(b.mul(innerRow, b.i32_val(rowElems)), colOffset));
}

AIUSharedPtrs
getAIUSwizzledSharedPtrs(Location loc, const TargetInfoBase &target,
                         RankedTensorType regTy, triton::gpu::MemDescType memTy,
                         const SharedMemoryObject &smemObj,
                         RewriterBase &rewriter, unsigned maxVec) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto enc = cast<triton::gpu::PPUAIUSharedEncodingAttr>(memTy.getEncoding());
  auto order = enc.getOrder();
  auto strategy = enc.getAIUStrategy();
  auto elemTy = smemObj.getBaseElemType();
  unsigned elemBytes = elemTy.getIntOrFloatBitWidth() / 8;
  auto regLayout = triton::gpu::toLinearLayout(regTy).removeZeroBasesAlongDim(
      StringAttr::get(rewriter.getContext(), "register"));

  // A vector must be contiguous in both register and physical channel order,
  // and cannot cross the 16-byte swizzle boundary.
  auto dims = standardOutDimNames(rewriter.getContext(), regTy.getRank());
  std::swap(dims.front(), dims[order.front()]);
  unsigned contiguous = regLayout.transposeOuts(dims).getNumConsecutiveInOut();
  unsigned vec = std::min({maxVec, contiguous, 16u / elemBytes});
  auto indices = emitIndices(loc, rewriter, target, regLayout, regTy,
                             /*withCTAOffset=*/false);
  auto offsets = smemObj.getOffsets();
  auto shape = triton::gpu::getShapePerCTA(
      enc, memTy.getAllocShape().take_back(regTy.getRank()));
  // Each outer coordinate selects a complete, possibly padded AIU tile.
  unsigned padding =
      enc.isPPU0015() ? strategy[4] / (strategy[0] * elemBytes) : 1;
  SmallVector<Value> ptrs;
  ptrs.reserve(indices.size() / vec);
  for (unsigned i = 0; i < indices.size(); i += vec) {
    // Subslice offsets are logical coordinates. Swizzling a relative
    // coordinate and then adding a linear offset changes the phase.
    auto &idx = indices[i];
    for (unsigned d = 0; d < idx.size(); ++d)
      idx[d] = b.add(idx[d], offsets[d]);
    Value col = idx[order[0]];
    Value row = order.size() > 1 ? idx[order[1]] : b.i32_val(0);
    Value offset = enc.isPPU0015()
                       ? getAIUV2Offset(b, col, row, strategy, elemBytes)
                       : getAIUV1Offset(b, col, row, strategy, elemBytes);
    if (order.size() > 2) {
      unsigned stride = shape[order[0]] * shape[order[1]] * padding;
      for (unsigned d : order.drop_front(2)) {
        offset = b.add(offset, b.mul(idx[d], b.i32_val(stride)));
        stride *= shape[d];
      }
    }
    auto base = smemObj.getBase();
    ptrs.push_back(b.gep(base.getType(), elemTy, base, offset));
  }
  return {vec, std::move(ptrs)};
}

} // namespace PPU
} // namespace LLVM
} // namespace mlir
