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

#ifndef TRITON_CONVERSION_TRITONPPUGPU_TO_LLVM_AIU_UTILITY_H
#define TRITON_CONVERSION_TRITONPPUGPU_TO_LLVM_AIU_UTILITY_H

#include "mlir/Support/LogicalResult.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"

namespace mlir {
namespace LLVM {
namespace PPU {
SmallVector<Value> getStrides(const SharedMemoryObject &smemObj,
                              triton::gpu::MemDescType memDesc, Location loc,
                              RewriterBase &rewriter);

triton::gpu::CGAEncodingAttr
getExpandedCTALayout(MLIRContext *ctx, triton::gpu::CGAEncodingAttr ctaLayout);

Attribute getExpandedEncoding(Attribute encoding);

triton::gpu::MemDescType getExpandedDesc(triton::gpu::MemDescType descTy);

SharedMemoryObject
getExpandedSharedMemoryObject(ConversionPatternRewriter &rewriter, Location loc,
                              SharedMemoryObject smemObj,
                              ArrayRef<int64_t> shape);

Value getSliceKOffset(ConversionPatternRewriter &rewriter, Location loc,
                      Value tensor, int opIdx);

DenseMap<unsigned, Value> getAIUSwizzledSharedPtrs(
    Location loc, const TargetInfoBase &target, unsigned inVec,
    RankedTensorType srcTy, triton::gpu::MemDescType memTy,
    triton::gpu::PPUAIUSharedEncodingAttr resSharedLayout, Type resElemTy,
    SharedMemoryObject smemObj, RewriterBase &rewriter,
    SmallVectorImpl<Value> &offsetVals);

inline FailureOr<llvm::SmallVector<unsigned>>
AIULoadStrategy(unsigned numWarps, unsigned xElems, unsigned channelElems,
                unsigned elemBytes, unsigned version = 1) {
  constexpr unsigned minXElems = 16;
  constexpr unsigned maxCubeW = 2048;
  if (numWarps == 0 || xElems < minXElems || channelElems == 0 ||
      elemBytes == 0)
    return failure();
  if ((version == 1 && elemBytes != 1 && elemBytes != 2 && elemBytes != 4) ||
      (version == 2 && elemBytes != 1 && elemBytes != 2 && elemBytes != 4))
    return failure();

  if (version == 1) {
    constexpr unsigned sliceByte = 32;
    constexpr unsigned maxSliceBytes = 128;
    unsigned channelBytes = channelElems * elemBytes;
    if (channelBytes < sliceByte)
      return failure();

    unsigned sliceTotal = channelBytes / sliceByte;
    unsigned numSlice;
    if (channelBytes <= maxSliceBytes) {
      numSlice = sliceTotal;
    } else if (sliceTotal % 4 == 0) {
      numSlice = 4;
    } else if (sliceTotal % 2 == 0) {
      numSlice = 2;
    } else {
      numSlice = 1;
    }

    unsigned channelCopy = sliceTotal / numSlice;
    unsigned warpC;
    unsigned warpW;
    unsigned maxWarpW = xElems / minXElems;
    if (numWarps % channelCopy == 0) {
      warpC = channelCopy;
      warpW = std::min<unsigned>(numWarps / channelCopy, maxWarpW);
    } else if (channelCopy % numWarps == 0) {
      warpC = numWarps;
      warpW = 1;
    } else {
      warpC = 1;
      warpW = std::min<unsigned>(numWarps, maxWarpW);
    }

    unsigned cubeW = xElems / warpW;
    if (cubeW > maxCubeW)
      return failure();
    unsigned cubeC = numSlice * sliceByte / elemBytes;
    return llvm::SmallVector<unsigned>{cubeC, cubeW, warpC, warpW, numSlice};
  }

  if (version == 2) {
    if (channelElems % 64 != 0 && channelElems % 32 != 0 &&
        channelElems % 16 != 0)
      return failure();

    unsigned swizzledBytes = channelElems * elemBytes <= 64 ? 64 : 128;
    unsigned channelBytes = elemBytes * channelElems;
    unsigned cubeC =
        channelBytes < swizzledBytes ? channelElems : swizzledBytes / elemBytes;
    unsigned warpCMax = (channelElems + cubeC - 1) / cubeC;
    unsigned warpC = std::min<unsigned>(numWarps, warpCMax);
    unsigned warpWMax = xElems / minXElems;
    unsigned warpW = std::min<unsigned>(numWarps / warpC, warpWMax);
    unsigned cubeW = xElems / warpW;
    if (cubeW > maxCubeW)
      return failure();

    return llvm::SmallVector<unsigned>{cubeC, cubeW, warpC, warpW,
                                       swizzledBytes};
  }

  return failure();
}

// A schedule belongs to the writer only. Both paths must materialize the
// same physical root, and lowering rechecks it after pipelining.
inline FailureOr<SmallVector<unsigned>>
getPPU0015FullPanelWriter(unsigned code, unsigned numWarps, unsigned w,
                          unsigned c, unsigned elemBytes) {
  unsigned bytes = code >> 16, wc = (code >> 8) & 255, ww = code & 255;
  if ((bytes != 64 && bytes != 128) || !llvm::isPowerOf2_32(wc) ||
      !llvm::isPowerOf2_32(ww) || wc * ww > numWarps || w % ww || w / ww < 16 ||
      w / ww > 2048 || (elemBytes != 1 && elemBytes != 2 && elemBytes != 4) ||
      c == 0 || c % 16 || c % ((bytes / elemBytes) * wc))
    return failure();
  return SmallVector<unsigned>{bytes / elemBytes, w / ww, wc, ww, bytes};
}

inline FailureOr<SmallVector<unsigned>>
getPPU0015Strategy(Operation *op, unsigned numWarps, unsigned w, unsigned c,
                   unsigned elemBytes) {
  auto legacy = AIULoadStrategy(numWarps, w, c, elemBytes, 2);
  if (failed(legacy) || !op->hasAttr("ppu.aiu_plan"))
    return legacy;
  auto plan = op->getAttrOfType<IntegerAttr>("ppu.aiu_plan");
  if (!plan || !plan.getValue().isIntN(24))
    return failure();
  return getPPU0015FullPanelWriter(plan.getValue().getZExtValue(), numWarps, w,
                                   c, elemBytes);
}

// The encoding describes the physical root, including narrow-panel padding.
// Allocation dimensions must come from its layout, not the logical tile shape.
inline FailureOr<triton::gpu::SharedLinearEncodingAttr>
getPPU0015SharedEncoding(Operation *op, RankedTensorType tensorType,
                         unsigned numWarps, ArrayRef<unsigned> order) {
  if (tensorType.getRank() != 2 || order.size() != 2 || order[0] > 1 ||
      order[1] != 1 - order[0] || !tensorType.getEncoding() ||
      !tensorType.getElementType().isIntOrFloat())
    return failure();
  auto shape = tensorType.getShape();
  unsigned bits = tensorType.getElementType().getIntOrFloatBitWidth();
  auto strategy = getPPU0015Strategy(op, numWarps, shape[order[1]],
                                     shape[order[0]], bits / 8);
  if (failed(strategy))
    return failure();
  auto layout = triton::gpu::ppuAIUSharedToLinearLayout(
      shape, bits, order, triton::gpu::getCGALayout(tensorType.getEncoding()),
      *strategy);
  if (failed(layout))
    return failure();
  return triton::gpu::SharedLinearEncodingAttr::get(tensorType.getContext(),
                                                    *layout, 128);
}

// The hardware plan is local to the copy, never encoding metadata.
inline FailureOr<SmallVector<unsigned>>
getPPU0015AIUCopyStrategy(Operation *op, triton::gpu::MemDescType type,
                          unsigned numWarps) {
  auto shared =
      dyn_cast<triton::gpu::SharedLinearEncodingAttr>(type.getEncoding());
  if (!shared || type.getRank() != 2 || shared.getRank() != 2 ||
      !type.getElementType().isIntOrFloat())
    return failure();
  // Reject malformed/cropped roots before toLinearLayout's shape assertions.
  if (type.getAllocShape().size() < 2 ||
      !llvm::equal(triton::gpu::dropPipeliningDim(type.getAllocShape(), shared),
                   shared.getLinearLayout().getOutDimSizes()))
    return failure();
  auto order = triton::gpu::getOrder(type);
  auto shape = type.getShape();
  unsigned bits = type.getElementType().getIntOrFloatBitWidth();
  auto strategy = getPPU0015Strategy(op, numWarps, shape[order[1]],
                                     shape[order[0]], bits / 8);
  if (failed(strategy))
    return failure();
  auto expected = triton::gpu::ppuAIUSharedToLinearLayout(
      shape, bits, order, shared.getCGALayout(), *strategy);
  // Use the allocation root (and strip any stage dimension), not the view.
  if (failed(expected) || *expected != triton::gpu::toLinearLayout(type))
    return failure();
  return *strategy;
}

} // namespace PPU
} // namespace LLVM
} // namespace mlir

#endif
