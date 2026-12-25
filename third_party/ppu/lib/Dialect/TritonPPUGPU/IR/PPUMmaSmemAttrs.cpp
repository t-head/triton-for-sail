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

#include "Dialect/TritonPPUGPU/IR/PPUMmaSmemAttrs.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"

#include <cassert>

namespace ttg = mlir::triton::gpu;

namespace mlir::triton::ppu_gpu {

std::optional<std::pair<PPUMmaSmemAttrs, LinearLayout>>
getPPUMmaSmemAttrs(const LinearLayout &ppuMmaSmemLL, unsigned bitwidth) {
  assert(ppuMmaSmemLL.getNumInDims() == 2);
  assert(ppuMmaSmemLL.getNumOutDims() == 2);

  auto dims = llvm::to_vector<2>(ppuMmaSmemLL.getInDimNames());
  auto *ctx = dims[0].getContext();
  auto offset = StringAttr::get(ctx, "offset");
  auto block = StringAttr::get(ctx, "block");
  assert(ppuMmaSmemLL.hasOutDim(offset) && ppuMmaSmemLL.hasOutDim(block));

  // TODO: sw=0 is only matched for the MMA "core-matrices" operand form. The
  // other sw=0 interpretation (nvmma_shared<sw=0> as a flat TMA destination) is
  // not supported here.
  for (bool fp4Padded : {false, true}) {
    for (unsigned swizzling : {0u, 32u, 64u, 128u}) {
      for (bool transposed : {false, true}) {
        auto enc = ttg::NVMMASharedEncodingAttr::get(
            ctx, swizzling, transposed, std::max(8u, bitwidth), fp4Padded,
            ttg::CGAEncodingAttr::get1CTALayout(ctx, /*rank=*/2));
        auto coreMatrixLL =
            ttg::getCoreMatrixLinearLayout(enc, /*disableSwizzle=*/false);
        auto outDims = llvm::to_vector(coreMatrixLL.getOutDims());
        outDims[0].first = dims[0];
        outDims[1].first = dims[1];
        coreMatrixLL = LinearLayout(coreMatrixLL.getBases(), outDims,
                                    /*requireSurjective=*/false);
        if (bitwidth == 4)
          coreMatrixLL =
              LinearLayout::identity1D(2, offset, dims[1]) * coreMatrixLL;
        if (transposed)
          coreMatrixLL = transposeLinearLayout(coreMatrixLL, {1, 0});
        auto candidateLL = coreMatrixLL.pseudoinvert();
        // Add a trivial block dimension as getReps expects both layouts to
        // have the same outdims
        auto matchLL =
            candidateLL * LinearLayout::identity1D(1, dims[0], block);
        if (getReps(ppuMmaSmemLL, matchLL).has_value())
          return std::make_pair(
              PPUMmaSmemAttrs{swizzling, transposed, fp4Padded},
              std::move(candidateLL));
      }
    }
  }
  return std::nullopt;
}

std::optional<PPUMmaSmemAttrs> getPPUMmaSmemAttrs(ttg::MemDescType memTy) {
  if (auto ppuMma = dyn_cast<ttg::NVMMASharedEncodingAttr>(memTy.getEncoding()))
    return PPUMmaSmemAttrs{ppuMma.getSwizzlingByteWidth(),
                           ppuMma.getTransposed(), ppuMma.getFp4Padded()};

  auto ll = ttg::toLinearLayout(memTy).pseudoinvert();
  unsigned bitwidth = memTy.getElementType().getIntOrFloatBitWidth();
  auto attrsAndCandidate = getPPUMmaSmemAttrs(ll, bitwidth);
  if (!attrsAndCandidate)
    return std::nullopt;
  return attrsAndCandidate->first;
}

} // namespace mlir::triton::ppu_gpu
