#include "TritonPPUGPUTransforms/Utility.h"
#include "Dialect/PPUGPU/IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace triton {
using namespace mlir::triton;

bool supportPPUMMA(Value value, int version) {
  assert((version == 1 || version == 2 || version == 3 || version == 4) &&
         "Unexpected PPU MMA layout version found");
  auto elemTy =
      cast<triton::gpu::TensorOrMemDesc>(value.getType()).getElementType();
  bool isFP8 = llvm::isa<Float8E5M2Type, Float8E4M3FNType, Float8E5M2FNUZType,
                         Float8E4M3FNUZType>(elemTy);
  return isFP8 || elemTy.isF16() || elemTy.isBF16() ||
         (elemTy.isF32() || elemTy.isF64()) || elemTy.isInteger(8);
}

} // namespace triton
} // namespace mlir
