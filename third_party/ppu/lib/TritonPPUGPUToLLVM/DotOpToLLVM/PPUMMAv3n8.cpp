#include "TritonPPUGPUToLLVM/TIXAsmFormat.h"

#include "mlir/Support/LLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "llvm/ADT/SmallVector.h"

// Lowering of DotOp to the m16n8 flavour of the PPU1.7 native MMA.
//
// PPUMMAv3.cpp handles the m16n16 instructions, where every thread owns two
// i32 registers along n for both the b operand and the accumulator. When the
// result tensor cannot fill the n16 tile of every warp, half of each mma is
// wasted, so the accelerate pass narrows instrShape to [16, 8] and this file
// emits the matching m16n8 instructions instead.
//
// The m16n8 register layout is the one used by the NVIDIA MMAv2 lowering: a
// thread owns 2, 1 and 2 i32 registers along m, n and k, the b operand tile
// has no n register dimension, and the accumulator holds 4 (not 8) fp32
// results per mma.

using namespace mlir;
using namespace mlir::triton;

using ::mlir::triton::gpu::DotOperandEncodingAttr;
using ::mlir::triton::gpu::getOrderForDotOperand;
using ::mlir::triton::gpu::PPUMmaEncodingAttr;

namespace {

using ValueTableV2 = std::map<std::array<int, 3>, Value>;

Value loadC(Value tensor, Value llTensor,
            const LLVMTypeConverter *typeConverter, Location loc,
            ConversionPatternRewriter &rewriter) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  MLIRContext *ctx = tensor.getContext();
  auto tensorTy = cast<RankedTensorType>(tensor.getType());
  size_t fcSize = triton::gpu::getTotalElemsPerThread(tensor.getType());

  assert(isa<PPUMmaEncodingAttr>(tensorTy.getEncoding()) &&
         "Currently, we only support $c with a mma layout.");
  // Load a normal C tensor with mma layout, that should be a
  // LLVM::struct with fcSize elements.
  auto structTy = cast<LLVM::LLVMStructType>(llTensor.getType());
  assert(structTy.getBody().size() == fcSize &&
         "DotOp's $c operand should pass the same number of values as $d in "
         "mma layout.");

  // m16n8 produces half the results of m16n16: 4 registers for a 32-bit
  // accumulator and 2 for a 16-bit one.
  auto numMmaRets = tensorTy.getElementType().getIntOrFloatBitWidth() / 8;
  assert(numMmaRets == 4 || numMmaRets == 2);
  if (numMmaRets == 4) {
    return llTensor;
  } else if (numMmaRets == 2) {
    auto cPack = SmallVector<Value>();
    auto cElemTy = tensorTy.getElementType();
    int numCPackedElem = 4 / numMmaRets;
    Type cPackTy = vec_ty(cElemTy, numCPackedElem);
    for (int i = 0; i < fcSize; i += numCPackedElem) {
      Value pack = LLVM::UndefOp::create(rewriter, loc, cPackTy);
      for (int j = 0; j < numCPackedElem; ++j) {
        pack = b.insert_element(cPackTy, pack,
                                b.extract_val(cElemTy, llTensor, i + j),
                                b.i32_val(j));
      }
      cPack.push_back(pack);
    }

    Type structTy = LLVM::LLVMStructType::getLiteral(
        ctx, SmallVector<Type>(cPack.size(), cPackTy));
    Value result =
        packLLElements(loc, typeConverter, cPack, rewriter, structTy);
    return result;
  }

  return llTensor;
}

// The number of i32 registers owned by each thread along m, n, k dimensions.
// For m16n8k32 with i8 inputs, a thread owns 2, 1, and 2 registers along m, n
// and k respectively.
struct NumRegisters {
  int m;
  int n;
  int k;
};

// Base indices into the per-thread A/B tiles for one MMA.
// BaseOffset::m = NumRegisters.m * m where 0 <= m < repM.
// (Similarly for n and k.)
struct BaseOffset {
  int m;
  int n;
  int k;
};

ValueTableV2 getValuesFromDotOperandLayoutStruct(
    const LLVMTypeConverter *typeConverter, Location loc,
    ConversionPatternRewriter &rewriter, Value value, int batch, int repOuter,
    int repK, RankedTensorType type, const NumRegisters &numRegisters) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto elems = unpackLLElements(loc, value, rewriter);
  auto eltTy = typeConverter->convertType(type.getElementType());
  int offset{};
  ValueTableV2 vals;
  auto bitwidth = eltTy.getIntOrFloatBitWidth();
  auto numElemsPerVec = std::max(32 / bitwidth, 1u);
  auto vecTy = vec_ty(eltTy, numElemsPerVec);

  auto packVec = [&](std::array<int, 3> dstIdx) {
    Value vec = b.undef(vecTy);
    for (auto i = 0; i < numElemsPerVec; ++i) {
      vec = b.insert_element(vec, b.bitcast(elems[offset + i], eltTy),
                             b.i32_val(i));
    }
    vals[dstIdx] = b.bitcast(vec, i32_ty);
    offset += numElemsPerVec;
  };

  auto dot = cast<DotOperandEncodingAttr>(type.getEncoding());
  auto kWidth = dot.getKWidth();
  auto largeK = bitwidth * kWidth > std::max(32u, bitwidth);

  if (largeK) {
    // For layouts with a large K dimension, the original register layout needs
    // to be divided into multiple MMAs, where each MMA has contiguous 32 bits
    // along the K dimension per thread.
    // Using kWidth = 8 and bitwidth = 2 as an example,
    // we split the MMA into 4 sub-MMAs, each with a stride 4 x 32-bit along the
    // K dimension.
    llvm::SmallVector<unsigned> si;
    auto kIters = kWidth / (std::max(32 / bitwidth, 1u));

    if (dot.getOpIdx() == 0) {
      // The a operand is untouched by the narrower n: it still owns two
      // registers along m, so the tile is the same as for m16n16.
      //
      // Original register layout:
      //
      //   [0, 1, 2, 3, 4, 5, 6, 7], [16, 17, 18, 19, 20, 21, 22, 23, 23]
      //   [8, 9, 10, 11, 12, 13, 14, 15], [24, 25, 26, 27, 28, 29, 30, 31]
      //
      // Each element in the layout is a single bf16.
      //
      // To derive four independent MMA operations, a stride of 4 is applied to
      // the original register layout:
      //
      //  1st MMA: [[0, 1], [8, 9], [16, 17], [24, 25]]
      //  2nd MMA: [[2, 3], [10, 11], [18, 19], [26, 27]]
      //  3rd MMA: [[4, 5], [12, 13], [20, 21], [28, 29]]
      //  4th MMA: [[6, 7], [14, 15], [22, 23], [30, 31]]
      if (kIters <= repK) {
        for (size_t kRep = 0; kRep < kWidth / numElemsPerVec; ++kRep)
          for (size_t tile = 0; tile < 4; ++tile)
            for (size_t e = 0; e < numElemsPerVec; ++e) {
              si.push_back(kRep * numElemsPerVec + tile * kWidth + e);
            }
      } else {
        // Suppose kWidth=4 and type=fp32, so numElemsPerVec=1.
        // Each tile of the dot operand layout has a size of 16x32.
        // However, if the triton tensor size is 16x16, elements along the k
        // dimension are duplicated. Within each tile, each register
        // contains 2x8 elements arranged as follows:
        //
        //       tile0/0           tile0/1
        //   |<--kWidth=4-->|   |<--kWidth-->|
        //   |<-mmaWidth=2->|
        //   [0,  1,  2,  3]    [0,  1,  2,  3]
        //   [4,  5,  6,  7]    [4,  5,  6,  7]
        //
        // tile0/1 replicates the elements in tile0/0 along the k dimension.
        // For a tensor size of 32x32, the next tile on the m dimension is as
        // follows:
        //
        //       tile1/0              tile1/1
        //   |<--kWidth-->|       |<--kWidth-->|
        //   [8,  9, 10, 11],     [8,  9, 10, 11]
        //   [12, 13, 14, 15],    [12, 13, 14, 15]
        //
        // Within a single tile, we can perform two MMAs, and the
        // resulting register layout for each MMA is as follows:
        //
        //   1st MMA: [0, 4, 1, 5]
        //   2nd MMA: [2, 6, 3, 7]
        //   3rd MMA: [8, 12, 9, 13]
        //   4th MMA: [10, 14, 11, 15]
        //
        // Additionally, we should reorder the elements by moving the duplicated
        // elements to the end.  In the example above, we convert the order from
        // tile0/0, tile0/1, tile1/0, tile1/1 to tile0/0, tile1/0, tile0/1,
        // tile1/1, so that only the first two tiles will be used in the
        // computation.
        size_t elemsPerTile = 2 * 2 * kWidth;
        size_t elemsPerMma = 2 * 2 * numElemsPerVec;
        size_t mmaWidth = kWidth / numElemsPerVec / 2;
        size_t repMma = elemsPerTile / (mmaWidth * elemsPerMma);
        for (size_t rep = 0; rep < repMma; ++rep)
          for (size_t tile = 0; tile < elems.size() / elemsPerTile; ++tile)
            for (size_t mmaKWidth = 0; mmaKWidth < mmaWidth; ++mmaKWidth)
              for (size_t kTile = 0; kTile < 2; ++kTile)
                for (size_t mTile = 0; mTile < 2; ++mTile)
                  for (size_t e = 0; e < numElemsPerVec; ++e) {
                    si.push_back(rep * mmaWidth * elemsPerMma +
                                 mmaKWidth * 2 * numElemsPerVec +
                                 tile * elemsPerTile + mTile * kWidth +
                                 kTile * numElemsPerVec + e);
                  }
      }
    } else {
      // The b operand tile is kWidth*8 x 8, so a thread owns a single register
      // along n. A tile therefore holds half the elements of the m16n16 one
      // and the permutation enumerates two, not four, sub-tiles.
      //
      // Original register layout:
      //
      //   [0, 1, 2, 3, 4, 5, 6, 7]^T
      //
      // A stride of 4 is applied to derive four independent MMA operations:
      //
      //  1st MMA: [0, 1]
      //  2nd MMA: [2, 3]
      //  3rd MMA: [4, 5]
      //  4th MMA: [6, 7]
      if (kIters <= repK) {
        for (size_t kRep = 0; kRep < kWidth / numElemsPerVec; ++kRep)
          for (size_t tile = 0; tile < 2; ++tile)
            for (size_t e = 0; e < numElemsPerVec; ++e) {
              si.push_back(kRep * numElemsPerVec + tile * kWidth + e);
            }
      } else {
        // Suppose kWidth=4 and type=fp32.
        // Original register layout:
        //
        //       tile0/0        tile0/1
        //   [0, 1, 2, 3]^T, [0, 1, 2, 3]^T
        //
        // Similar to the opIdx=0 situation, we should reorder the elements by
        // moving the duplicated elements to the end.
        size_t elemsPerTile = 2 * kWidth;
        size_t elemsPerMma = 2 * numElemsPerVec;
        size_t mmaWidth = kWidth / numElemsPerVec / 2;
        size_t repMma = elemsPerTile / (mmaWidth * elemsPerMma);
        for (size_t rep = 0; rep < repMma; ++rep)
          for (size_t tile = 0; tile < elems.size() / elemsPerTile; ++tile)
            for (size_t mmaKWidth = 0; mmaKWidth < mmaWidth; ++mmaKWidth)
              for (size_t kTile = 0; kTile < 2; ++kTile)
                for (size_t e = 0; e < numElemsPerVec; ++e) {
                  si.push_back(rep * mmaWidth * elemsPerMma +
                               mmaKWidth * 2 * numElemsPerVec +
                               tile * elemsPerTile + kTile * numElemsPerVec +
                               e);
                }
      }
    }

    auto step = si.size();
    SmallVector<Value> perm(step);
    for (auto i = 0; i < elems.size() / step; ++i) {
      for (auto j = 0; j < step; ++j) {
        perm[j] = elems[i * step + si[j]];
      }
      std::copy(perm.begin(), perm.end(), elems.begin() + i * step);
    }
  }

  if (dot.getOpIdx() == 0) {
    for (auto b = 0; b < batch; ++b)
      for (auto m = 0; m < repOuter; ++m)
        for (auto k = 0; k < repK; ++k)
          for (auto vk = 0; vk < numRegisters.k; ++vk)
            for (auto vm = 0; vm < numRegisters.m; ++vm)
              packVec({b, m * numRegisters.m + vm, k * numRegisters.k + vk});
  } else {
    for (auto b = 0; b < batch; ++b)
      for (auto n = 0; n < repOuter; ++n)
        for (auto k = 0; k < repK; ++k)
          for (auto vk = 0; vk < numRegisters.k; ++vk)
            for (auto vn = 0; vn < numRegisters.n; ++vn)
              packVec({b, n * numRegisters.n + vn, k * numRegisters.k + vk});
  }
  return vals;
}

enum class TensorCoreType : uint8_t {
  // floating-point tensor core instr
  FP32_FP16_FP16_FP32 = 0, // default
  FP32_BF16_BF16_FP32,
  FP32_TF32_TF32_FP32,
  FP16_FP16_FP16_FP16,
  // fp32 accumulator, fp8 operand
  FP32_FP8E5M2_FP8E5M2_FP32,
  FP32_FP8E5M2_FP8E4M3FN_FP32,
  FP32_FP8E4M3FN_FP8E5M2_FP32,
  FP32_FP8E4M3FN_FP8E4M3FN_FP32,
  // fp16 accumulator, fp8 operand
  FP16_FP8E5M2_FP8E5M2_FP16,
  FP16_FP8E5M2_FP8E4M3FN_FP16,
  FP16_FP8E4M3FN_FP8E5M2_FP16,
  FP16_FP8E4M3FN_FP8E4M3FN_FP16,
  // integer tensor core instr
  INT32_INT1_INT1_INT32, // Not implemented
  INT32_INT4_INT4_INT32, // Not implemented
  INT32_INT8_INT8_INT32, // Not implemented
  FP32_FP4E2M1_FP4E2M1_FP32_SCALE_VEC_2X,
  FP32_NVFP4_NVFP4_FP32_SCALE_VEC_4X,
  //
  NOT_APPLICABLE,
};

static Type getMmaRetType(TensorCoreType mmaType, MLIRContext *ctx) {
  Type fp32Ty = type::f32Ty(ctx);
  Type fp16Ty = type::f16Ty(ctx);
  Type i32Ty = type::i32Ty(ctx);
  Type fp32x4Ty =
      LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(4, fp32Ty));
  Type i32x4Ty =
      LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(4, i32Ty));
  Type fp16x2Pack2Ty = LLVM::LLVMStructType::getLiteral(
      ctx, SmallVector<Type>(2, vec_ty(fp16Ty, 2)));
  switch (mmaType) {
  case TensorCoreType::FP32_FP16_FP16_FP32:
    return fp32x4Ty;
  case TensorCoreType::FP32_BF16_BF16_FP32:
    return fp32x4Ty;
  case TensorCoreType::FP32_TF32_TF32_FP32:
    return fp32x4Ty;
  case TensorCoreType::FP16_FP16_FP16_FP16:
    return fp16x2Pack2Ty;
  case TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32:
  case TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32:
  case TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32:
  case TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32:
  case TensorCoreType::FP32_FP4E2M1_FP4E2M1_FP32_SCALE_VEC_2X:
  case TensorCoreType::FP32_NVFP4_NVFP4_FP32_SCALE_VEC_4X:
    return fp32x4Ty;
  case TensorCoreType::FP16_FP8E5M2_FP8E5M2_FP16:
  case TensorCoreType::FP16_FP8E5M2_FP8E4M3FN_FP16:
  case TensorCoreType::FP16_FP8E4M3FN_FP8E5M2_FP16:
  case TensorCoreType::FP16_FP8E4M3FN_FP8E4M3FN_FP16:
    return fp16x2Pack2Ty;
  case TensorCoreType::INT32_INT8_INT8_INT32:
    return i32x4Ty;
  default:
    llvm::report_fatal_error("Unsupported mma type found");
  }

  return Type{};
}

static TensorCoreType getMmaTypeDot(DotOp op, RankedTensorType aTy,
                                    RankedTensorType bTy,
                                    RankedTensorType dTy) {
  if (dTy.getElementType().isF32()) {
    if (aTy.getElementType().isF16() && bTy.getElementType().isF16())
      return TensorCoreType::FP32_FP16_FP16_FP32;
    if (aTy.getElementType().isBF16() && bTy.getElementType().isBF16())
      return TensorCoreType::FP32_BF16_BF16_FP32;
    if (llvm::isa<Float8E5M2Type>(aTy.getElementType()) &&
        llvm::isa<Float8E5M2Type>(bTy.getElementType()))
      return TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32;
    if (llvm::isa<Float8E5M2Type>(aTy.getElementType()) &&
        llvm::isa<Float8E4M3FNType>(bTy.getElementType()))
      return TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32;
    if (llvm::isa<Float8E4M3FNType>(aTy.getElementType()) &&
        llvm::isa<Float8E5M2Type>(bTy.getElementType()))
      return TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32;
    if (llvm::isa<Float8E4M3FNType>(aTy.getElementType()) &&
        llvm::isa<Float8E4M3FNType>(bTy.getElementType()))
      return TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32;
    if (aTy.getElementType().isF32() && bTy.getElementType().isF32() &&
        op.getInputPrecision() == InputPrecision::TF32)
      return TensorCoreType::FP32_TF32_TF32_FP32;
  } else if (dTy.getElementType().isInteger(32)) {
    if (aTy.getElementType().isInteger(8) && bTy.getElementType().isInteger(8))
      return TensorCoreType::INT32_INT8_INT8_INT32;
  } else if (dTy.getElementType().isF16()) {
    if (aTy.getElementType().isF16() && bTy.getElementType().isF16())
      return TensorCoreType::FP16_FP16_FP16_FP16;
    if (llvm::isa<Float8E5M2Type>(aTy.getElementType()) &&
        llvm::isa<Float8E5M2Type>(bTy.getElementType()))
      return TensorCoreType::FP16_FP8E5M2_FP8E5M2_FP16;
    if (llvm::isa<Float8E5M2Type>(aTy.getElementType()) &&
        llvm::isa<Float8E4M3FNType>(bTy.getElementType()))
      return TensorCoreType::FP16_FP8E5M2_FP8E4M3FN_FP16;
    if (llvm::isa<Float8E4M3FNType>(aTy.getElementType()) &&
        llvm::isa<Float8E5M2Type>(bTy.getElementType()))
      return TensorCoreType::FP16_FP8E4M3FN_FP8E5M2_FP16;
    if (llvm::isa<Float8E4M3FNType>(aTy.getElementType()) &&
        llvm::isa<Float8E4M3FNType>(bTy.getElementType()))
      return TensorCoreType::FP16_FP8E4M3FN_FP8E4M3FN_FP16;
  }

  return TensorCoreType::NOT_APPLICABLE;
}

// Same mnemonics as the m16n16 table in PPUMMAv3.cpp with the n changed to 8.
// fp64 is absent on purpose: it only exists in the m8n16 form.
inline static const std::map<TensorCoreType, std::string> mmaInstrPtxN8 = {
    {TensorCoreType::FP32_FP16_FP16_FP32,
     "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"},
    {TensorCoreType::FP32_BF16_BF16_FP32,
     "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"},
    {TensorCoreType::FP32_TF32_TF32_FP32,
     "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"},

    {TensorCoreType::INT32_INT1_INT1_INT32,
     "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc"},
    {TensorCoreType::INT32_INT4_INT4_INT32,
     "mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32"},
    {TensorCoreType::INT32_INT8_INT8_INT32,
     "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32"},

    {TensorCoreType::FP16_FP16_FP16_FP16,
     "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16"},

    {TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32,
     "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32"},
    {TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32,
     "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32"},
    {TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32,
     "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32"},
    {TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32,
     "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"},

    {TensorCoreType::FP16_FP8E5M2_FP8E5M2_FP16,
     "mma.sync.aligned.m16n8k32.row.col.f16.e5m2.e5m2.f16"},
    {TensorCoreType::FP16_FP8E5M2_FP8E4M3FN_FP16,
     "mma.sync.aligned.m16n8k32.row.col.f16.e5m2.e4m3.f16"},
    {TensorCoreType::FP16_FP8E4M3FN_FP8E5M2_FP16,
     "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e5m2.f16"},
    {TensorCoreType::FP16_FP8E4M3FN_FP8E4M3FN_FP16,
     "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16"},
};

static TensorCoreType getMmaTypeDotScaled(DotScaledOp op) {
  if (!op.getD().getType().getElementType().isF32())
    return TensorCoreType::NOT_APPLICABLE;
  auto aType = op.getAElemType();
  auto bType = op.getBElemType();
  if (aType == ScaleDotElemType::E5M2 && bType == ScaleDotElemType::E5M2)
    return TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32;
  if (aType == ScaleDotElemType::E5M2 && bType == ScaleDotElemType::E4M3)
    return TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32;
  if (aType == ScaleDotElemType::E4M3 && bType == ScaleDotElemType::E5M2)
    return TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32;
  if (aType == ScaleDotElemType::E4M3 && bType == ScaleDotElemType::E4M3)
    return TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32;
  if (aType == ScaleDotElemType::E2M1 && bType == ScaleDotElemType::E2M1) {
    if (isa<Float8E4M3FNType>(op.getAScale().getType().getElementType()))
      return TensorCoreType::FP32_NVFP4_NVFP4_FP32_SCALE_VEC_4X;
    return TensorCoreType::FP32_FP4E2M1_FP4E2M1_FP32_SCALE_VEC_2X;
  }
  return TensorCoreType::NOT_APPLICABLE;
}

// 与 N16 支持相同的 Scaled 类型，使用 N8 原生指令与寄存器 ABI。
inline static const std::map<TensorCoreType, std::string> mmaInstrPtxScaledN8 = {
    {TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32,
     "mma.sync.aligned.m16n8k32.row.col."
     "kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e5m2.e5m2.f32.ue8m0"},
    {TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32,
     "ppu.mma.sync.aligned.m16n8k32.row.col."
     "kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e5m2.e4m3.f32.ue8m0"},
    {TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32,
     "ppu.mma.sync.aligned.m16n8k32.row.col."
     "kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e5m2.f32.ue8m0"},
    {TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32,
     "mma.sync.aligned.m16n8k32.row.col."
     "kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0"},
    {TensorCoreType::FP32_FP4E2M1_FP4E2M1_FP32_SCALE_VEC_2X,
     "mma.sync.aligned.m16n8k64.row.col."
     "kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0"},
    {TensorCoreType::FP32_NVFP4_NVFP4_FP32_SCALE_VEC_4X,
     "mma.sync.aligned.m16n8k64.row.col."
     "kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3"},
};

static void callMmaN8(mlir::triton::ppu::TIXBuilder &builder, int b,
                      const BaseOffset &base, mlir::triton::ppu::TIXInstr &mma,
                      unsigned numMmaRets, unsigned colsPerThread,
                      int numCPackedElem, unsigned batchOffset,
                      ValueTableV2 &ha, ValueTableV2 &hb,
                      const SmallVector<Value> &fc,
                      const std::string &constraintRet,
                      const std::string &constraintAB, int kRegs,
                      Value aScale = {}, Value bScale = {}) {
  auto retArgs = builder.newListOperand(numMmaRets, constraintRet);
  auto cArgs = builder.newListOperand();
  for (int i = 0; i < numMmaRets; ++i) {
    cArgs->listAppend(builder.newOperand(
        fc[(base.m * colsPerThread + 4 * base.n) / numCPackedElem + i +
           batchOffset * b],
        std::to_string(i)));
    // reuse the output registers
  }

  auto aArgs = builder.newListOperand();
  for (int vk = 0; vk < kRegs; ++vk) {
    aArgs->listAppend(
        builder.newOperand(ha[{b, base.m, base.k + vk}], constraintAB));
    aArgs->listAppend(
        builder.newOperand(ha[{b, base.m + 1, base.k + vk}], constraintAB));
  }

  // A single register along n, unlike the two halves emitted for m16n16.
  auto bArgs = builder.newListOperand();
  for (int vk = 0; vk < kRegs; ++vk) {
    bArgs->listAppend(
        builder.newOperand(hb[{b, base.n, base.k + vk}], constraintAB));
  }
  if (!aScale) {
    mma(retArgs, aArgs, bArgs, cArgs);
    return;
  }
  SmallVector<mlir::triton::ppu::TIXBuilder::Operand *> ops{retArgs, aArgs,
                                                         bArgs, cArgs};
  // Scale 按 K 顺序打包；每组四个 lane 使用 byte-id=0、thread-id=0。
  for (Value scale : {aScale, bScale}) {
    ops.push_back(builder.newOperand(scale, "r"));
    auto sel = builder.newListOperand();
    sel->listAppend(builder.newConstantOperand("0"));
    sel->listAppend(builder.newConstantOperand("0"));
    ops.push_back(sel);
  }
  mma(ops);
}

using EmitMmaCallback = std::function<void(
    mlir::triton::ppu::TIXBuilder &, int, int, int, int,
    mlir::triton::ppu::TIXInstr &, unsigned, unsigned, unsigned,
    ValueTableV2 &, ValueTableV2 &, const SmallVector<Value> &, int, int)>;

LogicalResult convertMMAImpl(DotOpInterface op, Value llvmA, Value llvmB,
                             Value llvmC,
                             const LLVMTypeConverter *typeConverter,
                             ConversionPatternRewriter &rewriter,
                             TensorCoreType mmaType,
                             const std::map<TensorCoreType, std::string> &instrMap,
                             const EmitMmaCallback &emitMma) {
  auto loc = op.getLoc();
  auto aTensorTy = cast<RankedTensorType>(op.getA().getType());
  auto bTensorTy = cast<RankedTensorType>(op.getB().getType());
  auto dTensorTy = cast<RankedTensorType>(op.getD().getType());

  assert(mlir::isa<DotOperandEncodingAttr>(aTensorTy.getEncoding()) &&
         mlir::isa<DotOperandEncodingAttr>(bTensorTy.getEncoding()) &&
         "Both $a and %b should be DotOperand layout.");

  if (instrMap.find(mmaType) == instrMap.end())
    return emitError(loc, "Unsupported MMA instruction for the given mma type");

  Value loadedC =
      loadC(op->getOperand(2), llvmC, typeConverter, loc, rewriter);

  auto tb = TritonLLVMOpBuilder(loc, rewriter);
  MLIRContext *ctx = op->getContext();

  auto aShapePerCTA = triton::gpu::getShapePerCTA(aTensorTy);
  auto bShapePerCTA = triton::gpu::getShapePerCTA(bTensorTy);

  int bitwidth = aTensorTy.getElementType().getIntOrFloatBitWidth();
  auto dotOpA = cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
  int kWidth = dotOpA.getKWidth();
  auto repA =
      cast<PPUMmaEncodingAttr>(dotOpA.getParent())
          .getRepForOperand(aShapePerCTA, bitwidth, kWidth, dotOpA.getOpIdx());
  auto dotOpB = cast<DotOperandEncodingAttr>(bTensorTy.getEncoding());
  auto repB =
      cast<PPUMmaEncodingAttr>(dotOpB.getParent())
          .getRepForOperand(bShapePerCTA, bitwidth, kWidth, dotOpB.getOpIdx());

  assert(repA[2] == repB[1]);
  assert(repA[0] == repB[0]);
  int repM = repA[1], repN = repB[2], repK = repA[2];
  int repBatch = repA[0];

  NumRegisters numRegisters = {2, 1, 2};

  // We can reuse the same iteration order in
  // getValuesFromDotOperandLayoutStruct as both a and b are K-major
  assert(dotOpA.getRepOrder() == getOrderForDotOperand(dotOpA.getOpIdx(),
                                                       aShapePerCTA.size(),
                                                       /*kContig=*/true));
  auto ha = getValuesFromDotOperandLayoutStruct(typeConverter, loc, rewriter,
                                                llvmA, repBatch, repM,
                                                repK, aTensorTy, numRegisters);

  assert(dotOpB.getRepOrder() == getOrderForDotOperand(dotOpB.getOpIdx(),
                                                       bShapePerCTA.size(),
                                                       /*kContig=*/true));
  auto hb = getValuesFromDotOperandLayoutStruct(
      typeConverter, loc, rewriter, llvmB, repBatch,
      std::max(repN, 1), repK, bTensorTy, numRegisters);

  auto fc = unpackLLElements(loc, loadedC, rewriter);

  int bitwidthRet = dTensorTy.getElementType().getIntOrFloatBitWidth();
  auto numMmaRets = bitwidthRet / 8;
  int numCPackedElem = 4 / numMmaRets;

  // The batch dim is the slowest-varying register dim of the mma layout, so
  // each batch owns a contiguous chunk of fc. Do not derive this from
  // getElemsPerThread: when the M/N register bases of the accumulator are
  // broadcast, they are accounted to the batch dim and the stride collapses.
  unsigned batchOffset = repBatch > 0 ? fc.size() / repBatch : fc.size();

  auto callMma = [&](unsigned b, unsigned m, unsigned n, unsigned k) {
    mlir::triton::ppu::TIXBuilder builder;
    auto &mma = *builder.create(instrMap.at(mmaType));
    // using =r for float32 works but leads to less readable ptx.
    unsigned colsPerThread = repN * 2;
    BaseOffset base{numRegisters.m * static_cast<int>(m),
                    numRegisters.n * static_cast<int>(n),
                    numRegisters.k * static_cast<int>(k)};
    emitMma(builder, b, m, n, k, mma, numMmaRets, colsPerThread,
            batchOffset, ha, hb, fc, repK, repBatch);

    Value mmaOut = builder.launch(rewriter, loc, getMmaRetType(mmaType, ctx));

    Type elemTy = cast<LLVM::LLVMStructType>(mmaOut.getType()).getBody()[0];
    for (int i = 0; i < numMmaRets; ++i) {
      fc[(base.m * colsPerThread + 4 * base.n) / numCPackedElem + i +
         batchOffset * b] = tb.extract_val(elemTy, mmaOut, i);
    }
  };

  for (int b = 0; b < repBatch; ++b)
    for (int k = 0; k < repK; ++k)
      for (int m = 0; m < repM; ++m)
        for (int n = 0; n < repN; ++n) {
          callMma(b, m, n, k);
        }

  Type resElemTy = dTensorTy.getElementType();

  // replace with new packed result
  Type structTy = LLVM::LLVMStructType::getLiteral(
      ctx, SmallVector<Type>(fc.size() * numCPackedElem, resElemTy));
  SmallVector<Value> results(fc.size() * numCPackedElem);
  for (int i = 0; i < fc.size(); ++i) {
    for (int j = 0; j < numCPackedElem; ++j) {
      results[i * numCPackedElem + j] =
          numCPackedElem > 1
              ? tb.bitcast(tb.extract_element(fc[i], tb.i32_val(j)), resElemTy)
              : tb.bitcast(fc[i], resElemTy);
    }
  }
  Value res = packLLElements(loc, typeConverter, results, rewriter, structTy);

  rewriter.replaceOp(op, res);

  return success();
}

} // namespace

LogicalResult convertPPUMmaV3n8(triton::DotOp op,
                                triton::DotOp::Adaptor adaptor,
                                const LLVMTypeConverter *typeConverter,
                                ConversionPatternRewriter &rewriter) {
  auto dTy = op.getD().getType();
  auto mmaType = getMmaTypeDot(op, op.getA().getType(), op.getB().getType(), dTy);
  EmitMmaCallback emit = [&](mlir::triton::ppu::TIXBuilder &builder, int b,
                             int m, int n, int k,
                             mlir::triton::ppu::TIXInstr &mma,
                             unsigned numMmaRets, unsigned colsPerThread,
                             unsigned batchOffset, ValueTableV2 &ha,
                             ValueTableV2 &hb, const SmallVector<Value> &fc,
                             int, int) {
    BaseOffset base{2 * m, n, 2 * k};
    bool packedOrInt = dTy.getElementType().isInteger(32) ||
                       dTy.getElementType().isF16();
    callMmaN8(builder, b, base, mma, numMmaRets, colsPerThread,
              4 / numMmaRets, batchOffset, ha, hb, fc,
              packedOrInt ? "=r" : "=f", "r", 2);
  };
  return convertMMAImpl(op, adaptor.getA(), adaptor.getB(), adaptor.getC(),
                        typeConverter, rewriter, mmaType, mmaInstrPtxN8, emit);
}

LogicalResult convertMMADotScaledPPUV17n8(
    triton::DotScaledOp op, triton::DotScaledOp::Adaptor adaptor,
    const LLVMTypeConverter *typeConverter,
    ConversionPatternRewriter &rewriter) {
  auto mmaType = getMmaTypeDotScaled(op);
  if (mmaInstrPtxScaledN8.find(mmaType) == mmaInstrPtxScaledN8.end())
    return emitError(op.getLoc(), "Unsupported N8 scaled MMA type");
  auto aScale = unpackLLElements(op.getLoc(), adaptor.getAScale(), rewriter);
  auto bScale = unpackLLElements(op.getLoc(), adaptor.getBScale(), rewriter);
  int scaleVecMode = 1;
  if (mmaType == TensorCoreType::FP32_FP4E2M1_FP4E2M1_FP32_SCALE_VEC_2X)
    scaleVecMode = 2;
  else if (mmaType == TensorCoreType::FP32_NVFP4_NVFP4_FP32_SCALE_VEC_4X)
    scaleVecMode = 4;

  auto tb = TritonLLVMOpBuilder(op.getLoc(), rewriter);
  auto packScale = [&](ArrayRef<Value> bytes, int index) {
    assert(index >= 0 && index + scaleVecMode <= bytes.size());
    Value packed = tb.zext(i32_ty, bytes[index]);
    for (int i = 1; i < scaleVecMode; ++i)
      packed = tb.or_(packed, tb.shl(tb.zext(i32_ty, bytes[index + i]),
                                    tb.i32_val(8 * i)));
    return packed;
  };
  EmitMmaCallback emit = [&](mlir::triton::ppu::TIXBuilder &builder, int b,
                             int m, int n, int k,
                             mlir::triton::ppu::TIXInstr &mma,
                             unsigned numMmaRets, unsigned colsPerThread,
                             unsigned batchOffset, ValueTableV2 &ha,
                             ValueTableV2 &hb, const SmallVector<Value> &fc,
                             int repK, int repBatch) {
    // Batch 是 scale 寄存器的最外层维度；N8 的 B 每个 tile 只有 8 列。
    Value sa = packScale(aScale, b * (aScale.size() / repBatch) +
                                    (m * repK + k) * scaleVecMode);
    Value sb = packScale(bScale, b * (bScale.size() / repBatch) +
                                    (n * repK + k) * scaleVecMode);
    BaseOffset base{2 * m, n, 2 * k};
    callMmaN8(builder, b, base, mma, numMmaRets, colsPerThread,
              4 / numMmaRets, batchOffset, ha, hb, fc, "=f", "r", 2, sa, sb);
  };
  return convertMMAImpl(op, adaptor.getA(), adaptor.getB(), adaptor.getC(),
                        typeConverter, rewriter, mmaType,
                        mmaInstrPtxScaledN8, emit);
}
