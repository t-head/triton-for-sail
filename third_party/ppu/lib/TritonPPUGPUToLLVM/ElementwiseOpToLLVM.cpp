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

#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonPPUGPUToLLVM/TIXAsmFormat.h"
#include "Utility.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Support/LLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

using namespace mlir::triton::gpu;
using namespace mlir::triton::ppu;

namespace mlir::triton {

namespace gpu {
namespace {

/* ----- FP8E5M2 ------ */
// This data-type is the standard FP8E5M2 format

struct Fp8ConversionDesc {
  std::string tix;
  int inVecWidthBits;
  int outVecWidthBits;
  size_t numElements;
};

static Fp8ConversionDesc Fp_to_Fp8E5M2_RTNE(int computeCapability,
                                            bool fromFp32) {
  if (computeCapability >= 89)
    return {fromFp32 ? "ppu.cvt.rn.satfinite.e5m2x2.f32 $0, $2, $1;"
                     : "ppu.cvt.rn.satfinite.e5m2x2.f16x2 $0, $1;",
            32, 16, 2};

  std::string tix = R"({
.reg .b32 h<2>, a<2>, n<2>, t<2>, maxval;
)";
  if (fromFp32) {
    // Jam low bits so FP16 truncation preserves the E5M2 midpoint side.
    tix += R"(.reg .b32 x<4>;
ppu.add.u32 x0, $1, 0xffff;
ppu.add.u32 x1, $2, 0xffff;
ppu.add.u32 x2, $3, 0xffff;
ppu.add.u32 x3, $4, 0xffff;
ppu.lop3.b32 x0, $1, x0, 0x10000, 0xf8;
ppu.lop3.b32 x1, $2, x1, 0x10000, 0xf8;
ppu.lop3.b32 x2, $3, x2, 0x10000, 0xf8;
ppu.lop3.b32 x3, $4, x3, 0x10000, 0xf8;
ppu.cvt.rz.f16x2.f32 h0, x1, x0;
ppu.cvt.rz.f16x2.f32 h1, x3, x2;
)";
  } else {
    tix += R"(ppu.mov.b32 h0, $1;
ppu.mov.b32 h1, $2;
)";
  }

  // Clamp before rounding to prevent carries between halves; n restores NaNs.
  tix += R"(ppu.and.b32 a0, h0, 0x7fff7fff;
ppu.and.b32 a1, h1, 0x7fff7fff;
ppu.set.nan.f16x2.f16x2 n0, a0, a0;
ppu.set.nan.f16x2.f16x2 n1, a1, a1;
ppu.mov.b32 maxval, 0x7b007b00;
ppu.min.f16x2 a0, a0, maxval;
ppu.min.f16x2 a1, a1, maxval;
ppu.shr.b32 t0, a0, 8;
ppu.shr.b32 t1, a1, 8;
ppu.and.b32 t0, t0, 0x00010001;
ppu.and.b32 t1, t1, 0x00010001;
ppu.add.u32 a0, a0, 0x007f007f;
ppu.add.u32 a1, a1, 0x007f007f;
ppu.add.u32 a0, a0, t0;
ppu.add.u32 a1, a1, t1;
ppu.or.b32 a0, a0, n0;
ppu.or.b32 a1, a1, n1;
ppu.lop3.b32 a0, a0, h0, 0x80008000, 0xf8;
ppu.lop3.b32 a1, a1, h1, 0x80008000, 0xf8;
ppu.prmt.b32 $0, a0, a1, 0x7531;
})";
  return {tix, 32, 32, 4};
}

const Fp8ConversionDesc Fp16_to_Fp8E5M2_RTZ = {
    "{                            \n"
    ".reg .b32 a<2>;              \n"
    "ppu.and.b32 a0, $1, 0xfffefffe;  \n"   // a0 &= 0xfffefffe
    "ppu.and.b32 a1, $2, 0xfffefffe;  \n"   // (strip lowest bit)
    "ppu.prmt.b32 $0, a0, a1, 0x7531; \n\t" // output = a1a0
    "}",
    32, 32, 4};

static const Fp8ConversionDesc Fp8E5M2_to_Fp16(bool hasNativeFP) {
  Fp8ConversionDesc ret;
  if (!hasNativeFP) {
    ret = {"{                           \n"
           "ppu.prmt.b32 $0, 0, $2, 0x5140; \n\t"
           "ppu.prmt.b32 $1, 0, $2, 0x7362; \n\t"
           "}",
           32, 32, 4};
  } else {
    ret = {"ppu.cvt.rn.f16x2.e5m2x2 $0, $1; \n\t", 16, 32, 2};
  }
  return ret;
}

static const Fp8ConversionDesc Bf16_to_Fp8E5M2 = {
    "{                                       \n"
    ".reg .b16 a<2>;                         \n"
    ".reg .f32 b<2>;                         \n"
    "ppu.mov.b32 {a0, a1}, $1;                   \n"
    "ppu.cvt.f32.bf16 b0, a0;                    \n"
    "ppu.cvt.f32.bf16 b1, a1;                    \n"
    "ppu.cvt.rn.satfinite.e5m2x2.f32 $0, b1, b0; \n"
    "}",
    32, 16, 2};

// Fp8E4M3 (x2) -> Fp16 (x2) (packed)
static const Fp8ConversionDesc Fp8E4M3Nv_to_Fp16 = {
    "{ \n"
    "ppu.cvt.rn.f16x2.e4m3x2 $0, $1; \n"
    "}",
    16, 32, 2};

// Fp16 (x2) -> Fp8E4M3 (x2) (packed)
static const Fp8ConversionDesc Fp16_to_Fp8E4M3Nv = {
    "{ \n"
    "ppu.cvt.rn.satfinite.e4m3x2.f16x2 $0, $1; \n"
    "}",
    32, 16, 2};

static const Fp8ConversionDesc Fp8E4M3Nv_to_Bf16(bool hasNativeFP) {
  Fp8ConversionDesc ret;
  // Fp8E4M3 (x2) -> Fp16 (x2) (packed)
  if (!hasNativeFP) {
    ret = {"{                                       \n"
           ".reg .b32 a;                            \n"
           ".reg .f16 a<2>;                         \n"
           ".reg .f32 b<2>;                         \n"
           ".reg .b16 c<2>;                         \n"
           "ppu.cvt.rn.f16x2.e4m3x2 a, $1;              \n"
           "ppu.mov.b32 {a0, a1}, a;                    \n"
           "ppu.cvt.f32.f16 b0, a0;                     \n"
           "ppu.cvt.f32.f16 b1, a1;                     \n"
           "ppu.cvt.rn.bf16.f32 c0, b0;                 \n"
           "ppu.cvt.rn.bf16.f32 c1, b1;                 \n"
           "ppu.mov.b32 $0, {c0, c1};                   \n"
           "}",
           16, 32, 2};
  } else {
    ret = {"{                                       \n"
           ".reg .b32 a;                            \n"
           ".reg .b32 h;                            \n"
           ".reg .b32 b<2>;                         \n"
           "ppu.cvt.rn.f16x2.e4m3x2 a, $1;          \n"
           "ppu.cvt.f32.f16 b0, a;                  \n"
           "ppu.shr.b32 h, a, 16;"
           "ppu.cvt.f32.f16 b1, h;               \n"
           "ppu.cvt.rn.bf16x2.f32 $0, b1, b0;       \n"
           "}",
           16, 32, 2};
  }
  return ret;
}

// Bf16 (x2) -> Fp8E4M3 (x2) (packed)
static const Fp8ConversionDesc Bf16_to_Fp8E4M3Nv = {
    "{                                       \n"
    ".reg .b16 a<2>;                         \n"
    ".reg .f32 b<2>;                         \n"
    "ppu.mov.b32 {a0, a1}, $1;                   \n"
    "ppu.cvt.f32.bf16 b0, a0;                    \n"
    "ppu.cvt.f32.bf16 b1, a1;                    \n"
    "ppu.cvt.rn.satfinite.e4m3x2.f32 $0, b1, b0; \n"
    "}",
    32, 16, 2};

// Fp32 (x2) -> Fp8 (x2) (packed)
static const Fp8ConversionDesc Fp32_to_Fp8E4M3Nv = {
    "ppu.cvt.rn.satfinite.e4m3x2.f32  $0, $2, $1; \n", 32, 16, 2};

/* ----- Packed integer to BF16 ------ */
static const std::string S8_to_Bf16 =
    "{                                           \n"
    ".reg .s8 s<4>;                              \n"
    ".reg .f32 f<4>;                             \n"
    "ppu.mov.b32 {s0, s1, s2, s3}, $2;           \n" // unpack
    "ppu.cvt.rn.f32.s8 f0, s0;                   \n" // no s8->bf16
    "ppu.cvt.rn.f32.s8 f1, s1;                   \n" // fi[0:15] is always 0
    "ppu.cvt.rn.f32.s8 f2, s2;                   \n" //
    "ppu.cvt.rn.f32.s8 f3, s3;                   \n" //
    "ppu.prmt.b32 $0, f0, f1, 0x7632;            \n" // f32->bf16 + pack
    "ppu.prmt.b32 $1, f2, f3, 0x7632;            \n" //
    "}";
// Conversions have low throughput, rely on bit tricks instead of cvt
// instruction on SM90+.
static const std::string S8_to_Bf16_sm90 =
    "{                               \n"
    ".reg .b32 l<3>;                 \n"
    ".reg .b32 h<3>;                 \n"
    "ppu.prmt.b32 l0, $2, 0x43, 0x4140;  \n" // Unpack to shifted bf16.
    "ppu.prmt.b32 h0, $2, 0x43, 0x4342;  \n"
    "ppu.and.b32 l1, l0, 0xff7fff7f;     \n" // Zero the least exp bit.
    "ppu.and.b32 h1, h0, 0xff7fff7f;     \n"
    "ppu.and.b32 l2, l0, 0xff80ff80;     \n" // Zero the mantissa.
    "ppu.and.b32 h2, h0, 0xff80ff80;     \n"
    "ppu.sub.bf16x2 $0, l1, l2;          \n" // Subtract the offset.
    "ppu.sub.bf16x2 $1, h1, h2;          \n"
    "}";

typedef std::function<SmallVector<Value>(Location, ConversionPatternRewriter &,
                                         const SmallVector<Value> &)>
    ConverterT;

static ConverterT makeConverterFromTIX(const std::string &tixAsm, Type inType,
                                       Type outType,
                                       const int inVecWidthBits = 32,
                                       const int outVecWidthBits = 32) {
  ConverterT converter =
      [tixAsm, inType, outType, inVecWidthBits,
       outVecWidthBits](Location loc, ConversionPatternRewriter &rewriter,
                        const SmallVector<Value> &v) -> SmallVector<Value> {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    int numElements = v.size();
    assert(numElements == 4 || numElements == 2 && "invalid vector size");

    auto ctx = rewriter.getContext();
    int inBitwidth = inType.getIntOrFloatBitWidth();
    int outBitwidth = outType.getIntOrFloatBitWidth();
    // first, we pack `v` into 32-bit ints
    int inVecWidth = inVecWidthBits / inBitwidth;
    auto inVecTy = vec_ty(inType, inVecWidth);
    SmallVector<Value> inPacked(numElements / inVecWidth, b.undef(inVecTy));
    for (size_t i = 0; i < numElements; i++)
      inPacked[i / inVecWidth] = b.insert_element(
          inVecTy, inPacked[i / inVecWidth], v[i], b.i32_val(i % inVecWidth));
    for (size_t i = 0; i < inPacked.size(); i++)
      inPacked[i] = b.bitcast(inPacked[i], int_ty(inVecWidthBits));

    // then, we run the provided inline TIX
    int outVecWidth = outVecWidthBits / outBitwidth;
    int outNums = numElements / outVecWidth;
    TIXBuilder builder;
    SmallVector<TIXBuilder::Operand *> operands;
    auto outConstraint = outVecWidthBits == 16 ? "=h" : "=r";
    auto inConstraint = inVecWidthBits == 16 ? "h" : "r";
    for (int i = 0; i < outNums; i++) {
      operands.push_back(builder.newOperand(outConstraint));
    }

    for (Value inVal : inPacked) {
      operands.push_back(builder.newOperand(inVal, inConstraint));
    }

    auto &tixOp = *builder.create(tixAsm);
    tixOp(operands, /*onlyAttachMLIRArgs=*/true);
    auto outVecTy = vec_ty(outType, outVecWidth);
    SmallVector<Value> outPacked;
    if (outNums == 1)
      outPacked.push_back(builder.launch(rewriter, loc, outVecTy, false));
    else {
      auto outStructTy = struct_ty(SmallVector<Type>(outNums, outVecTy));
      auto outStruct = builder.launch(rewriter, loc, outStructTy, false);
      for (int i = 0; i < outNums; i++)
        outPacked.push_back(b.extract_val(outVecTy, outStruct, i));
    }
    // unpack the output
    SmallVector<Value> ret;
    for (size_t i = 0; i < numElements; i++)
      ret.push_back(b.extract_element(outType, outPacked[i / outVecWidth],
                                      b.i32_val(i % outVecWidth)));
    return ret;
  };
  return converter;
}

// Attempts to use vectorized conversions via inline TIX when possible.
struct FpToFpOpConversion
    : public ElementwiseOpConversionBase<FpToFpOp, FpToFpOpConversion> {
  using ElementwiseOpConversionBase<
      FpToFpOp, FpToFpOpConversion>::ElementwiseOpConversionBase;

  explicit FpToFpOpConversion(LLVMTypeConverter &typeConverter,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              int computeCapability,
                              PatternBenefit benefit = patternBenefitDefault)
      : ElementwiseOpConversionBase(typeConverter, axisAnalysisPass, benefit),
        computeCapability(computeCapability) {}

  static Value convertFp16ToFp32(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 const Value &v) {
    return LLVM::FPExtOp::create(rewriter, loc, f32_ty, v);
  }

  static Value convertFp32ToBf16(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 const Value &v, const RoundingMode rounding) {
    TIXBuilder builder;
    StringRef tix;
    switch (rounding) {
    case RoundingMode::RTNE:
      tix = "ppu.cvt.rn.bf16.f32";
      break;
    case RoundingMode::RTZ:
      tix = "ppu.cvt.rz.bf16.f32";
      break;
    default:
      emitError(loc) << "unsupported rounding mode for f32->bf16 conversion: "
                     << stringifyRoundingMode(rounding) << "\n";
      llvm::report_fatal_error(
          "unsupported rounding mode for f32->bf16 conversion: " +
          stringifyRoundingMode(rounding) + "\n");
    }
    auto &cvt = *builder.create(tix.str());
    auto res = builder.newOperand("=h");
    auto operand = builder.newOperand(v, "f");
    cvt(res, operand);
    return builder.launch(rewriter, loc, bf16_ty, false);
  }

  static Value convertFp32ToFp16(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 const Value &v, const RoundingMode rounding) {
    TIXBuilder builder;
    StringRef tix;
    switch (rounding) {
    case RoundingMode::RTNE:
      tix = "ppu.cvt.rn.f16.f32";
      break;
    case RoundingMode::RTZ:
      tix = "ppu.cvt.rz.f16.f32";
      break;
    default:
      emitError(loc) << "unsupported rounding mode for f32->f16 conversion: "
                     << stringifyRoundingMode(rounding) << "\n";
      llvm::report_fatal_error(
          "unsupported rounding mode for f32->f16 conversion: " +
          stringifyRoundingMode(rounding) + "\n");
    }
    auto &cvt = *builder.create(tix.str());
    auto res = builder.newOperand("=h");
    auto operand = builder.newOperand(v, "r");
    cvt(res, operand);
    return builder.launch(rewriter, loc, f16_ty, false);
  }

  std::pair<ConverterT, size_t>
  getConversionFunc(Type srcTy, Type dstTy,
                    std::optional<RoundingMode> roundingMode) const {
    auto F8E4M3TyID = TypeID::get<Float8E4M3FNType>();
    auto F8E5M2TyID = TypeID::get<Float8E5M2Type>();
    auto F16TyID = TypeID::get<Float16Type>();
    auto BF16TyID = TypeID::get<BFloat16Type>();
    auto F32TyID = TypeID::get<Float32Type>();
    auto F64TyID = TypeID::get<Float64Type>();

    auto undefRounding = static_cast<RoundingMode>(-1);

    DenseMap<std::tuple<TypeID, TypeID, RoundingMode>, Fp8ConversionDesc>
        srcMap = {
            // F8 -> F16
            {{F8E4M3TyID, F16TyID, undefRounding}, Fp8E4M3Nv_to_Fp16},
            {{F8E5M2TyID, F16TyID, undefRounding},
             Fp8E5M2_to_Fp16(computeCapability >= 89)},
            {{F16TyID, F8E4M3TyID, RoundingMode::RTNE}, Fp16_to_Fp8E4M3Nv},
            {{F16TyID, F8E5M2TyID, RoundingMode::RTNE},
             Fp_to_Fp8E5M2_RTNE(computeCapability, /*fromFp32=*/false)},
            {{F16TyID, F8E5M2TyID, RoundingMode::RTZ}, Fp16_to_Fp8E5M2_RTZ},
            // F8 -> BF16
            // cvt with .bf16.f16' requires .target sm_90 or higher
            {{F8E4M3TyID, BF16TyID, undefRounding},
             Fp8E4M3Nv_to_Bf16(computeCapability >= 89)},
            // BF16 -> F8
            {{BF16TyID, F8E5M2TyID, RoundingMode::RTNE}, Bf16_to_Fp8E5M2},
            {{BF16TyID, F8E4M3TyID, RoundingMode::RTNE}, Bf16_to_Fp8E4M3Nv},
            // F32 -> F8
            {{F32TyID, F8E4M3TyID, RoundingMode::RTNE}, Fp32_to_Fp8E4M3Nv},
            {{F32TyID, F8E5M2TyID, RoundingMode::RTNE},
             Fp_to_Fp8E5M2_RTNE(computeCapability, /*fromFp32=*/true)},
        };
    std::tuple<TypeID, TypeID, RoundingMode> key = {
        srcTy.getTypeID(), dstTy.getTypeID(),
        roundingMode.value_or(undefRounding)};
    if (srcMap.count(key) == 0) {
      llvm::errs() << "Unsupported conversion from " << srcTy << " to "
                   << dstTy;
      if (roundingMode.has_value())
        llvm::errs() << " with rounding mode "
                     << stringifyRoundingMode(roundingMode.value());
      llvm::errs() << "\n";
      llvm::report_fatal_error("Unsupported rounding mode for conversion.");
    }
    if (computeCapability < 89 && (llvm::isa<Float8E4M3FNType>(srcTy) ||
                                   llvm::isa<Float8E4M3FNType>(dstTy))) {
      llvm::report_fatal_error("Conversion from/to f8e4m3nv is only supported "
                               "on compute capability >= 89\n");
    }
    auto convDesc = srcMap.lookup(key);
    return {makeConverterFromTIX(
                convDesc.tix, getTypeConverter()->convertType(srcTy),
                getTypeConverter()->convertType(dstTy), convDesc.inVecWidthBits,
                convDesc.outVecWidthBits),
            convDesc.numElements};
  }

  SmallVector<Value> createDestOps(FpToFpOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcElementType = getElementTypeOrSelf(op.getSrc());
    auto dstElementType = getElementTypeOrSelf(op.getResult());
    auto roundingMode = op.getRounding();

    if (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(dstElementType)) {
      assert(roundingMode.has_value() &&
             "Rounding mode must be specified for convertsions to fp8");

      // For now only RTNE is supported for conversions from fp16 to fp8
      if (!srcElementType.isF32() &&
          roundingMode.value() != RoundingMode::RTNE) {
        llvm::report_fatal_error(
            "Unsupported rounding mode for conversion to fp8: " +
            stringifyRoundingMode(roundingMode.value()) + "\n");
      }
    }

    if (srcElementType.isF16() && dstElementType.isF32()) {
      return llvm::to_vector(llvm::map_range(operands[0], [&](Value v) {
        return convertFp16ToFp32(loc, rewriter, v);
      }));
    }

    if ((srcElementType.isBF16() && dstElementType.isF16()) ||
        (srcElementType.isF16() && dstElementType.isBF16())) {
      Value v = LLVM::FPExtOp::create(rewriter, loc, f32_ty, operands[0][0]);
      auto rounding = roundingMode.value_or(RoundingMode::RTNE);
      return {dstElementType.isBF16()
                  ? convertFp32ToBf16(loc, rewriter, v, rounding)
                  : convertFp32ToFp16(loc, rewriter, v, rounding)};
    }

    if (srcElementType.isF32() && dstElementType.isF16()) {
      assert(roundingMode.has_value() &&
             "rounding mode must be specified for fp32->fp16 conversion");
      SmallVector<Value> outVals;
      for (Value v : operands[0]) {
        outVals.push_back(
            convertFp32ToFp16(loc, rewriter, v, roundingMode.value()));
      }
      return outVals;
    }

    if (srcElementType.isF32() && dstElementType.isBF16()) {
      assert(roundingMode.has_value() &&
             "rounding mode must be specified for fp32->bf16 conversion");
      SmallVector<Value> outVals;
      for (Value v : operands[0]) {
        outVals.push_back(
            convertFp32ToBf16(loc, rewriter, v, roundingMode.value()));
      }
      return outVals;
    }

    bool useSoftwareFp8 = computeCapability < 89 &&
                          llvm::isa<Float8E5M2Type>(dstElementType) &&
                          roundingMode == RoundingMode::RTNE;
    bool useFP16IntermediateSrc =
        (srcElementType.isF32() &&
         (!(llvm::isa<Float8E5M2Type>(dstElementType) ||
            (computeCapability >= 89 &&
             llvm::isa<Float8E4M3FNType>(dstElementType))) ||
          roundingMode.value() == RoundingMode::RTZ)) ||
        (useSoftwareFp8 && srcElementType.isBF16());
    // E5M2 widens exactly to FP16, including infinities and NaNs. Rebiasing
    // the exponent by multiplication would turn those into finite values.
    bool e5m2ToBf16 =
        isa<Float8E5M2Type>(srcElementType) && dstElementType.isBF16();
    bool widenFromFp16 = dstElementType.isF32() || e5m2ToBf16;
    Type srcType = useFP16IntermediateSrc ? f16_ty : srcElementType;
    Type dstType = widenFromFp16 ? f16_ty : dstElementType;
    auto [cvtFunc, numElements] =
        getConversionFunc(srcType, dstType, roundingMode);
    SmallVector<Value> inVals;
    for (unsigned i = 0; i < std::min(numElements, operands.size()); i++) {
      inVals.push_back(operands[i][0]);
    }
    if (useFP16IntermediateSrc) {
      for (Value &v : inVals) {
        if (srcElementType.isBF16()) {
          // BF16 is exact in FP16 throughout E5M2's nonzero rounding range.
          v = convertFp32ToFp16(loc, rewriter, b.fpext(f32_ty, v),
                                RoundingMode::RTNE);
        } else {
          v = convertFp32ToFp16(loc, rewriter, v, RoundingMode::RTZ);
        }
      }
    }
    inVals.resize(numElements, b.undef(typeConverter->convertType(srcType)));
    SmallVector<Value> outVals = cvtFunc(loc, rewriter, inVals);
    assert(outVals.size() == inVals.size());
    outVals.resize(std::min(numElements, operands.size()));
    if (widenFromFp16) {
      for (Value &v : outVals) {
        v = convertFp16ToFp32(loc, rewriter, v);
        if (e5m2ToBf16)
          v = convertFp32ToBf16(loc, rewriter, v, RoundingMode::RTNE);
      }
    }
    // Pack values
    return outVals;
  }

private:
  int computeCapability;
};

struct FmaOpConversion
    : ElementwiseOpConversionBase<math::FmaOp, FmaOpConversion> {
  using Base = ElementwiseOpConversionBase<math::FmaOp, FmaOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::FmaOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    std::optional<arith::RoundingMode> rounding = op.getRoundingmode();
    if (!rounding.has_value() ||
        rounding.value() == arith::RoundingMode::to_nearest_even) {
      return {LLVM::FMAOp::create(rewriter, loc, elemTy, operands[0][0],
                                  operands[0][1], operands[0][2])};
    }
    NVVM::FPRoundingMode nvvmRounding;
    switch (rounding.value()) {
    case arith::RoundingMode::toward_zero:
      nvvmRounding = NVVM::FPRoundingMode::RZ;
      break;
    case arith::RoundingMode::downward:
      nvvmRounding = NVVM::FPRoundingMode::RM;
      break;
    case arith::RoundingMode::upward:
      nvvmRounding = NVVM::FPRoundingMode::RP;
      break;
    default:
      return {};
    }
    return {NVVM::FmaOp::create(rewriter, loc, elemTy, operands[0][0],
                                operands[0][1], operands[0][2], nvvmRounding)};
  }
};

struct FDivOpConversion
    : ElementwiseOpConversionBase<arith::DivFOp, FDivOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::DivFOp, FDivOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::DivFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    unsigned bitwidth = getIntOrFloatOrPtrBitWidth(elemTy);
    TIXBuilder builder;
    StringRef tix;
    Type resultTy;
    if (32 == bitwidth) {
      tix = "ppu.div.full.f32";
      resultTy = f32_ty;
    } else if (64 == bitwidth) {
      tix = "ppu.div.rn.f64";
      resultTy = f64_ty;
    } else {
      llvm::report_fatal_error("Unsupported bitwidth");
    }
    auto &div = *builder.create(tix.str());
    auto res = builder.newOperand(resultTy == f32_ty ? "=f" : "=d");
    auto lhs = builder.newOperand(operands[0][0], elemTy == f32_ty ? "f" : "d");
    auto rhs = builder.newOperand(operands[0][1], elemTy == f32_ty ? "f" : "d");
    div(res, lhs, rhs);
    return {builder.launch(rewriter, loc, resultTy, false)};
  }
};

struct PreciseSqrtOpConversion
    : ElementwiseOpConversionBase<PreciseSqrtOp, PreciseSqrtOpConversion> {
  using Base =
      ElementwiseOpConversionBase<PreciseSqrtOp, PreciseSqrtOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(PreciseSqrtOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    TIXBuilder builder;
    auto &sqrt = *builder.create("ppu.sqrt.rn.f32");
    auto res = builder.newOperand("=f");
    auto operand = builder.newOperand(operands[0][0], "f");
    sqrt(res, operand);
    return {builder.launch(rewriter, loc, elemTy, false)};
  }
};

struct PreciseDivFOpConversion
    : ElementwiseOpConversionBase<PreciseDivFOp, PreciseDivFOpConversion> {
  using Base =
      ElementwiseOpConversionBase<PreciseDivFOp, PreciseDivFOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(PreciseDivFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    TIXBuilder builder;
    auto &div = *builder.create("ppu.div.rn.f32");
    auto res = builder.newOperand("=f");
    auto lhs = builder.newOperand(operands[0][0], "f");
    auto rhs = builder.newOperand(operands[0][1], "f");
    div(res, lhs, rhs);
    return {builder.launch(rewriter, loc, elemTy, false)};
  }
};

struct ApproxDivFOpConversion
    : ElementwiseOpConversionBase<ApproxDivFOp, ApproxDivFOpConversion> {
  using Base =
      ElementwiseOpConversionBase<ApproxDivFOp, ApproxDivFOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(ApproxDivFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    TIXBuilder builder;
    auto &div = *builder.create("ppu.div.approx.f32");
    auto res = builder.newOperand("=f");
    auto lhs = builder.newOperand(operands[0][0], "f");
    auto rhs = builder.newOperand(operands[0][1], "f");
    div(res, lhs, rhs);
    return {builder.launch(rewriter, loc, elemTy, false)};
  }
};

// Uses inline tix to convert s8/u8 to bf16, since the
struct SIToFPOpConversion
    : ElementwiseOpConversionBase<arith::SIToFPOp, SIToFPOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::SIToFPOp, SIToFPOpConversion>;
  using Adaptor = typename Base::OpAdaptor;

  explicit SIToFPOpConversion(LLVMTypeConverter &typeConverter,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              int computeCapability,
                              PatternBenefit benefit = patternBenefitDefault)
      : ElementwiseOpConversionBase(typeConverter, axisAnalysisPass, benefit),
        computeCapability(computeCapability) {}

  SmallVector<Value> createDestOps(arith::SIToFPOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    Type inElemTy = getElementTypeOrSelf(op.getIn());
    Type outElemTy = getElementTypeOrSelf(op.getOut());
    if (outElemTy.isBF16() && inElemTy.isInteger(8) && operands.size() >= 4) {
      auto cvtFunc = makeConverterFromTIX(
          computeCapability >= 90 ? S8_to_Bf16_sm90 : S8_to_Bf16,
          getTypeConverter()->convertType(inElemTy),
          getTypeConverter()->convertType(outElemTy));
      SmallVector<Value> inVals = {operands[0][0], operands[1][0],
                                   operands[2][0], operands[3][0]};
      auto outVals = cvtFunc(loc, rewriter, inVals);
      assert(outVals.size() == 4);
      return outVals;
    } else {
      return {LLVM::SIToFPOp::create(rewriter, loc, elemTy, operands[0][0])};
    }
  }

private:
  int computeCapability;
};

struct FPToSIOpConversion
    : ElementwiseOpConversionBase<arith::FPToSIOp, FPToSIOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::FPToSIOp, FPToSIOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::FPToSIOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto inElemTy = getElementTypeOrSelf(op.getIn());
    return {LLVM::FPToSIOp::create(rewriter, loc, elemTy, operands[0][0])};
  }
};

struct ExpOpConversionApprox
    : ElementwiseOpConversionBase<math::ExpOp, ExpOpConversionApprox> {
  using Base = ElementwiseOpConversionBase<math::ExpOp, ExpOpConversionApprox>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::ExpOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    // For non-FP32 input, call __ppu_expf for higher-precision calculation
    if (getIntOrFloatOrPtrBitWidth(elemTy) != 32)
      return {};

    const double log2e = 1.4426950408889634;
    Value prod = b.fmul(f32_ty, operands[0][0], b.f32_val(log2e));

    Type resultTy = operands[0][0].getType();
    StringRef name = "llvm.nvvm.ex2.approx.f32";
    auto callOp =
        LLVM::createLLVMIntrinsicCallOp(rewriter, loc, name, resultTy, {prod});
    return {callOp.getResult(0)};
  }
};

struct ClampFOpConversion
    : ElementwiseOpConversionBase<ClampFOp, ClampFOpConversion> {
  using Base = ElementwiseOpConversionBase<ClampFOp, ClampFOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  explicit ClampFOpConversion(LLVMTypeConverter &typeConverter,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              int computeCapability,
                              PatternBenefit benefit = patternBenefitDefault)
      : ElementwiseOpConversionBase(typeConverter, axisAnalysisPass, benefit),
        computeCapability(computeCapability) {}

  bool isClipPattern(ClampFOp op, Type elemTy) const {
    if (computeCapability < 90 ||
        !(elemTy.isF32() || elemTy.isF16() || elemTy.isBF16())) {
      return false;
    }
    bool xorsignAbsAvailable = true;
    // Pattern matching the sequence of clamp(x, -limit, limit) to generate
    // more efficient TIX code. NOTE: This pattern matching is not general
    // enough, but it is sufficient. We detect only two cases here:
    // 1. where the "-limit" is computed as 0 - limit:
    //   %cst = arith.constant dense<0.000000e+00>
    //   %8 = tt.load %7, %2
    //   %11 = arith.subf %cst, %8
    //   %12 = tt.clamp %5, %11, %8
    // 2. where "-limit" and "limit" are constants.
    //   %cst_6 = arith.constant dense<-6.0000e+00>
    //   %cst_7 = arith.constant dense<6.0000e+00>
    //   %160 = tt.clamp %158, %cst_6, %cst_7
    bool patternFound = false;

    auto getSplatInitializer = [](Value v) -> std::optional<double> {
      if (auto constOp = v.getDefiningOp<arith::ConstantOp>()) {
        if (auto attr = mlir::dyn_cast<DenseTypedElementsAttr>(
                constOp.getValueAttr())) {
          if (attr.isSplat()) {
            return attr.getSplatValue<APFloat>().convertToDouble();
          }
        }
      }
      return std::nullopt;
    };

    if (xorsignAbsAvailable) {
      if (auto subOp = op.getOperand(1).getDefiningOp<arith::SubFOp>()) {
        if (subOp.getOperand(1) == op.getOperand(2)) {
          auto initializer = getSplatInitializer(subOp.getOperand(0));
          if (initializer.has_value() && initializer.value() == 0.0) {
            patternFound = true;
          }
        }
      } else {
        auto initializer1 = getSplatInitializer(op.getOperand(1));
        auto initializer2 = getSplatInitializer(op.getOperand(2));
        if (initializer1.has_value() && initializer2.has_value() &&
            initializer1.value() == -initializer2.value()) {
          patternFound = true;
        }
      }
    }
    return patternFound;
  }

  SmallVector<Value> emitOptimization(ClampFOp op,
                                      ConversionPatternRewriter &rewriter,
                                      Type elemTy,
                                      MultipleOperandsRange operands,
                                      Location loc) const {
    TIXBuilder builder;
    std::string tix = "ppu.min";
    if (op.getPropagateNan() == PropagateNan::ALL) {
      tix += ".NaN";
    }
    tix += ".xorsign.abs";
    if (elemTy.isF32()) {
      tix += ".f32";
    } else if (elemTy.isF16()) {
      tix += ".f16";
    } else if (elemTy.isBF16()) {
      tix += ".bf16";
    }

    auto &minOp = *builder.create(tix);
    auto res = builder.newOperand(elemTy.isF32() ? "=f" : "=h");
    auto lhs = builder.newOperand(operands[0][0], elemTy.isF32() ? "f" : "h");
    auto rhs = builder.newOperand(operands[0][2], elemTy.isF32() ? "f" : "h");
    minOp(res, lhs, rhs);
    return {builder.launch(rewriter, loc, elemTy, false)};
  }

  SmallVector<Value> createDestOps(ClampFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    if (isClipPattern(op, elemTy)) {
      return emitOptimization(op, rewriter, elemTy, operands, loc);
    }
    return {};
  }

private:
  int computeCapability;
};

template <typename TritonOp>
struct OpToExternCallConversion
    : public ElementwiseOpConversionBase<TritonOp,
                                         OpToExternCallConversion<TritonOp>> {
  using Base =
      ElementwiseOpConversionBase<TritonOp, OpToExternCallConversion<TritonOp>>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  explicit OpToExternCallConversion(LLVMTypeConverter &typeConverter,
                                    ModuleAxisInfoAnalysis &axisAnalysisPass,
                                    StringRef externFuncName,
                                    PatternBenefit benefit)
      : Base::ElementwiseOpConversionBase(typeConverter, axisAnalysisPass,
                                          benefit),
        funcName(externFuncName) {}

  SmallVector<Value> createDestOps(TritonOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    Type funcType = getFunctionType(elemTy, operands[0]);
    LLVM::LLVMFuncOp funcOp =
        appendOrGetExternFuncOp(rewriter, op, funcName, funcType);
    return {
        LLVM::createLLVMCallOp(rewriter, loc, funcOp, operands[0]).getResult()};
  }

private:
  StringRef funcName;
};

struct PPUExternElementwiseOpConversion
    : public ElementwiseOpConversionBase<ExternElementwiseOp,
                                         PPUExternElementwiseOpConversion> {
  using Base = ElementwiseOpConversionBase<ExternElementwiseOp,
                                           PPUExternElementwiseOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(ExternElementwiseOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    StringRef funcName = op.getSymbol();
    if (!elemTy.isF32())
      return {};

    if (operands[0].size() == 1 && operands[0][0].getType().isF32() &&
        (funcName == "llvm.nvvm.f2tf32.rn" ||
         funcName == "llvm.nvvm.f2tf32.rna")) {
      TIXBuilder builder;
      auto &cvtOp = *builder.create(funcName == "llvm.nvvm.f2tf32.rn"
                                        ? "cvt.rn.tf32.f32"
                                        : "cvt.rna.tf32.f32");
      auto res = builder.newOperand("=r");
      auto src = builder.newOperand(operands[0][0], "r");
      cvtOp(res, src);
      return {builder.launch(rewriter, loc, elemTy, false)};
    }

    if (operands[0].size() == 2 && operands[0][0].getType().isF32() &&
        operands[0][1].getType().isF32()) {
      StringRef instr;
      if (funcName == "llvm.nvvm.fmin.nan.xorsign.abs.f")
        instr = "min.NaN.xorsign.abs.f32";
      else if (funcName == "llvm.nvvm.fmin.xorsign.abs.f")
        instr = "min.xorsign.abs.f32";
      else if (funcName == "llvm.nvvm.fmax.nan.xorsign.abs.f")
        instr = "max.NaN.xorsign.abs.f32";
      else if (funcName == "llvm.nvvm.fmax.xorsign.abs.f")
        instr = "max.xorsign.abs.f32";
      if (!instr.empty()) {
        TIXBuilder builder;
        auto &mmOp = *builder.create(instr.str());
        auto res = builder.newOperand("=r");
        auto lhs = builder.newOperand(operands[0][0], "r");
        auto rhs = builder.newOperand(operands[0][1], "r");
        mmOp(res, lhs, rhs);
        return {builder.launch(rewriter, loc, elemTy, false)};
      }
    }

    return {};
  }
};
} // namespace
} // namespace gpu

} // namespace mlir::triton

void mlir::triton::ppu::populateElementwiseOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, int computeCapability,
    const TargetInfo &targetInfo, PatternBenefit benefit) {
  using namespace mlir::triton::gpu;

  mlir::triton::populateElementwiseOpToLLVMPatterns(typeConverter, patterns,
                                                    axisInfoAnalysis, benefit);
  patterns.add<PPUExternElementwiseOpConversion>(
      typeConverter, axisInfoAnalysis,
      PatternBenefit(benefit.getBenefit() + 1));

#define POPULATE_OP(SRC_OP, DST_OP)                                            \
  patterns.add<ElementwiseOpConversion<SRC_OP, DST_OP>>(                       \
      typeConverter, axisInfoAnalysis, benefit)

  POPULATE_OP(arith::SubFOp, LLVM::FSubOp);
  POPULATE_OP(arith::AddFOp, LLVM::FAddOp);
  POPULATE_OP(arith::MulFOp, LLVM::FMulOp);

  POPULATE_OP(arith::ExtFOp, LLVM::FPExtOp);
  POPULATE_OP(arith::TruncFOp, LLVM::FPTruncOp);
  POPULATE_OP(arith::UIToFPOp, LLVM::UIToFPOp);
  POPULATE_OP(math::SqrtOp, math::SqrtOp);
  POPULATE_OP(math::RsqrtOp, math::RsqrtOp);

#undef POPULATE_OP

  patterns.add<PreciseSqrtOpConversion>(typeConverter, axisInfoAnalysis,
                                        benefit);
  patterns.add<PreciseDivFOpConversion>(typeConverter, axisInfoAnalysis,
                                        benefit);
  patterns.add<ApproxDivFOpConversion>(typeConverter, axisInfoAnalysis,
                                       benefit);
  patterns.add<FDivOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<FmaOpConversion>(typeConverter, axisInfoAnalysis,
                                benefit.getBenefit() + 1);
  patterns.add<FPToSIOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<SIToFPOpConversion>(typeConverter, axisInfoAnalysis,
                                   computeCapability, benefit);
  patterns.add<FpToFpOpConversion>(typeConverter, axisInfoAnalysis,
                                   computeCapability, benefit);

  // ExpOpConversionApprox will try using ex2.approx if the input type is
  // FP32. For other input types, ExpOpConversionApprox will return failure and
  // ElementwiseOpConversion<math::ExpOp, math::ExpOp> defined below will call
  // __ppu_expf for higher-precision calculation
  patterns.add<ExpOpConversionApprox>(typeConverter, axisInfoAnalysis, benefit);
  bool hwNanPropagationSupported = computeCapability >= 80;
  mlir::triton::populateMinMaxFOpToLLVMPattern(
      typeConverter, patterns, axisInfoAnalysis, hwNanPropagationSupported,
      benefit);
  mlir::triton::populateClampFOpToLLVMPattern(
      typeConverter, patterns, axisInfoAnalysis, targetInfo, benefit);
}

void mlir::triton::ppu::populateClampFOpToLLVMPattern(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, int computeCapability,
    PatternBenefit benefit) {
  using namespace mlir::triton::gpu;

  patterns.add<ClampFOpConversion>(typeConverter, axisInfoAnalysis,
                                   computeCapability, benefit);
}
