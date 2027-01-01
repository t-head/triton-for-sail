#include "ReduceScanCommon.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::triton;

using ::mlir::LLVM::linearize;
using ::mlir::triton::gpu::DistributedEncodingTrait;
using ::mlir::triton::gpu::getOrder;
using ::mlir::triton::gpu::getThreadOrder;
using ::mlir::triton::gpu::getTotalElemsPerThread;

namespace {
struct ReduceOpConversion
    : public ConvertTritonGPUReduceScanToLLVMPattern<triton::ReduceOp> {
public:
  ReduceOpConversion(LLVMTypeConverter &typeConverter,
                     const TargetInfoBase &targetInfo, PatternBenefit benefit)
      : ConvertTritonGPUReduceScanToLLVMPattern<triton::ReduceOp>(typeConverter,
                                                                  benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ReduceOpHelper helper(op);
    assert(helper.isReduceWithinCTA() &&
           "Unexpected srcLayout in ReduceOpConversion");
    Location loc = op->getLoc();

    auto srcValues = unpackInputs(loc, op, adaptor, rewriter);
    std::map<SmallVector<unsigned>, SmallVector<Value>> accs;
    std::map<SmallVector<unsigned>, SmallVector<Value>> indices;
    // First reduce all the values along axis within each thread.
    reduceWithinThreads(helper, srcValues, accs, indices, rewriter);

    // Then reduce across threads within a warp.
    reduceWithinWarps(helper, accs, rewriter);

    if (helper.isWarpSynchronous()) {
      // If all the values to be reduced are within the same warp there is
      // nothing left to do.
      packResults(helper, accs, rewriter);
      return success();
    }

    // Compute a shared memory base per operand.
    bool padSmem = helper.shouldPadScratch();
    auto paddedSmemShape = helper.getPaddedScratchRepShape();

    SmallVector<Value> smemBases = getSmemBases(
        op, product<unsigned>(paddedSmemShape), rewriter, targetInfo);

    storeWarpReduceToSharedMemory(helper, paddedSmemShape, accs, indices,
                                  smemBases, rewriter);

    sync(rewriter, loc, op);

    if (shouldUseSingleBarrierInterWarpReduce(helper, accs.size())) {
      loadAndReduceAcrossWarpsAndPackResult(helper, paddedSmemShape, padSmem,
                                            smemBases, rewriter);
      return success();
    }

    // The second round of shuffle reduction
    //   now the problem size: sizeInterWarps, s1, s2, .. , sn
    //   where sizeInterWarps is 2^m
    //
    // Each thread needs to process:
    //   elemsPerThread = sizeInterWarps * s1 * s2 .. Sn / numThreads
    accumulatePartialReductions(helper, padSmem, smemBases, rewriter);

    // We could avoid this barrier in some of the layouts, however this is not
    // the general case.
    // TODO: optimize the barrier in case the layouts are accepted.
    sync(rewriter, loc, op);

    // set output values
    loadReductionAndPackResult(helper, paddedSmemShape, smemBases, rewriter);

    return success();
  }

private:
  const TargetInfoBase &targetInfo;

  void accumulate(Location loc, ConversionPatternRewriter &rewriter,
                  Region &combineOp, SmallVector<Value> &acc, ValueRange cur,
                  Value pred = {}) const {
    auto results = applyCombineOp(loc, rewriter, combineOp, acc, cur, pred);
    if (acc.size() < results.size()) {
      acc.resize(results.size());
    }
    for (unsigned i = 0; i < acc.size(); ++i) {
      acc[i] = results[i];
    }
  }

  SmallVector<SmallVector<Value>>
  unpackInputs(Location loc, triton::ReduceOp op, OpAdaptor adaptor,
               ConversionPatternRewriter &rewriter) const {
    auto types = op.getInputTypes();
    auto operands = adaptor.getOperands();
    unsigned srcElems = getTotalElemsPerThread(types[0]);
    SmallVector<SmallVector<Value>> srcValues(srcElems);
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto values = unpackLLElements(loc, operands[i], rewriter);

      assert(values.size() == srcValues.size());
      for (unsigned j = 0; j < srcValues.size(); ++j) {
        srcValues[j].push_back(values[j]);
      }
    }
    return srcValues;
  }

  void sync(ConversionPatternRewriter &rewriter, Location loc,
            triton::ReduceOp op) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    b.barrier();
  }

  // Reduce along op axis for elements that are in the same thread. The
  // accumulated value is stored in accs.
  void reduceWithinThreads(
      ReduceOpHelper &helper, SmallVector<SmallVector<Value>> &srcValues,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &indices,
      ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    RankedTensorType operandType = op.getInputTypes()[0];
    // Assumes offsets don't actually depend on type
    SmallVector<SmallVector<unsigned>> offsets =
        emitOffsetForLayout(helper.getSrcLayout(), operandType);

    // Thread X might hold the same input value in two registers.  Get the
    // indices in `offsets` that hold unique values, and only accumulate over
    // those.
    llvm::MapVector<ArrayRef<unsigned>, int> uniqueOffsets;
    for (int i = 0; i < offsets.size(); ++i) {
      uniqueOffsets.insert({offsets[i], i});
    }

    auto *combineOp = &op.getCombineOp();
    auto srcIndices = emitIndices(op.getLoc(), rewriter, targetInfo,
                                  helper.getSrcLayout(), operandType, true);
    // reduce within threads
    for (const auto &[_, i] : uniqueOffsets) {
      SmallVector<unsigned> key = offsets[i];
      key[op.getAxis()] = 0;
      bool isFirst = accs.find(key) == accs.end();
      accumulate(op.getLoc(), rewriter, *combineOp, accs[key], srcValues[i]);
      if (isFirst)
        indices[key] = srcIndices[i];
    }
  }

  // Apply warp reduction across the given number of contiguous lanes using op
  // region and the accumulator values as source.
  void warpReduce(ConversionPatternRewriter &rewriter, Location loc,
                  SmallVector<Value> &acc, triton::ReduceOp op,
                  unsigned numLaneToReduce, unsigned interleave,
                  Value pred = {}) const {
    auto success = targetInfo.warpReduce(rewriter, loc, acc, op,
                                         numLaneToReduce, interleave);
    if (success)
      return;

    for (unsigned N = numLaneToReduce / 2; N > 0; N >>= 1) {
      SmallVector<Value> shfl(acc.size());
      for (unsigned i = 0; i < acc.size(); ++i) {
        shfl[i] = targetInfo.shuffleXor(rewriter, loc, acc[i], N * interleave);
      }
      accumulate(op.getLoc(), rewriter, op.getCombineOp(), acc, shfl, pred);
    }
  }

  // Reduce across threads within each warp.
  void
  reduceWithinWarps(ReduceOpHelper &helper,
                    std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
                    ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    unsigned sizeIntraWarps = helper.getIntraWarpSizeWithUniqueData();
    unsigned threadOffsetOnReductionAxis =
        helper.getThreadOffsetOnReductionAxis();
    for (auto it : accs) {
      const SmallVector<unsigned> &key = it.first;
      SmallVector<Value> &acc = accs[key];
      warpReduce(rewriter, op.getLoc(), acc, op, sizeIntraWarps,
                 threadOffsetOnReductionAxis);
    }
  }

  // Pack the accumulator values and replace the reduce op with the result.
  void packResults(ReduceOpHelper &helper,
                   std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
                   ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    unsigned axis = op.getAxis();
    SmallVector<Value> results(op.getNumOperands());
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      if (auto resultTy =
              dyn_cast<RankedTensorType>(op.getResult()[i].getType())) {
        auto resultLayout = cast<SliceEncodingAttr>(resultTy.getEncoding());
        unsigned resultElems = getTotalElemsPerThread(resultTy);
        SmallVector<SmallVector<unsigned>> resultOffset =
            emitOffsetForLayout(resultLayout, resultTy);
        SmallVector<Value> resultVals;
        for (int j = 0; j < resultElems; j++) {
          auto key = resultOffset[j];
          key.insert(key.begin() + axis, 0);
          resultVals.push_back(accs[key][i]);
        }
        auto layout = triton::gpu::toLinearLayout(resultTy);
        auto outDims = llvm::to_vector(layout.getOutDimNames());
        if (layout.sublayoutIsZero({rewriter.getStringAttr("lane")}, outDims)) {
          for (Value &val : resultVals)
            val = targetInfo.toUniform(rewriter, loc, val);
        }
        results[i] = packLLElements(loc, getTypeConverter(), resultVals,
                                    rewriter, resultTy);
      } else {
        results[i] =
            targetInfo.toUniform(rewriter, loc, accs.begin()->second[i]);
      }
    }
    rewriter.replaceOp(op, results);
  }

  void storeWarpReduceToSharedMemory(
      ReduceOpHelper &helper, SmallVector<unsigned> smemShape,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &indices,
      SmallVector<Value> &smemBases,
      ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcLayout =
        mlir::cast<DistributedEncodingTrait>(helper.getSrcLayout());
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    unsigned axis = op.getAxis();

    // Lezcano: We should move all the shared memory logic to use LLs natively
    auto srcShape = helper.getSrcShape();
    auto kLane = rewriter.getStringAttr("lane");
    auto [multiDimLaneId, isRepresentativeLane] =
        delinearize(rewriter, loc, srcLayout, srcShape, kLane, laneId);
    auto kWarp = rewriter.getStringAttr("warp");
    auto [multiDimWarpId, isRepresentativeWarp] =
        delinearize(rewriter, loc, srcLayout, srcShape, kWarp, warpId);

    Value laneIdAxis = multiDimLaneId[axis];
    Value laneZero = b.icmp_eq(laneIdAxis, b.i32_val(0));
    Value write =
        b.and_(b.and_(isRepresentativeLane, isRepresentativeWarp), laneZero);

    Value warpIdAxis = multiDimWarpId[axis];

    auto smemOrder = helper.getOrderWithAxisAtBeginning();
    for (auto it : accs) {
      const SmallVector<unsigned> &key = it.first;
      SmallVector<Value> &acc = it.second;

      SmallVector<Value> writeIdx = indices[key];
      writeIdx[axis] = warpIdAxis;
      Value writeOffset =
          linearize(rewriter, loc, writeIdx, smemShape, smemOrder);
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        Value writePtr =
            b.gep(smemBases[i].getType(), elemTy, smemBases[i], writeOffset);
        targetInfo.storeShared(rewriter, loc, writePtr, acc[i], write);
      }
    }
  }

  // Compute the linearized shared-memory offset (with `axis == 0`) for a
  // single output element of a ranked-tensor reduction result.
  Value computeSmemReadOffset(Location loc, ConversionPatternRewriter &rewriter,
                              unsigned axis, ArrayRef<Value> resultIdxVals,
                              ArrayRef<int64_t> resultShape,
                              ArrayRef<unsigned> smemShape,
                              ArrayRef<unsigned> smemOrder) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    SmallVector<Value> readIdx(resultIdxVals.begin(), resultIdxVals.end());
    readIdx.insert(readIdx.begin() + axis, b.i32_val(0));
    for (size_t resultIdx = 0, resultDim = resultShape.size();
         resultIdx < resultDim; ++resultIdx) {
      unsigned smemIdx = resultIdx < axis ? resultIdx : resultIdx + 1;
      if (resultShape[resultIdx] > static_cast<int64_t>(smemShape[smemIdx])) {
        // When srcShape smaller than src sizePerThread, only srcShape
        // elements is accumulated in smem. Modulo smemShape effectively
        // replicates srcShape elements to src sizePerThread.
        readIdx[smemIdx] =
            b.urem(readIdx[smemIdx], b.i32_val(smemShape[smemIdx]));
      }
    }
    return linearize(rewriter, loc, readIdx, smemShape, smemOrder);
  }

  // Decide whether inter-warp reduction can avoid the second CTA barrier and
  // shared-memory write-back by having every thread directly load all
  // `sizeInterWarps` warp partial results for its output element(s) and combine
  // them in registers.
  bool shouldUseSingleBarrierInterWarpReduce(ReduceOpHelper &helper,
                                             size_t uniqueResultElems) const {
    constexpr unsigned kMaxInterWarps = 8;
    constexpr uint64_t kMaxPartialLoadsPerThread = 64;
    constexpr unsigned kMaxCombineOps = 16;

    unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
    if (sizeInterWarps <= 1 || sizeInterWarps > kMaxInterWarps ||
        !llvm::isPowerOf2_32(sizeInterWarps))
      return false;

    triton::ReduceOp op = helper.getOperation();
    Region &combineOp = op.getCombineOp();
    if (!combineOp.hasOneBlock())
      return false;

    Block &combineBlock = combineOp.front();
    unsigned numCombineOps = 0;
    for (Operation &nestedOp : combineBlock) {
      if (nestedOp.getNumRegions() > 0)
        return false;

      // Require the combiner to be closed over CTA-uniform values: every
      // operand must be defined inside the combiner block or be a compile-time
      // constant (rejecting captured runtime values that may be lane- or
      // warp-dependent).
      for (Value operand : nestedOp.getOperands()) {
        if (operand.getParentBlock() != &combineBlock &&
            !matchPattern(operand, m_Constant()))
          return false;
      }

      if (isa<triton::ReduceReturnOp>(nestedOp))
        continue;

      // Restrict combiner ops to pure value-only ops whose results depend
      // solely on their operands (rejecting pure but thread/warp-dependent
      // intrinsics such as thread/warp ID queries or inline assembly).
      if (!isPure(&nestedOp))
        return false;
      bool isUniformValueOp =
          isa_and_nonnull<arith::ArithDialect, math::MathDialect>(
              nestedOp.getDialect()) ||
          isa<triton::BitcastOp, triton::FpToFpOp, triton::ClampFOp,
              triton::PreciseSqrtOp, triton::PreciseDivFOp,
              triton::MulhiUIOp>(&nestedOp);
      if (!isUniformValueOp)
        return false;

      ++numCombineOps;
    }
    if (numCombineOps > kMaxCombineOps)
      return false;

    // Bound per-thread shared-memory loads and register combine ops to avoid
    // code bloat when a thread owns many output elements.
    uint64_t partialLoads = static_cast<uint64_t>(uniqueResultElems) *
                            sizeInterWarps * op.getNumOperands();
    return partialLoads <= kMaxPartialLoadsPerThread;
  }

  // Load `sizeInterWarps` contiguous warp-partial values starting at `basePtr`.
  // Because `smemOrder[0] == axis` and `basePtr` corresponds to `axis == 0`,
  // the `sizeInterWarps` partials are contiguous and aligned to
  // `vec * sizeof(elemTy)` whenever `allocOffset` is aligned and the scratch
  // stride is not padded to an odd (`sizeInterWarps + 1`) stride.
  SmallVector<Value> loadWarpPartials(Location loc,
                                      ConversionPatternRewriter &rewriter,
                                      Value basePtr, Type elemTy,
                                      unsigned sizeInterWarps,
                                      uint64_t allocOffset,
                                      bool padSmem) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    unsigned elemBitwidth =
        elemTy.isIntOrFloat() ? elemTy.getIntOrFloatBitWidth() : 0;
    unsigned vec = 1;
    if (!padSmem && elemBitwidth >= 8 && elemBitwidth <= 64 &&
        llvm::isPowerOf2_32(elemBitwidth)) {
      vec = std::min<unsigned>(sizeInterWarps, 128 / elemBitwidth);
      while (vec > 1 && (allocOffset % (vec * (elemBitwidth / 8)) != 0))
        vec >>= 1;
    }

    SmallVector<Value> vals;
    vals.reserve(sizeInterWarps);
    for (unsigned w = 0; w < sizeInterWarps; w += vec) {
      Value ptr =
          w == 0 ? basePtr
                 : b.gep(basePtr.getType(), elemTy, basePtr, b.i32_val(w));
      if (vec > 1) {
        Value vecVal = targetInfo.loadShared(rewriter, loc, ptr,
                                             vec_ty(elemTy, vec),
                                             /*pred=*/b.true_val());
        llvm::append_range(vals, unpackLLVector(loc, vecVal, rewriter));
      } else {
        vals.push_back(b.load(elemTy, ptr));
      }
    }
    return vals;
  }

  // Load `sizeInterWarps` warp partials for every operand at `baseOffset`
  // (where `axis == 0`) and reduce them in registers via a balanced strided
  // binary tree matching the butterfly shuffle pairing order.
  SmallVector<Value>
  loadAndReduceElementFromShared(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 triton::ReduceOp op,
                                 SmallVector<Value> &smemBases,
                                 Value baseOffset, unsigned sizeInterWarps,
                                 uint64_t allocOffset, bool padSmem) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    unsigned numOperands = op.getNumOperands();

    SmallVector<SmallVector<Value>> partials(sizeInterWarps,
                                             SmallVector<Value>(numOperands));
    for (unsigned i = 0; i < numOperands; ++i) {
      auto elemTy = getElementType(op, i);
      Value basePtr =
          baseOffset
              ? b.gep(smemBases[i].getType(), elemTy, smemBases[i], baseOffset)
              : smemBases[i];
      SmallVector<Value> warpVals = loadWarpPartials(
          loc, rewriter, basePtr, elemTy, sizeInterWarps, allocOffset, padSmem);
      for (unsigned w = 0; w < sizeInterWarps; ++w)
        partials[w][i] = warpVals[w];
    }

    for (unsigned step = sizeInterWarps / 2; step > 0; step >>= 1) {
      for (unsigned k = 0; k < step; ++k) {
        accumulate(loc, rewriter, op.getCombineOp(), partials[k],
                   partials[k + step]);
      }
    }

    return partials[0];
  }

  // Single-barrier inter-warp reduction: after the CTA barrier following
  // `storeWarpReduceToSharedMemory`, each thread loads all `sizeInterWarps`
  // warp partial results for its output element(s) directly from shared memory
  // and combines them in registers.
  void loadAndReduceAcrossWarpsAndPackResult(
      ReduceOpHelper &helper, SmallVector<unsigned> smemShape, bool padSmem,
      SmallVector<Value> &smemBases,
      ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    unsigned axis = op.getAxis();
    unsigned numOperands = op.getNumOperands();
    unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
    auto smemOrder = helper.getOrderWithAxisAtBeginning();
    uint64_t allocOffset = 0;
    if (auto offsetAttr = op->getAttrOfType<IntegerAttr>("allocation.offset"))
      allocOffset = offsetAttr.getValue().getZExtValue();

    if (auto resultTy0 =
            dyn_cast<RankedTensorType>(op.getResult()[0].getType())) {
      // nd-tensor where n >= 1. All results share the same shape and encoding.
      auto resultLayout = cast<SliceEncodingAttr>(resultTy0.getEncoding());
      unsigned resultElems = getTotalElemsPerThread(resultTy0);
      auto resultOffsets = emitOffsetForLayout(resultLayout, resultTy0);
      auto resultIndices = emitIndices(loc, rewriter, targetInfo, resultLayout,
                                       resultTy0, /*withCTAOffset=*/true);
      auto resultShape = resultTy0.getShape();
      assert(resultIndices.size() == resultElems);
      assert(resultOffsets.size() == resultElems);

      SmallVector<SmallVector<Value>> resultVals(
          numOperands, SmallVector<Value>(resultElems));
      // Deduplicate broadcasted registers within a thread so we only load and
      // combine once per unique output element.
      std::map<SmallVector<unsigned>, SmallVector<Value>> computedByOffset;

      for (size_t j = 0; j < resultElems; ++j) {
        auto it = computedByOffset.find(resultOffsets[j]);
        if (it == computedByOffset.end()) {
          Value readOffset =
              computeSmemReadOffset(loc, rewriter, axis, resultIndices[j],
                                    resultShape, smemShape, smemOrder);
          SmallVector<Value> reduced = loadAndReduceElementFromShared(
              loc, rewriter, op, smemBases, readOffset, sizeInterWarps,
              allocOffset, padSmem);
          it = computedByOffset.emplace(resultOffsets[j], std::move(reduced))
                   .first;
        }
        for (unsigned i = 0; i < numOperands; ++i)
          resultVals[i][j] = it->second[i];
      }

      SmallVector<Value> results(numOperands);
      for (unsigned i = 0; i < numOperands; ++i) {
        auto resultTy = cast<RankedTensorType>(op.getResult()[i].getType());
        results[i] = packLLElements(loc, getTypeConverter(), resultVals[i],
                                    rewriter, resultTy);
      }
      rewriter.replaceOp(op, results);
    } else {
      // 0d-tensor -> scalar
      SmallVector<Value> results = loadAndReduceElementFromShared(
          loc, rewriter, op, smemBases, /*baseOffset=*/Value(), sizeInterWarps,
          allocOffset, padSmem);
      rewriter.replaceOp(op, results);
    }
  }

  // Load the reduction of each warp and accumulate them to a final value and
  // store back to shared memory.
  void accumulatePartialReductions(ReduceOpHelper &helper, bool padSmem,
                                   SmallVector<Value> &smemBases,
                                   ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    auto smemShape = helper.getScratchRepShape();
    unsigned elems = product<unsigned>(smemShape);
    unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto mod = op->getParentOfType<ModuleOp>();
    int numLanes = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
    int numWarps = triton::gpu::lookupNumWarps(op);
    int numThreads = numLanes * numWarps;

    Value threadId = getThreadId(rewriter, loc);
    Value warpSize = b.i32_val(numLanes);
    Value laneId = b.urem(threadId, warpSize);
    Value zero = b.i32_val(0);

    unsigned elemsPerThread = std::max<unsigned>(elems / numThreads, 1);
    Value threadIsNeeded = b.icmp_slt(threadId, b.i32_val(elems));
    unsigned log2W = padSmem ? llvm::Log2_32(sizeInterWarps) : 0;
    Value readOffset = threadId;
    for (unsigned round = 0; round < elemsPerThread; ++round) {
      Value smemOffset =
          padSmem ? b.add(readOffset, b.lshr(readOffset, b.i32_val(log2W)))
                  : readOffset;
      SmallVector<Value> acc(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        Value readPtr =
            b.gep(smemBases[i].getType(), elemTy, smemBases[i], smemOffset);
        acc[i] = targetInfo.loadShared(rewriter, loc, readPtr, elemTy,
                                       threadIsNeeded);
      }
      warpReduce(rewriter, loc, acc, op, sizeInterWarps, 1 /* interleave */,
                 threadIsNeeded);
      // only the first thread in each sizeInterWarps is writing
      SmallVector<Value> writePtrs(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        writePtrs[i] =
            b.gep(smemBases[i].getType(), elemTy, smemBases[i], smemOffset);
      }

      Value laneIdModSizeInterWarps = b.urem(laneId, b.i32_val(sizeInterWarps));
      Value laneIdModSizeInterWarpsIsZero =
          b.icmp_eq(laneIdModSizeInterWarps, zero);
      Value pred = b.and_(threadIsNeeded, laneIdModSizeInterWarpsIsZero);

      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        targetInfo.storeShared(rewriter, loc, writePtrs[i], acc[i], pred);
      }

      if (round != elemsPerThread - 1) {
        readOffset = b.add(readOffset, b.i32_val(numThreads));
      }
    }
  }

  // Load the final reduction from shared memory and replace the reduce result
  // with it.
  void loadReductionAndPackResult(ReduceOpHelper &helper,
                                  SmallVector<unsigned> smemShape,
                                  SmallVector<Value> &smemBases,
                                  ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcLayout = helper.getSrcLayout();
    auto axis = op.getAxis();
    auto smemOrder = helper.getOrderWithAxisAtBeginning();
    SmallVector<Value> results(op.getNumOperands());
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto elemTy = getElementType(op, i);
      if (auto resultTy =
              dyn_cast<RankedTensorType>(op.getResult()[i].getType())) {
        // nd-tensor where n >= 1
        auto resultLayout = cast<SliceEncodingAttr>(resultTy.getEncoding());
        unsigned resultElems = getTotalElemsPerThread(resultTy);
        auto resultIndices = emitIndices(loc, rewriter, targetInfo,
                                         resultLayout, resultTy, true);
        auto resultShape = resultTy.getShape();
        assert(resultIndices.size() == resultElems);

        SmallVector<Value> resultVals(resultElems);
        for (size_t j = 0; j < resultElems; ++j) {
          Value readOffset =
              computeSmemReadOffset(loc, rewriter, axis, resultIndices[j],
                                    resultShape, smemShape, smemOrder);
          Value readPtr =
              b.gep(smemBases[i].getType(), elemTy, smemBases[i], readOffset);
          resultVals[j] = b.load(elemTy, readPtr);
        }

        auto layout = triton::gpu::toLinearLayout(resultTy);
        auto outDims = llvm::to_vector(layout.getOutDimNames());
        if (layout.sublayoutIsZero({rewriter.getStringAttr("lane")}, outDims)) {
          for (Value &val : resultVals)
            val = targetInfo.toUniform(rewriter, loc, val);
        }
        results[i] = packLLElements(loc, getTypeConverter(), resultVals,
                                    rewriter, resultTy);
      } else {
        // 0d-tensor -> scalar
        Value result = b.load(elemTy, smemBases[i]);
        results[i] = targetInfo.toUniform(rewriter, loc, result);
      }
    }
    rewriter.replaceOp(op, results);
  }
};
} // namespace

void mlir::triton::populateReduceOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfoBase &targetInfo, PatternBenefit benefit) {
  patterns.add<ReduceOpConversion>(typeConverter, targetInfo, benefit);
}
