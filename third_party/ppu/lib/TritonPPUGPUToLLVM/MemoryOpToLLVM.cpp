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
#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "TritonPPUGPUToLLVM/SharedReaderPlan.h"
#include "TritonPPUGPUToLLVM/TIXAsmFormat.h"
#include "Utility.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include <array>
#include <limits>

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
    const ppu::TargetInfo &targetInfo, const LLVMTypeConverter *typeConverter,
    int32_t readerPlan = 0) {
  bool isStore = !vals.empty();

  // Remove broadcasting from regLayout
  auto removeBroadcast = actionRemoveBroadcastedRegs(regLayout);
  if (!removeBroadcast.isIdentity()) {
    if (isStore) {
      auto newRegLayout = removeBroadcast.apply(regLayout);
      vals = removeBroadcast.apply(vals);
      return lowerLdStMatrix(loc, newRegLayout, memDescType, vals, smemObj,
                             rewriter, targetInfo, typeConverter, readerPlan);
    } else {
      auto newRegLayout = removeBroadcast.apply(regLayout);
      auto result =
          lowerLdStMatrix(loc, newRegLayout, memDescType, vals, smemObj,
                          rewriter, targetInfo, typeConverter, readerPlan);
      if (succeeded(result)) {
        vals = broadcastAs(vals, regLayout);
      }
      return result;
    }
  }
  if (isa<PaddedSharedEncodingAttr>(memDescType.getEncoding())) {
    return failure();
  }
  if (!isStore && targetInfo.getComputeCapability() == 89 && readerPlan == 0) {
    auto reg = StringAttr::get(loc.getContext(), "register");
    unsigned bits = getIntOrFloatOrPtrBitWidth(memDescType.getElementType());
    unsigned firstWord = bits <= 32 ? llvm::Log2_32(32 / bits) : 0;
    auto &bases = regLayout.getBases().find(reg)->second;
    if (bits <= 32 && bases.size() > firstWord + 1) {
      auto axis = [](ArrayRef<int32_t> basis) {
        int result = -1;
        for (auto [dim, value] : llvm::enumerate(basis))
          if (value) {
            if (result >= 0)
              return -1;
            result = dim;
          }
        return result;
      };
      int firstAxis = axis(bases[firstWord]);
      int secondAxis = axis(bases[firstWord + 1]);
      if (secondAxis >= 0 && firstAxis > secondAxis) {
        SmallVector<size_t> order;
        for (unsigned i = 0; i < bases.size(); ++i)
          order.push_back(i);
        std::swap(order[firstWord], order[firstWord + 1]);
        ColumnAction group(order, reg, bases.size());
        auto result =
            lowerLdStMatrix(loc, group.apply(regLayout), memDescType, vals,
                            smemObj, rewriter, targetInfo, typeConverter, 1);
        if (succeeded(result)) {
          vals = group.inverse().apply(vals);
          return result;
        }
      }
    }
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
        llvmElemTy, rewriter, targetInfo,
        !isStore && targetInfo.getComputeCapability() == 89);
    if (succeeded(result)) {
      return result;
    }
  }
  return failure();
}

struct PPUBulkMatrixPlan {
  unsigned swizzleBytes;
  bool transpose;
  unsigned lbo;
  unsigned sbo;
  std::array<unsigned, 4> resultWords;
};

int64_t swizzlePPUMatrixOffset(int64_t offset, unsigned swizzleBytes) {
  return offset ^ (((offset >> 7) & (swizzleBytes / 16 - 1)) << 4);
}

std::optional<PPUBulkMatrixPlan> validatePPUBulkMatrixPacket(
    const LinearLayout &addresses, unsigned firstReg, unsigned elemBytes,
    uint64_t affineMaskBytes, unsigned alignment, bool transpose,
    unsigned swizzleBytes, std::array<unsigned, 4> permutation) {
  if (alignment < swizzleBytes || (transpose && elemBytes == 1))
    return std::nullopt;
  auto *ctx = (*addresses.getInDimNames().begin()).getContext();
  auto reg = StringAttr::get(ctx, "register");
  auto lane = StringAttr::get(ctx, "lane");
  auto warp = StringAttr::get(ctx, "warp");
  unsigned elementsPerWord = 4 / elemBytes;
  auto address = [&](unsigned word, unsigned laneId, unsigned warpId,
                     unsigned element = 0) -> int64_t {
    unsigned registerId = firstReg + word * elementsPerWord + element;
    auto point = addresses.apply({{reg, int32_t(registerId)},
                                  {lane, int32_t(laneId)},
                                  {warp, int32_t(warpId)}});
    return int64_t(point[0].second) * elemBytes;
  };
  int64_t base = address(permutation[0], 0, 0);
  int64_t frame = base & -int64_t(swizzleBytes);
  int64_t column = base - frame;
  int64_t heads[4] = {};
  for (unsigned word = 0; word < 4; ++word) {
    int64_t offset = address(permutation[word], 0, 0) - frame;
    if (offset < 0)
      return std::nullopt;
    heads[word] = swizzlePPUMatrixOffset(offset, swizzleBytes) - column;
    if (heads[word] < 0 || heads[word] % 16 != 0)
      return std::nullopt;
  }
  if (heads[0] != 0 || heads[3] != heads[1] + heads[2])
    return std::nullopt;
  uint64_t packetMask = 0;
  uint64_t columnMask = 0;
  for (unsigned warpId = 0; warpId < addresses.getInDimSize(warp); ++warpId) {
    int64_t warpBase = address(permutation[0], 0, warpId);
    int64_t warpFrame = warpBase & -int64_t(swizzleBytes);
    int64_t warpColumn = warpBase - warpFrame;
    for (unsigned word = 0; word < 4; ++word) {
      for (unsigned laneId = 0; laneId < 32; ++laneId) {
        for (unsigned h = 0; h < elementsPerWord; ++h) {
          int64_t offset;
          if (transpose && elemBytes == 4) {
            offset = (laneId % 4 + 4 * (word / 2)) * swizzleBytes +
                     (laneId / 4 + 8 * (word % 2)) * 4;
          } else {
            unsigned row = transpose ? 2 * (laneId % 4) + h : laneId / 4;
            unsigned col =
                transpose ? 2 * (laneId / 4) : 4 * (laneId % 4) + h * elemBytes;
            offset = heads[word] + row * swizzleBytes + col;
          }
          int64_t expected = warpFrame + swizzlePPUMatrixOffset(
                                             warpColumn + offset, swizzleBytes);
          int64_t actual = address(permutation[word], laneId, warpId, h);
          if (expected != actual)
            return std::nullopt;
          packetMask |= actual ^ warpBase;
          columnMask |= offset & (swizzleBytes - 1);
        }
      }
    }
  }
  // Subview origins may change column phase, but cannot cut a packet.
  if ((affineMaskBytes & columnMask) ||
      (affineMaskBytes & packetMask & ~uint64_t(swizzleBytes - 1)))
    return std::nullopt;
  unsigned lbo = heads[2] / 16;
  unsigned sbo = heads[1] / 16;
  if (transpose && elemBytes == 4) {
    lbo = swizzleBytes == 128 ? 512 : 1;
    sbo = 32;
  }
  return PPUBulkMatrixPlan{swizzleBytes, transpose, lbo, sbo, permutation};
}

std::optional<PPUBulkMatrixPlan>
matchPPUBulkMatrixPacket(const LinearLayout &addresses, unsigned firstReg,
                         unsigned elemBytes, uint64_t affineMaskBytes,
                         unsigned alignment, unsigned contiguousDim,
                         int32_t readerPlan) {
  for (bool transpose : {false, true}) {
    for (unsigned swizzleBytes : {128u, 64u}) {
      std::array<unsigned, 4> permutation = {0, 1, 2, 3};
      do {
        auto plan = validatePPUBulkMatrixPacket(
            addresses, firstReg, elemBytes, affineMaskBytes, alignment,
            transpose, swizzleBytes, permutation);
        if (!plan)
          continue;
        auto swapped = permutation;
        std::swap(swapped[1], swapped[2]);
        auto alternate = validatePPUBulkMatrixPacket(
            addresses, firstReg, elemBytes, affineMaskBytes, alignment,
            transpose, swizzleBytes, swapped);
        if (!alternate)
          return plan;
        bool legacyPacket = (plan->lbo == 1 && plan->sbo == swizzleBytes / 2) ||
                            (plan->sbo == 1 && plan->lbo == swizzleBytes / 2);
        if (elemBytes < 4 && legacyPacket) {
          bool preferWideLbo = !transpose && contiguousDim == 0;
          if (preferWideLbo ? plan->lbo < plan->sbo : plan->lbo > plan->sbo)
            std::swap(plan, alternate);
        }
        return readerPlan == 0 ? plan : alternate;
      } while (std::next_permutation(permutation.begin(), permutation.end()));
    }
  }
  return std::nullopt;
}

struct PPUSharedBulkReadPlan {
  LinearLayout addresses;
  SmallVector<PPUBulkMatrixPlan> packets;
  std::optional<LinearLayout> routing;
  unsigned alignment;
};

std::optional<LinearLayout> packedPPUReadRouting(const LinearLayout &routing,
                                                 unsigned elementsPerWord) {
  auto *ctx = (*routing.getInDimNames().begin()).getContext();
  auto reg = StringAttr::get(ctx, "register");
  unsigned lowBits = llvm::Log2_32(elementsPerWord);
  if (routing.getInDimSize(reg) < elementsPerWord)
    return std::nullopt;
  unsigned lowMask = elementsPerWord - 1;
  for (auto dim : routing.getInDimNames()) {
    for (unsigned bit = 0; bit < routing.getInDimSizeLog2(dim); ++bit) {
      if (dim == reg && bit < lowBits) {
        if (routing.getBasis(dim, bit, reg) != (1 << bit))
          return std::nullopt;
        for (auto out : routing.getOutDimNames())
          if (out != reg && routing.getBasis(dim, bit, out))
            return std::nullopt;
      } else if (routing.getBasis(dim, bit, reg) & lowMask) {
        return std::nullopt;
      }
    }
  }
  auto bases = routing.getBases();
  unsigned out = routing.getOutDimIndex(reg);
  for (auto &entry : bases)
    for (auto &basis : entry.second)
      basis[out] >>= lowBits;
  bases[reg].erase(bases[reg].begin(), bases[reg].begin() + lowBits);
  auto outputs = routing.getOutDims();
  outputs[out].second /= elementsPerWord;
  return LinearLayout(std::move(bases), std::move(outputs), false);
}

bool isCheapPPUBulkRead(const PPUSharedBulkReadPlan &plan,
                        unsigned originalRegisters, unsigned knownAlignment) {
  if (knownAlignment < plan.alignment)
    return false;
  if (plan.addresses.getInDimSize(StringAttr::get(
          (*plan.addresses.getInDimNames().begin()).getContext(), "register")) >
      originalRegisters)
    return false;
  if (!plan.routing)
    return true;
  auto actions = decomposeWarpLocalRouting(*plan.routing);
  unsigned bits = llvm::Log2_32(originalRegisters);
  return llvm::all_of(*actions, [&](auto &action) {
    return action.targetBit < bits && action.controlBit < bits;
  });
}

std::optional<PPUSharedBulkReadPlan>
planPPUSharedBulkRead(const LinearLayout &addresses, unsigned elemBytes,
                      uint64_t affineMask, unsigned alignment,
                      unsigned contiguousDim, int32_t readerPlan,
                      bool expandFootprint = false) {
  auto *ctx = (*addresses.getInDimNames().begin()).getContext();
  auto reg = StringAttr::get(ctx, "register");
  auto lane = StringAttr::get(ctx, "lane");
  auto warp = StringAttr::get(ctx, "warp");
  unsigned step = 16 / elemBytes;
  if (addresses.getInDimSize(lane) != 32 || addresses.getInDimSize(reg) % step)
    return std::nullopt;

  SmallVector<PPUBulkMatrixPlan> direct;
  for (unsigned i = 0; i < addresses.getInDimSize(reg); i += step) {
    auto packet = matchPPUBulkMatrixPacket(addresses, i, elemBytes, affineMask,
                                           std::max(alignment, 128u),
                                           contiguousDim, readerPlan);
    if (!packet) {
      direct.clear();
      break;
    }
    direct.push_back(*packet);
  }
  if (!direct.empty()) {
    unsigned requiredAlignment = 0;
    for (auto &packet : direct)
      requiredAlignment = std::max(requiredAlignment, packet.swizzleBytes);
    return PPUSharedBulkReadPlan{addresses, std::move(direct), std::nullopt,
                                 requiredAlignment};
  }

  auto reduce = [](uint32_t value, ArrayRef<uint32_t> pivots) {
    for (int bit = 30; bit >= 0; --bit)
      if (value & (uint32_t(1) << bit))
        value ^= pivots[bit];
    return value;
  };
  SmallVector<uint32_t> sourcePivots(31, 0);
  unsigned sourceRank = 0;
  SmallVector<StringAttr> spanDimensions{reg, lane};
  if (expandFootprint)
    spanDimensions.push_back(warp);
  for (auto dim : spanDimensions) {
    for (auto &basis : addresses.getBases().lookup(dim)) {
      uint64_t value = uint64_t(basis[0]) * elemBytes;
      if (value >= (uint64_t(1) << 31))
        return std::nullopt;
      uint32_t reduced = reduce(value, sourcePivots);
      if (reduced) {
        sourcePivots[llvm::Log2_32(reduced)] = reduced;
        ++sourceRank;
      }
    }
  }
  if (sourceRank < addresses.getInDimSizeLog2(reg) + 5)
    return std::nullopt;
  LinearLayout destination = addresses;
  if (expandFootprint) {
    SmallVector<uint32_t> pivots(31, 0);
    auto bases = addresses.getBases();
    for (auto dim : {reg, lane})
      for (auto &basis : bases.lookup(dim)) {
        uint32_t value = reduce(basis[0] * elemBytes, pivots);
        if (value)
          pivots[llvm::Log2_32(value)] = value;
      }
    for (auto &basis : bases.lookup(warp)) {
      uint32_t value = reduce(basis[0] * elemBytes, pivots);
      if (value) {
        pivots[llvm::Log2_32(value)] = value;
        bases[reg].push_back(basis);
      }
    }
    destination = LinearLayout(std::move(bases), addresses.getOutDims(), false);
  }

  std::optional<PPUSharedBulkReadPlan> best;
  std::optional<PPUSharedBulkReadPlan> alternate;
  unsigned bestCost = std::numeric_limits<unsigned>::max();
  unsigned alternateCost = std::numeric_limits<unsigned>::max();
  for (bool transpose : {false, true}) {
    if (transpose && elemBytes == 1)
      continue;
    for (unsigned width : {128u, 64u}) {
      SmallVector<unsigned> heads;
      for (unsigned bit = 4; bit < 31; ++bit)
        if (reduce(swizzlePPUMatrixOffset(uint32_t(1) << bit, width),
                   sourcePivots) == 0)
          heads.push_back(uint32_t(1) << bit);
      for (auto dim : {reg, lane}) {
        for (auto &basis : addresses.getBases().lookup(dim)) {
          unsigned raw = swizzlePPUMatrixOffset(basis[0] * elemBytes, width);
          if (raw && raw % 16 == 0 && !llvm::is_contained(heads, raw))
            heads.push_back(raw);
        }
      }
      unsigned accepted = 0;
      for (unsigned h1 : heads) {
        for (unsigned h2 : heads) {
          if (transpose && elemBytes == 4 && (h1 != 32 || h2 != 4 * width))
            continue;
          SmallVector<uint32_t> pivots(31, 0);
          SmallVector<uint32_t> registers;
          SmallVector<uint32_t> lanes;
          bool valid = true;
          auto append = [&](uint32_t raw, SmallVector<uint32_t> &bases) {
            uint32_t physical = swizzlePPUMatrixOffset(raw, width);
            uint32_t reduced = reduce(physical, pivots);
            if (!reduced || reduce(physical, sourcePivots)) {
              valid = false;
              return;
            }
            pivots[llvm::Log2_32(reduced)] = reduced;
            bases.push_back(physical);
          };
          if (transpose && elemBytes == 4) {
            append(h1, registers);
            append(h2, registers);
            for (unsigned raw : {width, 2 * width, 4u, 8u, 16u})
              append(raw, lanes);
          } else {
            for (unsigned h = elemBytes; h < 4; h *= 2)
              append(transpose ? (h / elemBytes) * width : h, registers);
            append(h1, registers);
            append(h2, registers);
            for (unsigned raw :
                 transpose
                     ? SmallVector<unsigned>{2 * width, 4 * width, 2, 4, 8}
                     : SmallVector<unsigned>{4, 8, width, 2 * width, 4 * width})
              append(raw, lanes);
          }
          if (!valid)
            continue;
          auto complete = [&](uint32_t physical) {
            if (registers.size() + lanes.size() >= sourceRank ||
                reduce(physical, sourcePivots))
              return;
            uint32_t reduced = reduce(physical, pivots);
            if (!reduced)
              return;
            pivots[llvm::Log2_32(reduced)] = reduced;
            registers.push_back(physical);
          };
          for (unsigned bit = 0; bit < 31; ++bit)
            complete(uint32_t(1) << bit);
          for (auto dim : spanDimensions)
            for (auto &basis : addresses.getBases().lookup(dim))
              complete(basis[0] * elemBytes);
          if (registers.size() != destination.getInDimSizeLog2(reg))
            continue;
          LinearLayout::BasesT bases;
          for (uint32_t value : registers)
            bases[reg].push_back({int32_t(value / elemBytes)});
          for (uint32_t value : lanes)
            bases[lane].push_back({int32_t(value / elemBytes)});
          bases[warp] = addresses.getBases().lookup(warp);
          if (expandFootprint)
            for (auto &basis : bases[warp])
              basis[0] = 0;
          LinearLayout hardware(std::move(bases), addresses.getOutDims(),
                                false);
          auto routing = invertAndComposeLocal(hardware, destination, {warp});
          if (routing.compose(hardware) != destination)
            continue;
          auto actions = decomposeWarpLocalRouting(routing);
          if (!actions)
            continue;
          SmallVector<PPUBulkMatrixPlan> packets;
          for (unsigned i = 0; i < hardware.getInDimSize(reg); i += step) {
            auto packet = validatePPUBulkMatrixPacket(
                hardware, i, elemBytes, affineMask, width, transpose, width,
                {0, 1, 2, 3});
            if (!packet) {
              packets.clear();
              break;
            }
            packets.push_back(*packet);
          }
          if (packets.empty())
            continue;
          unsigned cost = 0;
          unsigned registerBits = hardware.getInDimSizeLog2(reg);
          unsigned registerCount = hardware.getInDimSize(reg);
          for (auto &action : *actions) {
            if (action.targetBit < registerBits &&
                action.controlBit < registerBits)
              continue;
            if (action.targetBit < registerBits)
              cost += registerCount;
            else if (action.controlBit < registerBits)
              cost += registerCount * 2;
            else
              cost += registerCount * 4;
          }
          PPUSharedBulkReadPlan candidate{std::move(hardware),
                                          std::move(packets),
                                          std::move(routing), width};
          if (!best || cost < bestCost) {
            alternate = std::move(best);
            alternateCost = bestCost;
            best = std::move(candidate);
            bestCost = cost;
          } else if (candidate.addresses != best->addresses &&
                     (!alternate || cost < alternateCost)) {
            alternate = std::move(candidate);
            alternateCost = cost;
          }
          if (++accepted == 16)
            break;
        }
        if (accepted == 16)
          break;
      }
    }
  }
  if (!best && !expandFootprint)
    return planPPUSharedBulkRead(addresses, elemBytes, affineMask, alignment,
                                 contiguousDim, readerPlan, true);
  return readerPlan == 1 && alternate ? std::move(alternate) : std::move(best);
}

LogicalResult
lowerPPUBulkMatrix(Location loc, RankedTensorType tensorTy,
                   MemDescType memDescType, const SharedMemoryObject &smemObj,
                   Value &result, ConversionPatternRewriter &rewriter,
                   const ppu::TargetInfo &targetInfo,
                   const LLVMTypeConverter *typeConverter, int32_t readerPlan) {
  auto shared = dyn_cast<SharedEncodingTrait>(memDescType.getEncoding());
  if (targetInfo.getComputeCapability() != 89 || !shared ||
      isPaddedEncoding(memDescType.getEncoding()) ||
      !isa<SharedMemorySpaceAttr>(memDescType.getMemorySpace()) ||
      smemObj.getNumBases() != 1 || !tensorTy.getElementType().isIntOrFloat())
    return failure();
  unsigned bits = tensorTy.getElementTypeBitWidth();
  if (bits != 8 && bits != 16 && bits != 32)
    return failure();
  auto *ctx = rewriter.getContext();
  auto reg = StringAttr::get(ctx, "register");
  auto lane = StringAttr::get(ctx, "lane");
  auto warp = StringAttr::get(ctx, "warp");
  auto block = StringAttr::get(ctx, "block");
  auto layout = toLinearLayout(tensorTy).removeZeroBasesAlongDim(reg);
  auto conversion = layout.invertAndCompose(toLinearLayout(memDescType));
  auto quotient = conversion.quotient({block});
  if (!quotient)
    return failure();
  auto addresses = *quotient;
  unsigned elemBytes = bits / 8;
  unsigned elementsPerWord = 32 / bits;
  unsigned step = 4 * elementsPerWord;
  if (addresses.getInDimSize(lane) != 32 || addresses.getInDimSize(reg) % step)
    return failure();
  uint64_t affineMask = smemObj.getMaskSpanOffsets(memDescType) * elemBytes;
  auto planned = planPPUSharedBulkRead(
      addresses, elemBytes, affineMask, shared.getAlignment(),
      triton::gpu::getOrder(memDescType).front(), readerPlan);
  if (!planned || (readerPlan == 0 &&
                   !isCheapPPUBulkRead(*planned, addresses.getInDimSize(reg),
                                       shared.getAlignment())))
    return failure();
  auto originalAddresses = addresses;
  addresses = planned->addresses;
  auto &plans = planned->packets;
  Block *continuation = nullptr;
  Block *fallback = nullptr;
  if (unsigned(shared.getAlignment()) < planned->alignment) {
    Block *previous = rewriter.getInsertionBlock();
    continuation = rewriter.splitBlock(previous, rewriter.getInsertionPoint());
    continuation->addArgument(typeConverter->convertType(tensorTy), loc);
    Block *bulk = rewriter.createBlock(continuation);
    fallback = rewriter.createBlock(continuation);
    rewriter.setInsertionPointToEnd(previous);
    auto guard = TritonLLVMOpBuilder(loc, rewriter);
    Value base = guard.ptrtoint(i64_ty, smemObj.getBase());
    Value aligned =
        guard.icmp_eq(guard.and_(base, guard.i64_val(planned->alignment - 1)),
                      guard.i64_val(0));
    LLVM::CondBrOp::create(rewriter, loc, aligned, bulk, fallback);
    rewriter.setInsertionPointToStart(bulk);
  }
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto warpId = getLaneAndWarpId(rewriter, loc).second;
  warpId = LLVM::PPU::toUniformB32(loc, rewriter, warpId);
  auto affineOffset = smemObj.getShmemOffset(loc, rewriter, memDescType);
  Type llvmElemTy = typeConverter->convertType(tensorTy.getElementType());
  SmallVector<Value> values(addresses.getInDimSize(reg));
  for (auto [packet, plan] : llvm::enumerate(plans)) {
    unsigned first = packet * step;
    auto baseOffset =
        applyLinearLayout(
            loc, rewriter, addresses,
            {{reg, b.i32_val(first + plan.resultWords[0] * elementsPerWord)},
             {lane, b.i32_val(0)},
             {warp, warpId}})[0]
            .second;
    baseOffset = b.xor_(baseOffset, affineOffset);
    auto base = b.gep(smemObj.getBase().getType(), llvmElemTy,
                      smemObj.getBase(), baseOffset);
    auto baseDiv16 = b.lshr(b.ptrtoint(i64_ty, base), b.i64_val(4));
    triton::ppu::TIXBuilder assembly;
    auto outputs = assembly.newListOperand(4, "=r");
    auto pointer = assembly.newAddrOperand(baseDiv16, "r");
    auto lbo = assembly.newOperand(b.i32_val(plan.lbo), "r");
    auto sbo = assembly.newOperand(b.i32_val(plan.sbo), "r");
    auto mode = assembly.newOperand(b.i32_val(plan.swizzleBytes == 64), "r");
    auto instruction =
        assembly.create("ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4")
            ->o("trans", plan.transpose)
            .o("b16");
    if (bits == 32 && plan.transpose)
      instruction = *assembly.create(
          "ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x2.trans.b32");
    instruction(outputs, pointer, lbo, sbo, mode);
    auto packetTy =
        LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(4, i32_ty));
    Value loaded = assembly.launch(rewriter, loc, packetTy);
    for (unsigned word = 0; word < 4; ++word) {
      auto packed = b.bitcast(b.extract_val(i32_ty, loaded, word),
                              vec_ty(llvmElemTy, elementsPerWord));
      for (unsigned h = 0; h < elementsPerWord; ++h)
        values[first + plan.resultWords[word] * elementsPerWord + h] =
            b.extract_element(llvmElemTy, packed, b.i32_val(h));
    }
  }
  if (planned->routing) {
    auto packedRouting =
        packedPPUReadRouting(*planned->routing, elementsPerWord);
    if (elementsPerWord > 1 && packedRouting) {
      SmallVector<Value> packedValues;
      for (unsigned i = 0; i < values.size(); i += elementsPerWord)
        packedValues.push_back(b.bitcast(
            packLLVector(loc, ArrayRef<Value>(values).slice(i, elementsPerWord),
                         rewriter),
            i32_ty));
      auto actions = decomposeWarpLocalRouting(*packedRouting);
      packedValues = applyWarpLocalRouting(loc, rewriter, packedValues,
                                           *actions, targetInfo);
      values.clear();
      for (Value packed : packedValues) {
        Value vector = b.bitcast(packed, vec_ty(llvmElemTy, elementsPerWord));
        for (unsigned h = 0; h < elementsPerWord; ++h)
          values.push_back(b.extract_element(llvmElemTy, vector, b.i32_val(h)));
      }
    } else {
      auto actions = decomposeWarpLocalRouting(*planned->routing);
      values =
          applyWarpLocalRouting(loc, rewriter, values, *actions, targetInfo);
    }
    values.resize(originalAddresses.getInDimSize(reg));
  }
  result =
      packUniqueTensorElements(loc, typeConverter, values, rewriter, tensorTy);
  if (continuation) {
    LLVM::BrOp::create(rewriter, loc, ValueRange{result}, continuation);
    rewriter.setInsertionPointToStart(fallback);
    SmallVector<Value> fallbackValues;
    if (failed(lowerLdStMatrix(loc, layout, memDescType, fallbackValues,
                               smemObj, rewriter, targetInfo, typeConverter))) {
      auto fallbackBuilder = TritonLLVMOpBuilder(loc, rewriter);
      auto [fallbackLane, fallbackWarp] = getLaneAndWarpId(rewriter, loc);
      auto fallbackOrigin = smemObj.getShmemOffset(loc, rewriter, memDescType);
      for (unsigned i = 0; i < originalAddresses.getInDimSize(reg); ++i) {
        Value offset = applyLinearLayout(loc, rewriter, originalAddresses,
                                         {{reg, fallbackBuilder.i32_val(i)},
                                          {lane, fallbackLane},
                                          {warp, fallbackWarp}})[0]
                           .second;
        offset = fallbackBuilder.xor_(offset, fallbackOrigin);
        Value pointer = fallbackBuilder.gep(
            smemObj.getBase().getType(), llvmElemTy, smemObj.getBase(), offset);
        fallbackValues.push_back(fallbackBuilder.load(llvmElemTy, pointer));
      }
    }
    Value fallbackResult = packUniqueTensorElements(
        loc, typeConverter, fallbackValues, rewriter, tensorTy);
    LLVM::BrOp::create(rewriter, loc, ValueRange{fallbackResult}, continuation);
    rewriter.setInsertionPointToStart(continuation);
    result = continuation->getArgument(0);
  }
  return success();
}

LogicalResult lowerPPU0010LdMatrix(
    Location loc, RankedTensorType tensorTy, MemDescType memDescType,
    bool transpose, Value &src, // Output for ldmatrix
    const SharedMemoryObject &smemObj, Type llvmElemTy,
    ConversionPatternRewriter &rewriter, const ppu::TargetInfo &targetInfo,
    const LLVMTypeConverter *typeConverter,
    std::pair<size_t, Type> *const llvmOpCount = nullptr) {
  // Lower load via ppu.ldmatrix
  if (!targetInfo.supportLdMatrix() ||
      isPaddedEncoding(memDescType.getEncoding()))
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
  auto *ctx = tensorTy.getContext();
  auto smemBase = smemObj.getBase();
  auto registerLayout = toLinearLayout(tensorTy);
  if (isPPU0015)
    registerLayout = registerLayout.removeZeroBasesAlongDim(
        StringAttr::get(ctx, "register"));
  auto cvt = minimalCvtLayout(toLinearLayout(memDescType), registerLayout);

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

  // Upstream strips the broadcast registers from cvt here. We do it on srcVals
  // at the end instead, so the tiling loop below keeps indexing cvt's full
  // register range and its ppu.ldmatrix vectorisation choices are unaffected.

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
    // PPU0015's fixed addresses and results do not implement this permutation.
    if (targetInfo.getComputeCapability() == 89 && !permutation.isIdentity())
      return failure();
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
  LinearLayout sharedLayout = triton::gpu::toLinearLayout(memDescType);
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
  if (isPPU0015) {
    int kMatrices = std::min<int64_t>(2, shape[kOrder] / (8 * 16 / bitwidth));
    int outerMatrices = std::min<int64_t>(2, shape[nonKOrder] / 8);
    nVecs = std::min(nVecs, kMatrices * outerMatrices);
  }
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
  reps =
      reps.reshapeOuts({{kOffset, reps.getOutDimSize(kOffset)}, {kBlock, 1}});
  dynamicAddrLayout = dynamicAddrLayout.reshapeOuts(reps.getOutDims());
  auto [nAdditive, permStrides] = actionAdditiveStrides(
      reps, dynamicAddrLayout, smemObj.getMaskSpanOffsets(memDescType),
      /*maskSpanBlocks=*/0, step);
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
      Type matTy = LLVM::LLVMStructType::getLiteral(
          ctx, SmallVector<Type>(nVecs, i32_ty));
      auto ldmatrixOp = triton::ppugpu::PPULoadMatrixOp::create(
          rewriter, loc, matTy, vecAddr,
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
          Value output = b.extract_val(i32_ty, res, j);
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

  // The tiling above yields one value per register slot of the full layout,
  // i.e. the total element count. The converted tensor struct is unique-sized,
  // so drop the broadcast registers. Identity for an injective layout.
  auto removeBroadcast =
      actionRemoveBroadcastedRegs(triton::gpu::toLinearLayout(tensorTy));
  if (!isPPU0015 && !removeBroadcast.isIdentity())
    srcVals = removeBroadcast.apply(srcVals);

  // The type converter owns the result struct's shape. Packing against a
  // locally derived length would survive as an unrealized_conversion_cast and
  // only fail later during LLVM translation.
  auto structTy = typeConverter->convertType(tensorTy);
  assert(cast<LLVM::LLVMStructType>(structTy).getBody().size() ==
             srcVals.size() &&
         "ldmatrix element count must match the converted struct size");
  src = packLLElements(loc, typeConverter, srcVals, rewriter, structTy);
  return success();
}

struct LocalLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp> {
public:
  LocalLoadOpConversion(const LLVMTypeConverter &converter,
                        const ppu::TargetInfo &targetInfo,
                        int32_t bulkReaderPlan, PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp>(converter, benefit),
        targetInfo(targetInfo), bulkReaderPlan(bulkReaderPlan) {}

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
    Attribute srcLayout = memDescType.getEncoding();

    if (auto sharedEnc = dyn_cast<PPUAIUSharedEncodingAttr>(srcLayout)) {
      if (targetInfo.getComputeCapability() != 80 || !sharedEnc.isPPU0010())
        return rewriter.notifyMatchFailure(
            op, "legacy AIU layout requires PPU0010");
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

    auto override = op->getAttrOfType<IntegerAttr>("ppu.bulk_reader_plan");
    int32_t readerPlan =
        override && override.getInt() >= 0 ? override.getInt() : bulkReaderPlan;
    Value val;
    if (succeeded(lowerPPUBulkMatrix(op.getLoc(), dstTy, memDescType, smemObj,
                                     val, rewriter, targetInfo,
                                     getTypeConverter(), readerPlan))) {
      rewriter.replaceOp(op, val);
      return success();
    }
    if (targetInfo.getComputeCapability() == 89) {
      SmallVector<Value> values;
      auto layout = toLinearLayout(dstTy).removeZeroBasesAlongDim(
          StringAttr::get(op.getContext(), "register"));
      if (failed(lowerLdStMatrix(op.getLoc(), layout, memDescType, values,
                                 smemObj, rewriter, targetInfo,
                                 getTypeConverter(), readerPlan)))
        return failure();
      val = packUniqueTensorElements(op.getLoc(), getTypeConverter(), values,
                                     rewriter, dstTy);
      rewriter.replaceOp(op, val);
      return success();
    }
    bool lowered = false;
    for (bool transpose : {false, true}) {
      lowered = lowerPPU0010LdMatrix(op.getLoc(), dstTy, memDescType, transpose,
                                     val, smemObj, llvmElemTy, rewriter,
                                     targetInfo, getTypeConverter())
                    .succeeded();
      if (lowered) {
        rewriter.replaceOp(op, val);
        return success();
      }
    }

    // Try to lower to ldmatrix
    auto *typeConverter = getTypeConverter();
    llvm::SmallVector<Value> values;
    auto regLayout = toLinearLayout(dstTy).removeZeroBasesAlongDim(
        StringAttr::get(op.getContext(), "register"));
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

    Value result =
        packTensorElements(loc, typeConverter, outVals, rewriter, dstTy);
    rewriter.replaceOp(op, result);
    return success();
  }

  LogicalResult
  lowerAIUSharedToPPUDotOperand(triton::gpu::LocalLoadOp op,
                                triton::gpu::LocalLoadOpAdaptor adaptor,
                                const LLVMTypeConverter *typeConverter,
                                ConversionPatternRewriter &rewriter) const {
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

    // The AIU tiling above yields the total element count; the converted
    // dotOperand struct is unique-sized, so drop the broadcast registers.
    // Identity for an injective dotOperand layout.
    auto removeBroadcast =
        actionRemoveBroadcastedRegs(triton::gpu::toLinearLayout(dstTy));
    if (!removeBroadcast.isIdentity())
      elems = removeBroadcast.apply(elems);

    // The type converter owns the result struct's shape. Packing against a
    // locally derived length would survive as an unrealized_conversion_cast and
    // only fail later during LLVM translation.
    auto structTy = typeConverter->convertType(dstTy);
    assert(cast<LLVM::LLVMStructType>(structTy).getBody().size() ==
               elems.size() &&
           "dotOperand element count must match the converted struct size");
    auto ret = packLLElements(loc, typeConverter, elems, rewriter, structTy);
    rewriter.replaceOp(op, ret);
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;
  int32_t bulkReaderPlan;
};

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
    if (!op.getSrc())
      return failure();
    MemDescType memDescType = op.getType();
    RankedTensorType regTy = op.getSrc().getType();
    Type llvmElemTy = typeConverter->convertType(regTy.getElementType());
    Value smemBase =
        LLVM::getSharedMemoryBase(op.getLoc(), rewriter, targetInfo, op);
    auto smemObj = SharedMemoryObject(
        smemBase, llvmElemTy, memDescType.getRank(), op.getLoc(), rewriter);

    auto regLayout = toLinearLayout(regTy).removeZeroBasesAlongDim(
        StringAttr::get(op.getContext(), "register"));
    auto values = unpackLLElements(op.getLoc(), adaptor.getSrc(), rewriter);
    auto result =
        lowerLdStMatrix(op.getLoc(), regLayout, memDescType, values, smemObj,
                        rewriter, targetInfo, getTypeConverter());
    if (failed(result)) {
      return failure();
    }

    auto retVal =
        getStructFromSharedMemoryObject(op.getLoc(), smemObj, rewriter);
    rewriter.replaceOp(op, retVal);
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

    auto regLayout = toLinearLayout(srcTy).removeZeroBasesAlongDim(
        StringAttr::get(op.getContext(), "register"));
    auto values = unpackLLElements(op.getLoc(), adaptor.getSrc(), rewriter);
    auto result =
        lowerLdStMatrix(op.getLoc(), regLayout, memDescType, values, smemObj,
                        rewriter, targetInfo, getTypeConverter());
    if (failed(result)) {
      return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;
};
// Map an RMWOp plus element type onto the ppu.atom/ppu.red opcode and type
// suffix. Returns failure for combinations PPU cannot express, so the op stays
// illegal instead of being miscompiled.
static LogicalResult getSharedAtomicOpcode(RMWOp rmwOp, Type valueElemTy,
                                           std::string &opStr,
                                           std::string &tyStr) {
  unsigned bits = valueElemTy.getIntOrFloatBitWidth();
  // The PPU ISA only supports 16-bit shared atomics for floating-point add.
  if (bits == 16 && rmwOp != RMWOp::FADD)
    return failure();
  std::string sBits = std::to_string(bits);
  switch (rmwOp) {
  case RMWOp::AND:
    opStr = "and";
    tyStr = "b" + sBits;
    return success();
  case RMWOp::OR:
    opStr = "or";
    tyStr = "b" + sBits;
    return success();
  case RMWOp::XOR:
    opStr = "xor";
    tyStr = "b" + sBits;
    return success();
  case RMWOp::ADD:
    opStr = "add";
    tyStr = "u" + sBits;
    return success();
  case RMWOp::MAX:
    opStr = "max";
    tyStr = "s" + sBits;
    return success();
  case RMWOp::MIN:
    opStr = "min";
    tyStr = "s" + sBits;
    return success();
  case RMWOp::UMAX:
    opStr = "max";
    tyStr = "u" + sBits;
    return success();
  case RMWOp::UMIN:
    opStr = "min";
    tyStr = "u" + sBits;
    return success();
  case RMWOp::XCHG:
    opStr = "exch";
    tyStr = "b" + sBits;
    return success();
  case RMWOp::FADD:
    opStr = "add";
    if (bits == 16)
      opStr += ".noftz";
    tyStr = (valueElemTy.isBF16() ? "bf" : "f") + sBits;
    return success();
  default:
    return failure();
  }
}

// Emit a single shared-memory atomic RMW. Uses ppu.red (no result) when the old
// value is unused, otherwise ppu.atom.
//
// Float `add` cannot work on this SDK by any route. All three of these were
// measured, and all three end in a call to __ppupriv_tsm_cas_b32_rtn, which no
// PPU device library defines ("hglld: error: undefined symbol"):
//   - ppu.atom.shared.cta.add.f32          (this TIX form)
//   - atom.shared.cta.relaxed.add.f32      (PTX form)
//   - atomicrmw fadd ... addrspace(3)      (LLVM-IR native)
// PPU has no shared-memory CAS instruction either, so there is nothing to
// hand-roll a CAS loop out of. Integer and bitwise ops map to real instructions
// and do work.
static FailureOr<Value> emitSharedAtomicRMW(ConversionPatternRewriter &rewriter,
                                            Location loc, Type valueElemTy,
                                            Value ptr, Value value, RMWOp rmwOp,
                                            bool returnOld, Value pred) {
  std::string opStr, tyStr;
  if (failed(getSharedAtomicOpcode(rmwOp, valueElemTy, opStr, tyStr)))
    return failure();

  unsigned bits = valueElemTy.getIntOrFloatBitWidth();
  // Register constraint code for the value operand. Mirrors
  // getRegisterSizeCode() in LoadStoreOpToLLVM.cpp, which is file-local there.
  std::string tyId;
  switch (bits) {
  case 16:
    tyId = "h";
    break;
  case 32:
    tyId = "r";
    break;
  case 64:
    tyId = "l";
    break;
  default:
    return failure();
  }

  TIXBuilder tixBuilder;
  // Suffix order matches PPU's own global atomic RMW
  // (ppu.atom.global.<scope>.<sem>.<op>.<ty>, LoadStoreOpToLLVM.cpp).
  // The op carries no sem attribute; upstream hardcodes
  // relaxed for shared scatter atomics, and omitting it would leave the
  // ordering unstated rather than relaxed.
  const char *semStr = "relaxed";
  // PTX has no red.exch, so an unused-result exchange still has to use atom.
  if (!returnOld && rmwOp != RMWOp::XCHG) {
    // Shared-memory addresses use "r" (32-bit), unlike global atomics' "l".
    auto *ptrOpr = tixBuilder.newAddrOperand(ptr, "r");
    auto *valOpr = tixBuilder.newOperand(value, tyId);
    auto &red = *tixBuilder.create("ppu.red");
    red.shared().o("cta").o(semStr).o(opStr).o(tyStr);
    red(ptrOpr, valOpr).maybePredicate(pred);
    return tixBuilder.launch(rewriter, loc, void_ty(rewriter.getContext()));
  }

  // The output operand must be created before the inputs: inline asm requires
  // output constraints to precede input constraints, and TIXBuilder emits them
  // in creation order.
  auto *dstOpr = tixBuilder.newOperand("=" + tyId, /*init=*/true);
  auto *ptrOpr = tixBuilder.newAddrOperand(ptr, "r");
  auto *valOpr = tixBuilder.newOperand(value, tyId);
  auto &atom = *tixBuilder.create("ppu.atom");
  atom.shared().o("cta").o(semStr).o(opStr).o(tyStr);
  atom(dstOpr, ptrOpr, valOpr).maybePredicate(pred);
  return tixBuilder.launch(rewriter, loc, valueElemTy);
}

struct LocalAtomicScatterRMWOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalAtomicScatterRMWOp> {
  LocalAtomicScatterRMWOpConversion(const LLVMTypeConverter &converter,
                                    const ppu::TargetInfo &targetInfo,
                                    PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalAtomicScatterRMWOp>(converter,
                                                                     benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalAtomicScatterRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto lowering = prepareLocalAtomicScatterRMW(
        op, adaptor.getDst(), adaptor.getIndices(), adaptor.getValues(),
        op.getMask() ? adaptor.getMask() : Value(), rewriter, targetInfo,
        getTypeConverter());
    if (failed(lowering))
      return failure();
    LocalAtomicScatterRMWInfo &info = *lowering;

    RMWOp rmwOp = op.getAtomicRmwOp();
    bool returnOld = !op.getResult().use_empty();

    SmallVector<Value> results;
    if (returnOld)
      results.reserve(info.addrs.size());
    for (auto [i, addrAndValue] :
         llvm::enumerate(llvm::zip(info.addrs, info.values))) {
      auto [addr, value] = addrAndValue;
      // A non-null ctaId means a cluster-scoped shared address. NVIDIA resolves
      // it via its private mapDShared; PPU has no equivalent. Fail rather than
      // drop the ctaId and address the wrong CTA's shared memory.
      if (addr.ctaId)
        return failure();
      Value pred =
          maybeAnd(rewriter, loc, info.threadPred,
                   info.maskValues.empty() ? Value() : info.maskValues[i]);
      auto old = emitSharedAtomicRMW(rewriter, loc, info.llvmElemTy, addr.ptr,
                                     value, rmwOp, returnOld, pred);
      if (failed(old))
        return failure();
      if (returnOld)
        results.push_back(*old);
    }

    if (!returnOld) {
      rewriter.eraseOp(op);
      return success();
    }

    finalizeAtomicResults(op, rewriter, results, info.llvmElemTy, b,
                          info.threadPred, targetInfo, getTypeConverter());
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;
};
} // namespace

std::optional<mlir::triton::ppu::SharedReaderInfo>
mlir::triton::ppu::inspectSharedReaderPlan(Type source, Type target,
                                           uint64_t affineMaskBytes,
                                           int32_t readerPlan,
                                           bool includeFootprint) {
  auto mem = dyn_cast<MemDescType>(source);
  auto tensor = dyn_cast<RankedTensorType>(target);
  if (!mem || !tensor || !tensor.getElementType().isIntOrFloat() ||
      !isa<SharedMemorySpaceAttr>(mem.getMemorySpace()))
    return {};
  auto shared = dyn_cast<SharedEncodingTrait>(mem.getEncoding());
  if (!shared || isPaddedEncoding(mem.getEncoding()))
    return {};
  unsigned bits = tensor.getElementTypeBitWidth();
  if (bits != 8 && bits != 16 && bits != 32)
    return {};
  auto reg = StringAttr::get(source.getContext(), "register");
  auto block = StringAttr::get(source.getContext(), "block");
  auto layout = toLinearLayout(tensor).removeZeroBasesAlongDim(reg);
  auto addresses =
      layout.invertAndCompose(toLinearLayout(mem)).quotient({block});
  if (!addresses)
    return {};
  auto plan = planPPUSharedBulkRead(
      *addresses, bits / 8, affineMaskBytes, shared.getAlignment(),
      triton::gpu::getOrder(mem).front(), readerPlan);
  if (!plan)
    return {};
  unsigned actions = 0;
  if (plan->routing)
    actions = decomposeWarpLocalRouting(*plan->routing)->size();
  bool enabled =
      readerPlan == 1 || isCheapPPUBulkRead(*plan, addresses->getInDimSize(reg),
                                            shared.getAlignment());
  SharedReaderInfo info{plan->alignment, unsigned(plan->packets.size()),
                        actions, plan->routing.has_value(), enabled};
  if (!includeFootprint)
    return info;

  // A bulk packet reads 16 bytes per lane. Project its low register and
  // lane bases to 128-byte regions after routing. Changing the packet,
  // warp or affine origin XORs a constant, preserving the number of
  // distinct regions and the smallest aligned power-of-two envelope.
  auto lane = StringAttr::get(source.getContext(), "lane");
  auto warp = StringAttr::get(source.getContext(), "warp");
  unsigned elemBytes = bits / 8;
  SmallVector<unsigned> regions;
  unsigned regionMask = 0;
  for (unsigned r = 0; r < 16 / elemBytes; ++r)
    for (unsigned l = 0; l < 32; ++l) {
      auto address = plan->addresses.apply(
          {{reg, int32_t(r)}, {lane, int32_t(l)}, {warp, 0}});
      unsigned region = unsigned(address[0].second) * elemBytes / 128;
      regions.push_back(region);
      regionMask |= region;
    }
  llvm::sort(regions);
  info.regions = std::unique(regions.begin(), regions.end()) - regions.begin();
  info.envelope = llvm::PowerOf2Ceil(regionMask + 1);
  return info;
}

void mlir::triton::ppu::populateMemoryOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    RewritePatternSet &patterns, ModuleAxisInfoAnalysis &axisInfoAnalysis,
    PatternBenefit benefit, int32_t bulkReaderPlan) {
  // Backend optimized memory ops get higher benefit
  patterns.add<LocalAllocOpConversion>(typeConverter, targetInfo,
                                       benefit.getBenefit() + 1);
  patterns.add<LocalStoreOpConversion>(typeConverter, targetInfo,
                                       benefit.getBenefit() + 1);
  patterns.add<LocalLoadOpConversion>(typeConverter, targetInfo, bulkReaderPlan,
                                      benefit.getBenefit() + 1);
  patterns.add<LocalAtomicScatterRMWOpConversion>(typeConverter, targetInfo,
                                                  benefit.getBenefit() + 1);
  mlir::triton::populateMemoryOpToLLVMPatterns(
      typeConverter, targetInfo, patterns, axisInfoAnalysis, benefit);
}
