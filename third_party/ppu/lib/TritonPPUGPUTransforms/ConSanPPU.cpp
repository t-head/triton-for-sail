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

#include "triton/Analysis/Allocation.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/Transforms/ConSanTargetHooks.h"
#include "third_party/ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "TritonPPUGPUTransforms/Passes.h"

namespace ttg = mlir::triton::gpu;
namespace ttpg = mlir::triton::ppu_gpu;
namespace tti = mlir::triton::instrument;

using tti::AsyncProxyFenceInfo;
using tti::BarrierInitInfo;
using tti::BarrierInvalidateInfo;
using tti::BarrierWaitInfo;
using tti::CommitKindDesc;
using tti::MemEffectsOpInfo;
using tti::WaitOpInfo;

namespace mlir {
namespace triton {
namespace ppu_gpu {

namespace {

Value getLeaderCTAPredicate(ImplicitLocOpBuilder &b, uint32_t broadcastMask) {
  Value ctaId = tti::ExperimentalClusterCTAIdOp::create(b, b.getLoc());
  Value ctaIdInGroup = arith::AndIOp::create(
      b, ctaId, arith::ConstantIntOp::create(b, broadcastMask, 32));
  return arith::CmpIOp::create(b, arith::CmpIPredicate::eq, ctaIdInGroup,
                               arith::ConstantIntOp::create(b, 0, 32));
}

uint32_t getBlockBroadcastMask(Type type) {
  auto memDescTy = cast<ttg::MemDescType>(type);
  auto kBlock = StringAttr::get(type.getContext(), "block");
  return toLinearLayout(memDescTy).getFreeVariableMasks().lookup(kBlock);
}

} // namespace

class PPUConSanHooks : public tti::ConSanTargetHooks {
public:
  bool isTMAOp(Operation *op) const override {
    return isa<ttpg::AsyncTMACopyGlobalToLocalOp,
               ttpg::AsyncTMACopyLocalToGlobalOp, ttpg::AsyncTMAGatherOp,
               ttpg::AsyncTMAScatterOp, ttpg::AsyncTMAReduceOp,
               ttpg::AsyncCopyMbarrierArriveOp>(op);
  }

  std::optional<tti::TMALoadInfo>
  getTMALoadInfo(Operation *op) const override {
    if (auto loadOp = dyn_cast<ttpg::TMALoadLikeOpInterface>(op))
      return tti::TMALoadInfo{loadOp.getResult(), loadOp.getBarrier(),
                              loadOp.getPred(), loadOp.getMulticast()};
    return std::nullopt;
  }

  std::optional<BarrierInitInfo>
  getBarrierInitInfo(Operation *op) const override {
    if (auto initOp = dyn_cast<ttpg::InitBarrierOp>(op)) {
      auto barrierTy = initOp.getAlloc().getType();
      // Match mbarrier.init lowering: the leader barrier accounts for every
      // CTA that routes arrivals to it.
      uint32_t count = initOp.getCount() * ttg::lookupNumCTAs(op) /
                       barrierTy.getNumElements();
      return BarrierInitInfo{initOp.getAlloc(), count};
    }
    return std::nullopt;
  }

  std::optional<BarrierWaitInfo>
  getBarrierWaitInfo(Operation *op) const override {
    if (auto waitOp = dyn_cast<ttpg::WaitBarrierOp>(op))
      return BarrierWaitInfo{waitOp.getAlloc(), waitOp.getPhase(),
                             waitOp.getPred()};
    return std::nullopt;
  }

  std::optional<BarrierInvalidateInfo>
  getBarrierInvalidateInfo(Operation *op) const override {
    if (auto invalOp = dyn_cast<ttpg::InvalBarrierOp>(op))
      return BarrierInvalidateInfo{invalOp.getAlloc()};
    return std::nullopt;
  }

  std::optional<WaitOpInfo>
  getWaitOpInfo(Operation *op, const tti::AuxDataMap &) const override {
    if (auto tmaStoreWaitOp = dyn_cast<ttpg::TMAStoreWaitOp>(op))
      return WaitOpInfo{tti::CommitKind::TmaStore,
                        static_cast<int>(tmaStoreWaitOp.getPendings()),
                        /*transferWrites=*/false, /*transferReads=*/true};
    if (auto wgmmaWaitOp = dyn_cast<ttpg::WarpGroupDotWaitOp>(op))
      return WaitOpInfo{tti::CommitKind::Wgmma,
                        static_cast<int>(wgmmaWaitOp.getPendings()),
                        /*transferWrites=*/false, /*transferReads=*/true};
    return std::nullopt;
  }

  std::optional<AsyncProxyFenceInfo>
  getAsyncProxyFenceInfo(Operation *op) const override {
    if (auto fence = dyn_cast<ttpg::FenceAsyncSharedOp>(op))
      return AsyncProxyFenceInfo{fence.getBCluster()};
    return std::nullopt;
  }

  bool needsAsyncProxyFenceTracking(ModuleOp module) const override {
    bool needed = false;
    module.walk([&](Operation *op) {
      needed |= hasSharedAccess(op, ttg::SharedKind::Async);
    });
    return needed;
  }

  void createAsyncProxyFence(ImplicitLocOpBuilder &b) const override {
    ttpg::FenceAsyncSharedOp::create(b, /*bCluster=*/false);
  }

  Value getIssuerCTAPred(ImplicitLocOpBuilder &b,
                         Operation *op) const override {
    // mask = 0 means no CTA predication.
    uint32_t mask = 0;
    if (auto initOp = dyn_cast<ttpg::InitBarrierOp>(op))
      mask = getBlockBroadcastMask(initOp.getAlloc().getType());
    if (auto waitOp = dyn_cast<ttpg::WaitBarrierOp>(op))
      mask = getBlockBroadcastMask(waitOp.getAlloc().getType());
    if (auto invalOp = dyn_cast<ttpg::InvalBarrierOp>(op))
      mask = getBlockBroadcastMask(invalOp.getAlloc().getType());
    if (auto loadOp = dyn_cast<ttpg::TMALoadLikeOpInterface>(op)) {
      if (loadOp.getMulticast())
        mask = getBlockBroadcastMask(loadOp.getResult().getType());
    }
    if (auto storeOp = dyn_cast<ttpg::AsyncTMACopyLocalToGlobalOp>(op))
      mask = getBlockBroadcastMask(storeOp.getSrc().getType());
    if (auto storeOp = dyn_cast<ttpg::AsyncTMAScatterOp>(op))
      mask = getBlockBroadcastMask(storeOp.getSrc().getType());
    if (auto storeOp = dyn_cast<ttpg::AsyncTMAReduceOp>(op))
      mask = getBlockBroadcastMask(storeOp.getSrc().getType());
    if (op->hasAttr("allocation.size"))
      if (auto scratchMask = getAtomicScratchBroadcastMask(op))
        mask = *scratchMask;
    if (!mask)
      return nullptr;
    return getLeaderCTAPredicate(b, mask);
  }

  SmallVector<Operation *>
  createInitClusterBarrier(ImplicitLocOpBuilder &b) const override {
    return {ttpg::ClusterBarrierOp::create(b, b.getLoc()).getOperation()};
  }

  bool hasUnsummarizableCalleeState(Operation *op) const override {
    if (isa<ttpg::ClusterBarrierOp>(op))
      return true;
    return op->hasAttr("allocation.size") &&
           getAtomicScratchBroadcastMask(op).value_or(0) != 0;
  }

  std::optional<MemEffectsOpInfo>
  getMemEffectsOpInfo(Operation *op) const override {
    std::optional<MemEffectsOpInfo> info =
        ConSanTargetHooks::getMemEffectsOpInfo(op);
    if (!info) {
      if (!isa<ttpg::BarrierExpectOp, ttpg::ArriveBarrierOp,
               ttpg::AsyncCopyMbarrierArriveOp>(op))
        return std::nullopt;
      info.emplace();
      info->trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
    }

    SmallVector<std::pair<Value, StringRef>> namedOperands;
    if (auto expectOp = dyn_cast<ttpg::BarrierExpectOp>(op)) {
      info->pred = expectOp.getPred();
      info->barriers.push_back(
          {expectOp.getAlloc(), nullptr,
           /*count=*/1, MemEffectsOpInfo::BarrierTrackingMode::Frontier,
           /*txCount=*/static_cast<int>(expectOp.getSize())});
    }
    if (auto wgmmaOp = dyn_cast<ttpg::WarpGroupDotOp>(op)) {
      if (wgmmaOp.getIsAsync() == true) {
        info->trackingKind = MemEffectsOpInfo::TrackingKind::CommitCount;
        info->commitKind = tti::CommitKind::Wgmma;
        info->implicitCommit = true;
        info->barriers = {};
      }
      namedOperands = {{wgmmaOp.getA(), "A"}, {wgmmaOp.getB(), "B"}};
    }
    if (auto wgmmaScaledOp = dyn_cast<ttpg::WarpGroupDotScaledOp>(op)) {
      if (wgmmaScaledOp.getIsAsync() == true) {
        info->trackingKind = MemEffectsOpInfo::TrackingKind::CommitCount;
        info->commitKind = tti::CommitKind::Wgmma;
        info->implicitCommit = true;
        info->barriers = {};
      }
      namedOperands = {{wgmmaScaledOp.getA(), "A"},
                       {wgmmaScaledOp.getB(), "B"},
                       {wgmmaScaledOp.getAScale(), "AScale"},
                       {wgmmaScaledOp.getBScale(), "BScale"}};
    }
    if (auto loadOp = dyn_cast<ttpg::TMALoadLikeOpInterface>(op)) {
      info->pred = loadOp.getPred();
      int txCount = tti::getMemDescLength(loadOp.getResult());
      if (loadOp.getMulticast()) {
        uint32_t resultMask =
            getBlockBroadcastMask(loadOp.getResult().getType());
        uint32_t barrierMask =
            getBlockBroadcastMask(loadOp.getBarrier().getType());
        uint32_t collapsedMask = resultMask & barrierMask;
        for (; collapsedMask; collapsedMask &= collapsedMask - 1)
          txCount *= 2;
      }
      info->barriers.push_back(
          {loadOp.getBarrier(), nullptr, /*count=*/0,
           MemEffectsOpInfo::BarrierTrackingMode::EffectWrites,
           /*txCount=*/-txCount});
    }
    auto recordStore = [&](auto storeOp) {
      info->trackingKind = MemEffectsOpInfo::TrackingKind::CommitCount;
      info->commitKind = tti::CommitKind::TmaStore;
      info->implicitCommit = true;
    };
    if (auto storeOp = dyn_cast<ttpg::AsyncTMACopyLocalToGlobalOp>(op))
      recordStore(storeOp);
    if (auto storeOp = dyn_cast<ttpg::AsyncTMAScatterOp>(op))
      recordStore(storeOp);
    if (auto storeOp = dyn_cast<ttpg::AsyncTMAReduceOp>(op))
      recordStore(storeOp);
    if (auto arriveOp = dyn_cast<ttpg::ArriveBarrierOp>(op)) {
      info->pred = arriveOp.getPred();
      info->barriers.push_back(
          {arriveOp.getAlloc(), nullptr, (int)arriveOp.getCount()});
    }
    if (auto arriveOp = dyn_cast<ttpg::AsyncCopyMbarrierArriveOp>(op)) {
      int count = arriveOp.getNoIncrement() ? ttg::lookupNumWarps(op) * 32 : 0;
      info->barriers.push_back(
          {arriveOp.getBarrier(), nullptr, count,
           MemEffectsOpInfo::BarrierTrackingMode::AsyncCopies});
    }

    if (!namedOperands.empty()) {
      SmallVector<MemEffectsOpInfo::Effects> effects;
      for (auto [value, name] : namedOperands)
        for (auto it = info->operandEffects.begin();
             it != info->operandEffects.end(); ++it)
          if (auto *buffer = std::get_if<Value>(&it->buffer);
              buffer && *buffer == value) {
            effects.emplace_back(*it).operandName = name.str();
            break;
          }
      info->operandEffects = std::move(effects);
    }
    return info;
  }

  SmallVector<CommitKindDesc>
  getOutstandingReadCommitKinds(const tti::AuxDataMap &) const override {
    return {{tti::CommitKind::Wgmma, "warpgroup_mma operand read"},
            {tti::CommitKind::TmaStore, "async_copy_shared_to_global"}};
  }

  SmallVector<tti::CommitKind::Kind>
  getRequiredCommitKinds(ModuleOp module) const override {
    SmallVector<tti::CommitKind::Kind> kinds;
    bool needsTmaStore = false;
    bool needsWgmma = false;
    bool needsAsyncCp = false;
    module.walk([&](Operation *op) {
      if (isa<ttpg::AsyncTMACopyLocalToGlobalOp, ttpg::AsyncTMAScatterOp,
              ttpg::AsyncTMAReduceOp, ttpg::TMAStoreWaitOp>(op))
        needsTmaStore = true;
      if (isa<ttpg::WarpGroupDotOp, ttpg::WarpGroupDotScaledOp,
              ttpg::WarpGroupDotWaitOp>(op))
        needsWgmma = true;
      needsAsyncCp |= isa<ttg::AsyncCopyGlobalToLocalOp,
                          ttg::AsyncCommitGroupOp, ttg::AsyncWaitOp>(op);
    });
    if (needsWgmma)
      kinds.push_back(tti::CommitKind::Wgmma);
    if (needsTmaStore)
      kinds.push_back(tti::CommitKind::TmaStore);
    if (needsAsyncCp)
      kinds.push_back(tti::CommitKind::AsyncCp);
    return kinds;
  }
};

void registerConSanPPUHooks() {
  tti::registerConSanHooks("ppu",
                           [] { return std::make_unique<PPUConSanHooks>(); });
}

} // namespace ppu_gpu
} // namespace triton
} // namespace mlir
