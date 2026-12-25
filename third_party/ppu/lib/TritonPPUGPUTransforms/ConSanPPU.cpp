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

#include "third_party/ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/Transforms/ConSanTargetHooks.h"

namespace ttg = mlir::triton::gpu;
namespace ttpg = mlir::triton::ppu_gpu;
namespace tti = mlir::triton::instrument;

using tti::BarrierInitInfo;
using tti::BarrierInvalidateInfo;
using tti::BarrierWaitInfo;
using tti::CommitKindDesc;
using tti::MemEffectsOpInfo;
using tti::WaitOpInfo;

namespace mlir {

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
               ttpg::AsyncTMAScatterOp, ttpg::AsyncTMAReduceOp>(op);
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

  std::optional<WaitOpInfo> getWaitOpInfo(Operation *op) const override {
    if (auto tmaStoreWaitOp = dyn_cast<ttpg::TMAStoreWaitOp>(op))
      return WaitOpInfo{tti::CommitKind::TmaStore,
                        static_cast<int>(tmaStoreWaitOp.getPendings()),
                        /*transferWrites=*/false, /*transferReads=*/true};
    return std::nullopt;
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
    if (auto storeOp = dyn_cast<ttpg::AsyncTMACopyLocalToGlobalOp>(op))
      mask = getBlockBroadcastMask(storeOp.getSrc().getType());
    if (auto storeOp = dyn_cast<ttpg::AsyncTMAScatterOp>(op))
      mask = getBlockBroadcastMask(storeOp.getSrc().getType());
    if (auto storeOp = dyn_cast<ttpg::AsyncTMAReduceOp>(op))
      mask = getBlockBroadcastMask(storeOp.getSrc().getType());
    if (!mask)
      return nullptr;
    return getLeaderCTAPredicate(b, mask);
  }

  std::optional<MemEffectsOpInfo>
  getMemEffectsOpInfo(Operation *op) const override {
    auto info = ConSanTargetHooks::getMemEffectsOpInfo(op);
    if (info)
      return info;
    if (auto expectOp = dyn_cast<ttpg::BarrierExpectOp>(op)) {
      info.emplace();
      info->trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
      info->pred = expectOp.getPred();
      info->barriers.push_back(
          {expectOp.getAlloc(), nullptr,
           /*count=*/1, MemEffectsOpInfo::BarrierTrackingMode::Frontier,
           /*txCount=*/static_cast<int>(expectOp.getSize())});
    }
    auto recordLoad = [&](auto loadOp) {
      info.emplace();
      info->trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
      info->pred = loadOp.getPred();
      int txCount = tti::getMemDescLength(loadOp.getResult());
      info->barriers.push_back(
          {loadOp.getBarrier(), nullptr, /*count=*/0,
           MemEffectsOpInfo::BarrierTrackingMode::EffectWrites,
           /*txCount=*/-txCount});
      info->operandEffects.emplace_back(MemEffectsOpInfo::Effects::Write,
                                        loadOp.getResult());
    };
    if (auto loadOp = dyn_cast<ttpg::AsyncTMACopyGlobalToLocalOp>(op))
      recordLoad(loadOp);
    if (auto loadOp = dyn_cast<ttpg::AsyncTMAGatherOp>(op))
      recordLoad(loadOp);
    auto recordStore = [&](auto storeOp) {
      info.emplace();
      info->trackingKind = MemEffectsOpInfo::TrackingKind::CommitCount;
      info->commitKind = tti::CommitKind::TmaStore;
      info->implicitCommit = true;
      info->operandEffects.emplace_back(MemEffectsOpInfo::Effects::Read,
                                        storeOp.getSrc());
    };
    if (auto storeOp = dyn_cast<ttpg::AsyncTMACopyLocalToGlobalOp>(op))
      recordStore(storeOp);
    if (auto storeOp = dyn_cast<ttpg::AsyncTMAScatterOp>(op))
      recordStore(storeOp);
    if (auto storeOp = dyn_cast<ttpg::AsyncTMAReduceOp>(op))
      recordStore(storeOp);
    if (auto arriveOp = dyn_cast<ttpg::ArriveBarrierOp>(op)) {
      info.emplace();
      info->trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
      info->pred = arriveOp.getPred();
      info->barriers.push_back(
          {arriveOp.getAlloc(), nullptr, (int)arriveOp.getCount()});
    }
    if (auto wgmmaOp = dyn_cast<ttpg::WarpGroupDotOp>(op)) {
      if (wgmmaOp.getIsAsync() == true) {
        info.emplace();
        info->trackingKind = MemEffectsOpInfo::TrackingKind::CommitCount;
        info->commitKind = tti::CommitKind::Wgmma;
        info->implicitCommit = true;
        info->barriers = {};
        if (isa<ttg::MemDescType>(wgmmaOp.getA().getType()))
          info->operandEffects.emplace_back(MemEffectsOpInfo::Effects::Read,
                                            wgmmaOp.getA(), "A");
        if (isa<ttg::MemDescType>(wgmmaOp.getB().getType()))
          info->operandEffects.emplace_back(MemEffectsOpInfo::Effects::Read,
                                            wgmmaOp.getB(), "B");
      }
    }
    if (auto wgmmaScaledOp = dyn_cast<ttpg::WarpGroupDotScaledOp>(op)) {
      if (wgmmaScaledOp.getIsAsync() == true) {
        info.emplace();
        info->trackingKind = MemEffectsOpInfo::TrackingKind::CommitCount;
        info->commitKind = tti::CommitKind::Wgmma;
        info->implicitCommit = true;
        info->barriers = {};
        if (isa<ttg::MemDescType>(wgmmaScaledOp.getA().getType()))
          info->operandEffects.emplace_back(MemEffectsOpInfo::Effects::Read,
                                            wgmmaScaledOp.getA(), "A");
        if (isa<ttg::MemDescType>(wgmmaScaledOp.getB().getType()))
          info->operandEffects.emplace_back(MemEffectsOpInfo::Effects::Read,
                                            wgmmaScaledOp.getB(), "B");
      }
    }
    return info;
  }

  SmallVector<CommitKindDesc> getOutstandingReadCommitKinds() const override {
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

} // namespace mlir
