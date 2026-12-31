#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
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

#include "CodePartitionUtility.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "llvm/Support/ErrorHandling.h"

#include "mlir/IR/Verifier.h"
#include <cstdlib>
#include <set>

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Transforms/RegionUtils.h"
#include "ppu/include/Dialect/PPUWS/IR/Dialect.h"
#include "ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/STLExtras.h"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttpg = ::mlir::triton::ppu_gpu;
namespace ttppuws = ::mlir::triton::ppuws;
namespace mlir {
namespace ppu {

#define DEBUG_TYPE "tritongpu-warp-spec-lowering"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

// Lower to use GetCanonicalWarpIdOp.
// In PPU0017, each task is a warpgroup consisting of 4 warps.
static const int WARPS_PER_TASK = 4;
static const int THREADS_PER_TASK = 128;

Value getMBarrierPhaseBit(OpBuilder &builder, Operation *op,
                          bool emptyBarrier) {
  auto loc = op->getLoc();
  assert(isa<ttppuws::ProducerAcquireOp>(op) ||
         isa<ttppuws::ConsumerWaitOp>(op));
  Value curPhase;
  if (auto acq = dyn_cast<ttppuws::ProducerAcquireOp>(op))
    curPhase = acq.getPhase();
  else if (auto wait = dyn_cast<ttppuws::ConsumerWaitOp>(op))
    curPhase = wait.getPhase();
  if (emptyBarrier) {
    // curPhase = curPhase xor True for emptyBarrier.
    Value _1_1b = arith::ConstantIntOp::create(builder, loc, 1, 1);
    curPhase = mlir::arith::XOrIOp::create(builder, loc, curPhase, _1_1b);
  }
  LLVM_DEBUG(curPhase.dump());
  return curPhase;
}

void processProducerAcquireOp(OpBuilder &builder, ttppuws::ProducerAcquireOp op,
                              Value bufferEmpty) {
  auto loc = op.getLoc();
  Value phase = getMBarrierPhaseBit(builder, op, true);
  auto i32Ty = builder.getIntegerType(32);
  phase = arith::ExtUIOp::create(builder, loc, i32Ty, phase);
  auto waitOp = ttpg::WaitBarrierOp::create(builder, loc, bufferEmpty, phase);
  assert(op.getOperation()->hasAttr("async_task_id"));
  setAsyncTaskIds(waitOp, getAsyncTaskIds(op.getOperation()));
}

void processProducerCommitOp(OpBuilder &builder, ttppuws::ProducerCommitOp op,
                             Value bufferFull, ttppuws::TokenLoadType loadType,
                             unsigned fullCnt) {
  auto loc = op.getLoc();
  ttpg::ArriveBarrierOp arriveOp;

  if (loadType == ttppuws::TokenLoadType::TMALoadOp) {
    // Get the count from the barriers: trace the local_alloc for the barrier
    // then find the count from init_barrier
    arriveOp = ttpg::ArriveBarrierOp::create(builder, loc, bufferFull, fullCnt);
  } else {
    llvm::report_fatal_error(
        "PPU0017 warp specialization only supports TMA producer commits");
  }

  assert(op.getOperation()->hasAttr("async_task_id"));
  setAsyncTaskIds(arriveOp, getAsyncTaskIds(op.getOperation()));
}

void processConsumerWaitOp(OpBuilder &builder, ttppuws::ConsumerWaitOp op,
                           Value bufferFull) {
  auto loc = op.getLoc();
  Value phase = getMBarrierPhaseBit(builder, op, false);
  auto i32Ty = builder.getIntegerType(32);
  phase = arith::ExtUIOp::create(builder, loc, i32Ty, phase);
  auto waitOp = ttpg::WaitBarrierOp::create(builder, loc, bufferFull, phase);
  assert(op.getOperation()->hasAttr("async_task_id"));
  setAsyncTaskIds(waitOp, getAsyncTaskIds(op.getOperation()));
}

void processConsumerReleaseOp(OpBuilder &builder, ttppuws::ConsumerReleaseOp op,
                              Value bufferEmpty, int numCTAs,
                              unsigned emptyCnt) {
  auto loc = op.getLoc();
  auto arriveOp =
      ttpg::ArriveBarrierOp::create(builder, loc, bufferEmpty, emptyCnt);
  assert(op.getOperation()->hasAttr("async_task_id"));
  setAsyncTaskIds(arriveOp, getAsyncTaskIds(op.getOperation()));
}

void lowerTokenOperations(Operation *parentOp, int numCTAs,
                          int numConsumerGroups) {
  SmallVector<Operation *> deprecatedOps;
  SmallVector<Operation *> deprecatedTokenOps;
  DenseSet<Operation *> warpSpecOps;
  DenseMap<Operation *, Value> tokenToFull;
  DenseMap<Operation *, Value> tokenToEmpty;
  parentOp->walk([&](ttppuws::CreateTokenOp createTokenOp) {
    ttppuws::TokenLoadType loadType = createTokenOp.getLoadType();
    MLIRContext *context = createTokenOp.getContext();
    OpBuilder builder(createTokenOp);
    Location loc = createTokenOp.getLoc();

    Attribute sharedMemorySpace =
        triton::gpu::SharedMemorySpaceAttr::get(context);
    auto barrierCTALayout = ttg::CGAEncodingAttr::get1DLayout(context, numCTAs);
    auto barrierEncoding = ttg::SwizzledSharedEncodingAttr::get(
        context, 1, 1, 1, {0}, barrierCTALayout);
    Type barrierMemDescType = ttg::MemDescType::get(
        {createTokenOp.getNumBuffers(), numCTAs}, builder.getI64Type(),
        barrierEncoding, sharedMemorySpace,
        /*mutableMemory=*/true);
    Type singleBarrierMemDescType =
        ttg::MemDescType::get({numCTAs}, builder.getI64Type(), barrierEncoding,
                              sharedMemorySpace, /*mutableMemory=*/true);
    // These are created prior to warp_specialize.
    Value bufferFullArray = mlir::triton::gpu::LocalAllocOp::create(
        builder, loc, barrierMemDescType, Value());
    Value bufferEmptyArray = mlir::triton::gpu::LocalAllocOp::create(
        builder, loc, barrierMemDescType, Value());
    bufferFullArray.getDefiningOp()->setAttr(
        kWarpSpecializeGeneratedBarrierAttrName, builder.getUnitAttr());
    bufferEmptyArray.getDefiningOp()->setAttr(
        kWarpSpecializeGeneratedBarrierAttrName, builder.getUnitAttr());
    tokenToFull[createTokenOp.getOperation()] = bufferFullArray;
    tokenToEmpty[createTokenOp.getOperation()] = bufferEmptyArray;

    unsigned bufferFullCount =
        loadType == ttppuws::TokenLoadType::TMALoadOp ? 1 : THREADS_PER_TASK;
    unsigned bufferEmptyCount = THREADS_PER_TASK;
    for (unsigned i = 0; i < createTokenOp.getNumBuffers(); i++) {
      Value idx = arith::ConstantIntOp::create(builder, loc, i, 32);
      Value barrierFullView = ttg::MemDescIndexOp::create(
          builder, loc, singleBarrierMemDescType, bufferFullArray, idx);
      // EmptyView is used for ConsumerRelease and ProducerAcquire.
      // FullView is for ConsumerWait and ProducerCommit.
      ttpg::InitBarrierOp::create(builder, loc, barrierFullView,
                                  bufferFullCount);

      Value barrierEmptyView = ttg::MemDescIndexOp::create(
          builder, loc, singleBarrierMemDescType, bufferEmptyArray, idx);
      ttpg::InitBarrierOp::create(builder, loc, barrierEmptyView,
                                  bufferEmptyCount);
    }

    assert(numCTAs == 1 && "remote CTA is not supported yet");
    mlir::gpu::BarrierOp::create(builder, loc);

    // Helper function for extracting one index from bufferFullArray.
    auto extractBufferFull = [&](Location loc, Value idx) -> Value {
      return ttg::MemDescIndexOp::create(builder, loc, singleBarrierMemDescType,
                                         bufferFullArray, idx);
    };

    // Helper function for extracting one index from bufferEmptyArray.
    auto extractBufferEmpty = [&](Location loc, Value idx) -> Value {
      return ttg::MemDescIndexOp::create(builder, loc, singleBarrierMemDescType,
                                         bufferEmptyArray, idx);
    };
    auto handleOneUser = [&](Operation *user) -> bool {
      // Here builder is at the user, make sure usage of values outside of
      // warp_specialize is via capture if user is in a partition region.
      // We need bufferFullArray and bufferEmptyArray.
      if (auto op = dyn_cast<ttppuws::ProducerAcquireOp>(user)) {
        Value bufferEmpty = extractBufferEmpty(loc, op.getIdx());
        auto pOp = user->getParentOp();
        assert(user->hasAttr("async_task_id"));
        setAsyncTaskIds(bufferEmpty.getDefiningOp(), getAsyncTaskIds(user));
        processProducerAcquireOp(builder, op, bufferEmpty);
        deprecatedOps.push_back(user);
        return true;
      } else if (auto op = dyn_cast<ttppuws::ProducerCommitOp>(user)) {
        Value bufferFull = extractBufferFull(loc, op.getIdx());
        assert(user->hasAttr("async_task_id"));
        setAsyncTaskIds(bufferFull.getDefiningOp(), getAsyncTaskIds(user));
        processProducerCommitOp(builder, op, bufferFull, loadType,
                                bufferFullCount);
        deprecatedOps.push_back(user);
        return true;
      } else if (auto op = dyn_cast<ttppuws::ConsumerWaitOp>(user)) {
        Value bufferFull = extractBufferFull(loc, op.getIdx());
        assert(user->hasAttr("async_task_id"));
        setAsyncTaskIds(bufferFull.getDefiningOp(), getAsyncTaskIds(user));
        processConsumerWaitOp(builder, op, bufferFull);
        deprecatedOps.push_back(user);
        return true;
      } else if (auto op = dyn_cast<ttppuws::ConsumerReleaseOp>(user)) {
        Value bufferEmpty = extractBufferEmpty(loc, op.getIdx());
        assert(user->hasAttr("async_task_id"));
        setAsyncTaskIds(bufferEmpty.getDefiningOp(), getAsyncTaskIds(user));
        processConsumerReleaseOp(builder, op, bufferEmpty, numCTAs,
                                 bufferEmptyCount);
        deprecatedOps.push_back(user);
        return true;
      }
      return false;
    };

    // Process token users: ProducerAcquireOp, ProducerCommitOp, ConsumerWaitOp,
    // and ConsumerReleaseOp.
    for (OpOperand &use : createTokenOp.getResult().getUses()) {
      Operation *user = use.getOwner();
      builder.setInsertionPoint(user);
      bool handled = handleOneUser(user);
      if (auto wsOp = dyn_cast<ttg::WarpSpecializePartitionsOp>(user)) {
        unsigned opndNum = use.getOperandNumber();
        // Handle the regions. Trace uses of the argument corresponding to the
        // captured value.
        for (Region &region : wsOp.getPartitionRegions()) {
          LDBG("-- region " << region.getNumArguments());
          auto tArg = region.getArgument(opndNum);
          for (Operation *tUser : tArg.getUsers()) {
            builder.setInsertionPoint(tUser);
            // Use of TokenOp via capture of warp_specialize.
            handleOneUser(tUser);
          }
        }
        warpSpecOps.insert(user);
      } else if (!handled) {
        llvm_unreachable("Unexpected user of token");
      }
    }

    deprecatedTokenOps.push_back(createTokenOp);
  });
  for (auto op : deprecatedOps) {
    LLVM_DEBUG({
      LDBG("erasing deprecatedOps");
      op->dump();
    });
    op->erase();
  }
  unsigned tokenRemoval = 0;
  // Map from tokenOp to bufferFullArray, bufferEmptyArray.
  // If a tokenOp is used by warp_specialize, remove it and add
  // buffer[Full|Empty]Array.

  for (auto op : deprecatedTokenOps) {
    LLVM_DEBUG({
      LDBG("erasing deprecatedOps");
      op->dump();
    });
    ++tokenRemoval;
    if (auto tokenOp = dyn_cast<ttppuws::CreateTokenOp>(op)) {
      // Check to see if it is used by warpSpec. If yes, eraseOperand and
      // eraseArgument.
      for (OpOperand &use : llvm::make_early_inc_range(tokenOp->getUses())) {
        Operation *user = use.getOwner();
        if (auto wsOp = dyn_cast<ttg::WarpSpecializePartitionsOp>(user)) {
          unsigned opndNum = use.getOperandNumber();
          LDBG("wsOp user numOperands: " << wsOp->getNumOperands() << " idx "
                                         << opndNum);

          LLVM_DEBUG({
            LDBG("prior to erasing " << tokenRemoval);
            parentOp->dump();
          });
          wsOp->eraseOperand(opndNum);
          Value empty = tokenToEmpty[op];
          Value full = tokenToFull[op];
          wsOp->insertOperands(wsOp.getNumOperands(), full);
          wsOp->insertOperands(wsOp.getNumOperands(), empty);
          // Handle the regions.
          for (Region &region : wsOp.getPartitionRegions()) {
            LDBG("-- region " << region.getNumArguments());
            auto tArg = region.getArgument(opndNum);
            for (Operation *tUser : tArg.getUsers()) {
              LLVM_DEBUG({
                LDBG("user for arg");
                tUser->dump();
              });
            }
            region.eraseArgument(opndNum);
            BlockArgument arg =
                region.addArgument(full.getType(), full.getLoc());
            replaceAllUsesInRegionWith(full, arg, region);
            BlockArgument arg2 =
                region.addArgument(empty.getType(), empty.getLoc());
            replaceAllUsesInRegionWith(empty, arg2, region);
          }
        }
      }
    }
    op->erase();
  }

  assert(numCTAs == 1 && "remote CTA is not supported yet");
  LLVM_DEBUG({
    LDBG("after lowering");
    parentOp->dump();
  });
}

// Helper: check if two values in two sibling WarpSpecializePartitionsOp regions
// compute the exact same CTA-uniform expression (up to bounded recursion
// depth).
static bool areUniformEquivalent(Value a, Block *blkA, Value b, Block *blkB,
                                 unsigned depth = 0) {
  if (a == b)
    return true;
  if (!a || !b || a.getType() != b.getType() || depth > 8)
    return false;
  if (auto ca = a.getDefiningOp<arith::ConstantIntOp>()) {
    if (auto cb = b.getDefiningOp<arith::ConstantIntOp>())
      return ca.value() == cb.value();
    return false;
  }
  if (auto ba = dyn_cast<BlockArgument>(a)) {
    if (auto bb = dyn_cast<BlockArgument>(b))
      return ba.getOwner() == blkA && bb.getOwner() == blkB &&
             ba.getArgNumber() == bb.getArgNumber();
    return false;
  }
  Operation *opA = a.getDefiningOp();
  Operation *opB = b.getDefiningOp();
  if (!opA || !opB || opA->getName() != opB->getName() ||
      opA->getNumOperands() != opB->getNumOperands() ||
      opA->getNumRegions() != 0)
    return false;
  if (!isPure(opA) &&
      !isa<triton::GetProgramIdOp, triton::GetNumProgramsOp>(opA))
    return false;
  auto attrsMatchIgnoringTask = [](Operation *x, Operation *y) {
    for (NamedAttribute na : x->getAttrs()) {
      if (na.getName().getValue().contains("task_id"))
        continue;
      if (y->getAttr(na.getName()) != na.getValue())
        return false;
    }
    for (NamedAttribute na : y->getAttrs()) {
      if (na.getName().getValue().contains("task_id"))
        continue;
      if (x->getAttr(na.getName()) != na.getValue())
        return false;
    }
    return true;
  };
  if (!attrsMatchIgnoringTask(opA, opB))
    return false;
  if (cast<OpResult>(a).getResultNumber() !=
      cast<OpResult>(b).getResultNumber())
    return false;
  for (auto [oa, ob] : llvm::zip(opA->getOperands(), opB->getOperands())) {
    if (!areUniformEquivalent(oa, blkA, ob, blkB, depth + 1))
      return false;
  }
  return true;
}

// Generic FA3-style Intra-Iteration 2-Dot WGMMA Overlap + 2-Consumer-WG
// Ping-Pong Scheduler Barrier pipeliner for consumer loops inside
// warp_specialize partitions.
static void pipelineConsumerTwoDotWGMMA(triton::FuncOp funcOp,
                                        unsigned numConsumerGroups) {
  if (const char *env = std::getenv("TRITON_PPU_WS_2DOT_OVERLAP")) {
    if (std::string(env) == "0")
      return;
  }
  int pingPongMode =
      1; // 0=off, 1=arrive after wait(1), 2=arrive after PV issue
  if (const char *env = std::getenv("TRITON_PPU_WS_PINGPONG"))
    pingPongMode = std::atoi(env);

  struct LoopEntry {
    scf::ForOp forOp;
    ttg::WarpSpecializePartitionsOp wsPartOp;
    unsigned partIdx;
    Block *partBlock;
  };
  SmallVector<LoopEntry> entries;
  funcOp.walk([&](ttg::WarpSpecializePartitionsOp wsOp) {
    for (auto [pIdx, region] : llvm::enumerate(wsOp.getPartitionRegions())) {
      if (region.empty())
        continue;
      Block *pBlk = &region.front();
      for (Operation &op : *pBlk) {
        if (auto forOp = dyn_cast<scf::ForOp>(&op))
          entries.push_back({forOp, wsOp, static_cast<unsigned>(pIdx), pBlk});
      }
    }
  });

  // First pass: validate which entries qualify for 2-dot overlap so we can
  // decide whether a 2-consumer-WG pair qualifies for Ping-Pong scheduling.
  struct AnalyzedLoop {
    LoopEntry entry;
    ttpg::WarpGroupDotOp dot1, dot2;
    int accArgIdx, cntArgIdx;
    Value accArg, cntArg;
    scf::YieldOp yieldOp;
    SmallVector<Operation *> idxOps, qkOps, kRelOps, pvOps, vRelOps, midPreOps,
        midAccOps;
  };
  std::vector<AnalyzedLoop> analyzed;

  for (const LoopEntry &entry : entries) {
    scf::ForOp forOp = entry.forOp;
    Block *body = forOp.getBody();
    bool erasedAny = true;
    while (erasedAny) {
      erasedAny = false;
      SmallVector<Operation *> toErase;
      for (Operation &op : body->without_terminator()) {
        bool isDeadCopyAlloc = false;
        if (auto la = dyn_cast<ttg::LocalAllocOp>(&op))
          isDeadCopyAlloc = static_cast<bool>(la.getSrc());
        if (op.use_empty() &&
            (isPure(&op) || isDeadCopyAlloc ||
             isa<arith::DivUIOp, arith::RemUIOp, ttg::LocalLoadOp>(&op))) {
          toErase.push_back(&op);
        }
      }
      for (Operation *op : llvm::reverse(toErase)) {
        op->erase();
        erasedAny = true;
      }
    }
    auto yieldOp = cast<scf::YieldOp>(body->getTerminator());

    SmallVector<ttpg::WarpGroupDotOp> dots;
    for (Operation &op : body->without_terminator()) {
      if (auto d = dyn_cast<ttpg::WarpGroupDotOp>(&op))
        dots.push_back(d);
    }
    if (dots.size() != 2)
      continue;
    ttpg::WarpGroupDotOp dot1 = dots[0];
    ttpg::WarpGroupDotOp dot2 = dots[1];
    if (dot1.getIsAsync() || dot2.getIsAsync())
      continue;
    if (!forOp.isDefinedOutsideOfLoop(dot1.getC()))
      continue;

    int accArgIdx = -1;
    for (auto [idx, val] : llvm::enumerate(yieldOp.getOperands())) {
      if (val == dot2.getResult()) {
        accArgIdx = static_cast<int>(idx);
        break;
      }
    }
    if (accArgIdx < 0)
      continue;
    Value accArg = forOp.getRegionIterArg(accArgIdx);

    ttpg::WaitBarrierOp kWait = nullptr, vWait = nullptr;
    ttpg::ArriveBarrierOp kArrive = nullptr, vArrive = nullptr;
    for (Operation &op : body->without_terminator()) {
      if (auto wb = dyn_cast<ttpg::WaitBarrierOp>(&op)) {
        if (wb->isBeforeInBlock(dot1))
          kWait = wb;
        else if (dot1->isBeforeInBlock(wb) && wb->isBeforeInBlock(dot2))
          vWait = wb;
      } else if (auto ab = dyn_cast<ttpg::ArriveBarrierOp>(&op)) {
        if (dot1->isBeforeInBlock(ab) && ab->isBeforeInBlock(dot2)) {
          if (!kArrive)
            kArrive = ab;
        } else if (dot2->isBeforeInBlock(ab)) {
          if (!vArrive)
            vArrive = ab;
        }
      }
    }
    if (!kWait || !kArrive || !vWait || !vArrive)
      continue;

    auto getBarrierIndexOp = [](Value bar) -> ttg::MemDescIndexOp {
      return dyn_cast_or_null<ttg::MemDescIndexOp>(bar.getDefiningOp());
    };
    auto kFullIdxOp = getBarrierIndexOp(kWait.getAlloc());
    auto kEmptyIdxOp = getBarrierIndexOp(kArrive.getAlloc());
    auto vFullIdxOp = getBarrierIndexOp(vWait.getAlloc());
    auto vEmptyIdxOp = getBarrierIndexOp(vArrive.getAlloc());
    if (!kFullIdxOp || !kEmptyIdxOp || !vFullIdxOp || !vEmptyIdxOp)
      continue;
    auto getDepth = [](ttg::MemDescIndexOp idxOp) -> int64_t {
      auto ty = cast<ttg::MemDescType>(idxOp.getSrc().getType());
      return ty.getShape().empty() ? 0 : ty.getShape()[0];
    };
    if (getDepth(kFullIdxOp) < 2 || getDepth(kEmptyIdxOp) < 2 ||
        getDepth(vFullIdxOp) < 2 || getDepth(vEmptyIdxOp) < 2)
      continue;

    int cntArgIdx = -1;
    Operation *cntIncOp = nullptr;
    for (auto [idx, val] : llvm::enumerate(yieldOp.getOperands())) {
      auto addOp = dyn_cast_or_null<arith::AddIOp>(val.getDefiningOp());
      if (!addOp || !val.getType().isInteger(64))
        continue;
      Value iterArg = forOp.getRegionIterArg(idx);
      if (addOp.getLhs() == iterArg) {
        if (auto c = addOp.getRhs().getDefiningOp<arith::ConstantIntOp>()) {
          if (c.value() == 1) {
            cntArgIdx = static_cast<int>(idx);
            cntIncOp = addOp;
            break;
          }
        }
      }
    }
    if (cntArgIdx < 0 || !cntIncOp)
      continue;
    Value cntArg = forOp.getRegionIterArg(cntArgIdx);

    bool cleanTail = true;
    for (Operation *it = vArrive->getNextNode(); it != yieldOp;
         it = it->getNextNode()) {
      if (it == cntIncOp)
        continue;
      if (!isPure(it)) {
        cleanTail = false;
        break;
      }
      for (Value v : it->getOperands()) {
        if (v == dot2.getResult())
          cleanTail = false;
      }
    }
    if (!cleanTail)
      continue;

    for (Operation &op :
         llvm::make_early_inc_range(body->without_terminator())) {
      if (isa<arith::ConstantOp>(&op))
        op.moveBefore(forOp);
    }

    DenseSet<Operation *> idxOpSet;
    SmallVector<Operation *> worklist;
    auto pushDef = [&](Value v) {
      if (!v)
        return;
      if (Operation *d = v.getDefiningOp())
        if (d->getBlock() == body && idxOpSet.insert(d).second)
          worklist.push_back(d);
    };
    pushDef(kFullIdxOp.getIndex());
    pushDef(kEmptyIdxOp.getIndex());
    pushDef(vFullIdxOp.getIndex());
    pushDef(vEmptyIdxOp.getIndex());
    pushDef(kWait.getPhase());
    pushDef(vWait.getPhase());
    auto pushSmemIdx = [&](Value v) {
      Value cur = v;
      while (Operation *d = cur.getDefiningOp()) {
        if (d->getBlock() != body)
          break;
        if (auto idxOp = dyn_cast<ttg::MemDescIndexOp>(d)) {
          pushDef(idxOp.getIndex());
          break;
        }
        if (isa<ttg::MemDescTransOp, ttg::MemDescSubsliceOp,
                ttg::MemDescReshapeOp>(d)) {
          cur = d->getOperand(0);
          continue;
        }
        break;
      }
    };
    pushSmemIdx(dot1.getA());
    pushSmemIdx(dot1.getB());
    pushSmemIdx(dot2.getB());

    bool idxValid = true;
    while (!worklist.empty()) {
      Operation *cur = worklist.pop_back_val();
      bool okIdxOp = isPure(cur) || isa<arith::DivUIOp, arith::RemUIOp>(cur);
      if (cur->getNumRegions() > 0 || !okIdxOp) {
        idxValid = false;
        break;
      }
      for (Value operand : cur->getOperands()) {
        if (operand == cntArg || forOp.isDefinedOutsideOfLoop(operand))
          continue;
        if (Operation *d = operand.getDefiningOp()) {
          if (d->getBlock() == body) {
            if (idxOpSet.insert(d).second)
              worklist.push_back(d);
          } else {
            idxValid = false;
            break;
          }
        } else {
          idxValid = false;
          break;
        }
      }
    }
    if (!idxValid)
      continue;

    DenseSet<Operation *> qkOpSet{kFullIdxOp, kWait, dot1};
    auto collectSmemViews = [&](Value v, DenseSet<Operation *> &set) -> bool {
      Value cur = v;
      while (Operation *d = cur.getDefiningOp()) {
        if (d->getBlock() != body)
          return true;
        if (isa<ttg::MemDescIndexOp, ttg::MemDescTransOp,
                ttg::MemDescSubsliceOp, ttg::MemDescReshapeOp>(d)) {
          set.insert(d);
          if (auto idxOp = dyn_cast<ttg::MemDescIndexOp>(d)) {
            Operation *idxDef = idxOp.getIndex().getDefiningOp();
            if (!idxDef || !idxOpSet.contains(idxDef))
              return false;
            return forOp.isDefinedOutsideOfLoop(idxOp.getSrc());
          }
          cur = d->getOperand(0);
          continue;
        }
        return false;
      }
      return forOp.isDefinedOutsideOfLoop(cur);
    };
    if (!collectSmemViews(dot1.getA(), qkOpSet) ||
        !collectSmemViews(dot1.getB(), qkOpSet))
      continue;

    DenseSet<Operation *> pvOpSet{vFullIdxOp, vWait, dot2};
    if (!collectSmemViews(dot2.getB(), pvOpSet))
      continue;

    DenseSet<Operation *> kRelSet{kEmptyIdxOp, kArrive};
    DenseSet<Operation *> vRelSet{vEmptyIdxOp, vArrive};

    DenseSet<Operation *> midAccSet;
    for (Operation &op : body->without_terminator()) {
      if (idxOpSet.contains(&op) || qkOpSet.contains(&op) ||
          pvOpSet.contains(&op) || kRelSet.contains(&op) ||
          vRelSet.contains(&op) || &op == cntIncOp)
        continue;
      bool depAcc = false;
      op.walk([&](Operation *sub) {
        for (Value v : sub->getOperands()) {
          if (v == accArg ||
              (v.getDefiningOp() && midAccSet.contains(v.getDefiningOp())))
            depAcc = true;
        }
      });
      if (depAcc)
        midAccSet.insert(&op);
    }
    Value pVal = dot2.getA();
    while (Operation *d = pVal.getDefiningOp()) {
      if (d->getBlock() != body)
        break;
      if (isa<ttg::ConvertLayoutOp, arith::TruncFOp>(d)) {
        midAccSet.insert(d);
        pVal = d->getOperand(0);
      } else {
        break;
      }
    }

    AnalyzedLoop al;
    al.entry = entry;
    al.dot1 = dot1;
    al.dot2 = dot2;
    al.accArgIdx = accArgIdx;
    al.cntArgIdx = cntArgIdx;
    al.accArg = accArg;
    al.cntArg = cntArg;
    al.yieldOp = yieldOp;
    for (Operation &op : body->without_terminator()) {
      if (&op == cntIncOp)
        continue;
      if (idxOpSet.contains(&op))
        al.idxOps.push_back(&op);
      else if (qkOpSet.contains(&op))
        al.qkOps.push_back(&op);
      else if (kRelSet.contains(&op))
        al.kRelOps.push_back(&op);
      else if (pvOpSet.contains(&op))
        al.pvOps.push_back(&op);
      else if (vRelSet.contains(&op))
        al.vRelOps.push_back(&op);
      else if (midAccSet.contains(&op))
        al.midAccOps.push_back(&op);
      else
        al.midPreOps.push_back(&op);
    }

    bool safe = true;
    for (Operation *op : al.midPreOps) {
      op->walk([&](Operation *sub) {
        for (Value v : sub->getOperands()) {
          if (v == accArg || v == cntArg ||
              (v.getDefiningOp() && idxOpSet.contains(v.getDefiningOp())))
            safe = false;
          if (Operation *d = v.getDefiningOp())
            if (midAccSet.contains(d) || pvOpSet.contains(d))
              safe = false;
        }
      });
    }
    for (Operation *op : al.midAccOps) {
      op->walk([&](Operation *sub) {
        for (Value v : sub->getOperands()) {
          if (v == cntArg ||
              (v.getDefiningOp() && idxOpSet.contains(v.getDefiningOp())))
            safe = false;
          if (Operation *d = v.getDefiningOp())
            if (pvOpSet.contains(d))
              safe = false;
        }
      });
      for (Value res : op->getResults()) {
        for (Operation *user : res.getUsers())
          if (user == yieldOp)
            safe = false;
      }
    }
    if (!safe || !isa<RankedTensorType>(dot2.getA().getType()))
      continue;
    analyzed.push_back(std::move(al));
  }

  // Detect 2-consumer-WG ping-pong pairs: same WarpSpecializePartitionsOp,
  // exactly 2 consumer partitions with identical CTA-uniform loop bounds.
  DenseMap<Operation *, int> pingPongWg; // forOp -> 0 or 1
  DenseMap<Operation *, unsigned> pingPongThreads;
  if (pingPongMode > 0 && numConsumerGroups == 2) {
    DenseMap<Operation *, SmallVector<AnalyzedLoop *>> byWs;
    for (auto &al : analyzed)
      byWs[al.entry.wsPartOp].push_back(&al);
    ModuleOp mod = funcOp->getParentOfType<ModuleOp>();
    unsigned threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
    for (auto &[wsPtr, vec] : byWs) {
      if (vec.size() != 2)
        continue;
      AnalyzedLoop *a = vec[0];
      AnalyzedLoop *b = vec[1];
      if (a->entry.partIdx == b->entry.partIdx)
        continue;
      if (a->entry.partIdx > b->entry.partIdx)
        std::swap(a, b);
      auto parentWs =
          dyn_cast<ttg::WarpSpecializeOp>(a->entry.wsPartOp->getParentOp());
      if (!parentWs)
        continue;
      auto partWarps = parentWs.getPartitionNumWarps();
      if (a->entry.partIdx >= partWarps.size() ||
          b->entry.partIdx >= partWarps.size())
        continue;
      unsigned w0 = partWarps[a->entry.partIdx];
      unsigned w1 = partWarps[b->entry.partIdx];
      if (w0 != w1)
        continue;
      if (areUniformEquivalent(
              a->entry.forOp.getLowerBound(), a->entry.partBlock,
              b->entry.forOp.getLowerBound(), b->entry.partBlock) &&
          areUniformEquivalent(
              a->entry.forOp.getUpperBound(), a->entry.partBlock,
              b->entry.forOp.getUpperBound(), b->entry.partBlock) &&
          areUniformEquivalent(a->entry.forOp.getStep(), a->entry.partBlock,
                               b->entry.forOp.getStep(), b->entry.partBlock)) {
        pingPongWg[a->entry.forOp] = 0;
        pingPongWg[b->entry.forOp] = 1;
        unsigned totalThreads = 2 * w0 * threadsPerWarp;
        pingPongThreads[a->entry.forOp] = totalThreads;
        pingPongThreads[b->entry.forOp] = totalThreads;
        LDBG("Matched 2-WG ping-pong pair (threads="
             << totalThreads << ", mode=" << pingPongMode << ")");
      }
    }
  }

  for (auto &al : analyzed) {
    scf::ForOp forOp = al.entry.forOp;
    ttpg::WarpGroupDotOp dot1 = al.dot1;
    ttpg::WarpGroupDotOp dot2 = al.dot2;
    int accArgIdx = al.accArgIdx;
    int cntArgIdx = al.cntArgIdx;
    Value accArg = al.accArg;
    Value cntArg = al.cntArg;
    scf::YieldOp yieldOp = al.yieldOp;

    int ppWg = pingPongWg.contains(forOp) ? pingPongWg[forOp] : -1;
    unsigned ppThreads = ppWg >= 0 ? pingPongThreads[forOp] : 0;

    LDBG("Pipelining 2-dot consumer loop (ppWg=" << ppWg << ")");

    auto taskIds = getAsyncTaskIds(dot1);
    Location loc = forOp.getLoc();
    OpBuilder builder(forOp);
    auto setTasks = [&](Operation *op) {
      if (!taskIds.empty())
        setAsyncTaskIds(op, taskIds);
    };
    auto cloneList = [&](ArrayRef<Operation *> ops, IRMapping &map,
                         OpBuilder &b) {
      for (Operation *op : ops) {
        Operation *cloned = b.clone(*op, map);
        if (auto d = dyn_cast<ttpg::WarpGroupDotOp>(cloned))
          d.setIsAsync(true);
        setTasks(cloned);
      }
    };
    auto emitBarSync = [&](OpBuilder &b, int barId) {
      Value cBar = arith::ConstantIntOp::create(b, loc, barId, 32);
      Value cThr = arith::ConstantIntOp::create(b, loc, ppThreads, 32);
      setTasks(cBar.getDefiningOp());
      setTasks(cThr.getDefiningOp());
      auto op = NVVM::BarrierOp::create(b, loc, cBar, cThr, /*aligned=*/true);
      setTasks(op);
    };
    auto emitBarArrive = [&](OpBuilder &b, int barId) {
      Value cBar = arith::ConstantIntOp::create(b, loc, barId, 32);
      Value cThr = arith::ConstantIntOp::create(b, loc, ppThreads, 32);
      setTasks(cBar.getDefiningOp());
      setTasks(cThr.getDefiningOp());
      auto op =
          NVVM::BarrierArriveOp::create(b, loc, cBar, cThr, /*aligned=*/true);
      setTasks(op);
    };
    int myBar = (ppWg == 0) ? 8 : 9;
    int otherBar = (ppWg == 0) ? 9 : 8;

    Value lo = forOp.getLowerBound();
    Value hi = forOp.getUpperBound();
    Value step = forOp.getStep();
    Value hasIters =
        arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::slt, lo, hi);
    setTasks(hasIters.getDefiningOp());

    auto guardIf = scf::IfOp::create(builder, loc, forOp.getResultTypes(),
                                     hasIters, /*withElseRegion=*/true);
    setTasks(guardIf);
    {
      OpBuilder eb = OpBuilder::atBlockBegin(guardIf.elseBlock());
      auto y = scf::YieldOp::create(eb, loc, forOp.getInitArgs());
      setTasks(y);
    }

    OpBuilder tb = OpBuilder::atBlockBegin(guardIf.thenBlock());
    Value initCnt = forOp.getInitArgs()[cntArgIdx];
    Value c1_i64 = arith::ConstantIntOp::create(tb, loc, 1, 64);
    setTasks(c1_i64.getDefiningOp());

    // Prologue (t = 0):
    //   [WG1: sync(bar 9)] -> QK[0] -> wait(0) -> rel K[0]
    //   -> [WG0: arrive(bar 9), WG1: arrive(bar 8)] -> Softmax_pre(0) ->
    //   midAcc(0)
    if (ppWg == 1)
      emitBarSync(tb, myBar);

    IRMapping proMap;
    proMap.map(forOp.getInductionVar(), lo);
    for (unsigned i = 0; i < forOp.getNumRegionIterArgs(); ++i)
      proMap.map(forOp.getRegionIterArg(i), forOp.getInitArgs()[i]);
    cloneList(al.idxOps, proMap, tb);
    cloneList(al.qkOps, proMap, tb);
    auto qk0Wait = ttpg::WarpGroupDotWaitOp::create(
        tb, loc, ValueRange{proMap.lookup(dot1.getResult())}, 0);
    setTasks(qk0Wait);
    proMap.map(dot1.getResult(), qk0Wait.getResult(0));
    cloneList(al.kRelOps, proMap, tb);

    if (ppWg >= 0)
      emitBarArrive(tb, otherBar);

    cloneList(al.midPreOps, proMap, tb);
    cloneList(al.midAccOps, proMap, tb);

    // Steady-state loop for t = 0 .. N-2 (runs 0 times if N == 1).
    Value hiMinusStep = arith::SubIOp::create(tb, loc, hi, step);
    setTasks(hiMinusStep.getDefiningOp());

    SmallVector<Value> ssInits;
    for (unsigned i = 0; i < forOp.getNumRegionIterArgs(); ++i) {
      if (static_cast<int>(i) == accArgIdx)
        ssInits.push_back(proMap.lookup(dot2.getC()));
      else if (static_cast<int>(i) == cntArgIdx)
        ssInits.push_back(initCnt);
      else
        ssInits.push_back(proMap.lookupOrDefault(yieldOp.getOperand(i)));
    }
    unsigned pArgPos = ssInits.size();
    ssInits.push_back(proMap.lookup(dot2.getA()));

    auto ssFor = scf::ForOp::create(tb, loc, lo, hiMinusStep, step, ssInits);
    setTasks(ssFor);
    {
      OpBuilder lb = OpBuilder::atBlockBegin(ssFor.getBody());
      Value curIv = ssFor.getInductionVar();
      Value nextIv = arith::AddIOp::create(lb, loc, curIv, step);
      setTasks(nextIv.getDefiningOp());
      Value curCnt = ssFor.getRegionIterArg(cntArgIdx);
      Value nextCnt = arith::AddIOp::create(lb, loc, curCnt, c1_i64);
      setTasks(nextCnt.getDefiningOp());

      // 0) Ping-pong acquire: wait for other WG to hand off WGMMA turn!
      if (ppWg >= 0)
        emitBarSync(lb, myBar);

      // 1) Issue QK[t+1] (commit #1)
      IRMapping qkMap;
      qkMap.map(cntArg, nextCnt);
      cloneList(al.idxOps, qkMap, lb);
      cloneList(al.qkOps, qkMap, lb);
      Value qkNextRaw = qkMap.lookup(dot1.getResult());

      // 2) Issue PV[t] (commit #2)
      IRMapping pvMap;
      pvMap.map(cntArg, curCnt);
      pvMap.map(dot2.getA(), ssFor.getRegionIterArg(pArgPos));
      pvMap.map(dot2.getC(), ssFor.getRegionIterArg(accArgIdx));
      cloneList(al.idxOps, pvMap, lb);
      cloneList(al.pvOps, pvMap, lb);
      Value pvOut = pvMap.lookup(dot2.getResult());

      if (ppWg >= 0 && pingPongMode == 2)
        emitBarArrive(lb, otherBar);

      // 3) Wait ONLY for QK[t+1] (pendings = 1); PV[t] stays in flight!
      auto qkWait =
          ttpg::WarpGroupDotWaitOp::create(lb, loc, ValueRange{qkNextRaw}, 1);
      setTasks(qkWait);
      Value qkReady = qkWait.getResult(0);

      // 3.5) Ping-pong release: wake other WG for its WGMMA while we run
      // Softmax!
      if (ppWg >= 0 && pingPongMode == 1)
        emitBarArrive(lb, otherBar);

      // 4) Release K[t+1]
      cloneList(al.kRelOps, qkMap, lb);

      // 5) Softmax_pre(t+1, qkReady) -- 100% OVERLAPPED with PV[t]!
      IRMapping smMap;
      smMap.map(forOp.getInductionVar(), nextIv);
      for (unsigned i = 0; i < forOp.getNumRegionIterArgs(); ++i)
        smMap.map(forOp.getRegionIterArg(i), ssFor.getRegionIterArg(i));
      smMap.map(dot1.getResult(), qkReady);
      cloneList(al.midPreOps, smMap, lb);

      // 6) Wait for PV[t] (pendings = 0)
      auto pvWait =
          ttpg::WarpGroupDotWaitOp::create(lb, loc, ValueRange{pvOut}, 0);
      setTasks(pvWait);
      Value pvReady = pvWait.getResult(0);

      // 7) Release V[t]
      cloneList(al.vRelOps, pvMap, lb);

      // 8) midAcc(t+1)
      smMap.map(accArg, pvReady);
      cloneList(al.midAccOps, smMap, lb);

      // 9) Yield
      SmallVector<Value> ssYields;
      for (unsigned i = 0; i < forOp.getNumRegionIterArgs(); ++i) {
        if (static_cast<int>(i) == accArgIdx)
          ssYields.push_back(smMap.lookup(dot2.getC()));
        else if (static_cast<int>(i) == cntArgIdx)
          ssYields.push_back(nextCnt);
        else
          ssYields.push_back(smMap.lookupOrDefault(yieldOp.getOperand(i)));
      }
      ssYields.push_back(smMap.lookup(dot2.getA()));
      auto y = scf::YieldOp::create(lb, loc, ssYields);
      setTasks(y);
    }

    // Epilogue: [sync(myBar)] -> PV[N-1] -> wait(0) -> rel V[N-1] -> [WG0:
    // arrive(bar 9)]
    if (ppWg >= 0)
      emitBarSync(tb, myBar);

    Value lastCnt = ssFor.getResult(cntArgIdx);
    IRMapping epiPvMap;
    epiPvMap.map(cntArg, lastCnt);
    epiPvMap.map(dot2.getA(), ssFor.getResult(pArgPos));
    epiPvMap.map(dot2.getC(), ssFor.getResult(accArgIdx));
    cloneList(al.idxOps, epiPvMap, tb);
    cloneList(al.pvOps, epiPvMap, tb);
    auto finalWait = ttpg::WarpGroupDotWaitOp::create(
        tb, loc, ValueRange{epiPvMap.lookup(dot2.getResult())}, 0);
    setTasks(finalWait);
    cloneList(al.vRelOps, epiPvMap, tb);

    if (ppWg == 0)
      emitBarArrive(tb, otherBar);

    Value finalCnt = arith::AddIOp::create(tb, loc, lastCnt, c1_i64);
    setTasks(finalCnt.getDefiningOp());
    SmallVector<Value> finalVals;
    for (unsigned i = 0; i < forOp.getNumRegionIterArgs(); ++i) {
      if (static_cast<int>(i) == accArgIdx)
        finalVals.push_back(finalWait.getResult(0));
      else if (static_cast<int>(i) == cntArgIdx)
        finalVals.push_back(finalCnt);
      else
        finalVals.push_back(ssFor.getResult(i));
    }
    auto thenY = scf::YieldOp::create(tb, loc, finalVals);
    setTasks(thenY);

    forOp.replaceAllUsesWith(guardIf.getResults());
    forOp.erase();
  }
}

void doTokenLowering(triton::FuncOp &funcOp, unsigned numConsumerGroups) {
  ModuleOp mod = funcOp.getOperation()->getParentOfType<ModuleOp>();
  int numCTAs = ttg::TritonGPUDialect::getNumCTAs(mod);

  // lowerGetAsyncTaskIdOp(mod, numConsumerGroups);
  lowerTokenOperations(mod, numCTAs, numConsumerGroups);
  pipelineConsumerTwoDotWGMMA(funcOp, numConsumerGroups);
}

} // namespace ppu
} // namespace mlir
