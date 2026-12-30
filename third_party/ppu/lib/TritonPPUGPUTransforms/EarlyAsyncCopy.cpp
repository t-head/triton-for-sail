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

#include "Dialect/TritonPPUGPU/IR/Dialect.h"
#include "TritonPPUGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>

namespace mlir {
#define GEN_PASS_DEF_TRITONPPUGPUEARLYASYNCCOPYPASS
#include "TritonPPUGPUTransforms/Passes.h.inc"

namespace {

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttpg = mlir::triton::ppu_gpu;

static Operation *laterInBlock(Operation *a, Operation *b) {
  return (!a || !b) ? (a ? a : b) : (a->isBeforeInBlock(b) ? b : a);
}

static void traceMemDescRoots(Value val, SmallPtrSetImpl<Value> &roots,
                              bool &hasUnknown, bool *sawIndexOp = nullptr) {
  if (!isa<ttg::MemDescType>(val.getType()))
    return;
  SmallVector<Value, 8> worklist{val};
  SmallPtrSet<Value, 16> visited{val};
  auto enqueue = [&](Value v) {
    if (v && isa<ttg::MemDescType>(v.getType()) && visited.insert(v).second)
      worklist.push_back(v);
  };
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (Operation *def = cur.getDefiningOp()) {
      if (isa<ttg::LocalAllocOp>(def)) {
        roots.insert(cur);
      } else if (def->hasTrait<OpTrait::MemDescViewTrait>()) {
        if (sawIndexOp && isa<ttg::MemDescIndexOp>(def))
          *sawIndexOp = true;
        enqueue(def->getOperand(0));
      } else if (isa<ttpg::WarpGroupDotWaitOp>(def)) {
        unsigned idx = cast<OpResult>(cur).getResultNumber();
        if (idx < def->getNumOperands())
          enqueue(def->getOperand(idx));
        else
          hasUnknown = true;
      } else if (auto sel = dyn_cast<arith::SelectOp>(def)) {
        enqueue(sel.getTrueValue());
        enqueue(sel.getFalseValue());
      } else if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
        unsigned idx = cast<OpResult>(cur).getResultNumber();
        for (Block *blk : {ifOp.thenBlock(), ifOp.elseBlock()}) {
          if (!blk) {
            hasUnknown = true;
            continue;
          }
          if (auto y = dyn_cast<scf::YieldOp>(blk->getTerminator());
              y && idx < y.getNumOperands())
            enqueue(y.getOperand(idx));
          else
            hasUnknown = true;
        }
      } else {
        hasUnknown = true;
      }
      continue;
    }
    auto arg = cast<BlockArgument>(cur);
    Block *owner = arg.getOwner();
    Operation *parent = owner->getParentOp();
    if (auto pFor = dyn_cast<scf::ForOp>(parent)) {
      unsigned numIVs = pFor.getNumInductionVars();
      if (!owner->isEntryBlock() || arg.getArgNumber() < numIVs) {
        hasUnknown = true;
        continue;
      }
      unsigned idx = arg.getArgNumber() - numIVs;
      if (idx < pFor.getInitArgs().size())
        enqueue(pFor.getInitArgs()[idx]);
      else
        hasUnknown = true;
      if (auto y = dyn_cast<scf::YieldOp>(pFor.getBody()->getTerminator());
          y && idx < y.getNumOperands())
        enqueue(y.getOperand(idx));
      else
        hasUnknown = true;
    } else if (auto pWhile = dyn_cast<scf::WhileOp>(parent)) {
      unsigned idx = arg.getArgNumber();
      if (owner == pWhile.getBeforeBody()) {
        if (idx < pWhile.getInits().size())
          enqueue(pWhile.getInits()[idx]);
        else
          hasUnknown = true;
        if (auto y = dyn_cast<scf::YieldOp>(
                pWhile.getAfterBody()->getTerminator());
            y && idx < y.getNumOperands())
          enqueue(y.getOperand(idx));
        else
          hasUnknown = true;
      } else if (owner == pWhile.getAfterBody()) {
        if (auto cond = dyn_cast<scf::ConditionOp>(
                pWhile.getBeforeBody()->getTerminator());
            cond && idx < cond.getArgs().size())
          enqueue(cond.getArgs()[idx]);
        else
          hasUnknown = true;
      } else {
        hasUnknown = true;
      }
    } else if (auto ws = dyn_cast<ttg::WarpSpecializePartitionsOp>(parent)) {
      auto caps = ws.getParentOp().getExplicitCaptures();
      if (owner->isEntryBlock() && arg.getArgNumber() < caps.size())
        enqueue(caps[arg.getArgNumber()]);
      else
        hasUnknown = true;
    } else if (isa_and_nonnull<tt::FuncOp>(parent) && owner->isEntryBlock()) {
      roots.insert(cur);
    } else {
      hasUnknown = true;
    }
  }
}

static bool memDescTracesToRoot(Value v, Value root) {
  if (!isa<ttg::MemDescType>(v.getType()))
    return false;
  SmallPtrSet<Value, 4> roots;
  bool hasUnknown = false;
  traceMemDescRoots(v, roots, hasUnknown);
  return hasUnknown || roots.contains(root);
}

static Value getMultiBufferedAllocRoot(Value memDesc, scf::ForOp forOp) {
  SmallPtrSet<Value, 4> roots;
  bool hasUnknown = false, sawIndexOp = false;
  traceMemDescRoots(memDesc, roots, hasUnknown, &sawIndexOp);
  if (!sawIndexOp || hasUnknown || roots.size() != 1)
    return Value();
  Value root = *roots.begin();
  return (isa_and_nonnull<ttg::LocalAllocOp>(root.getDefiningOp()) &&
          forOp.isDefinedOutsideOfLoop(root))
             ? root
             : Value();
}

static bool isAsyncDotOp(Operation *op) {
  if (auto d = dyn_cast<ttpg::WarpGroupDotOp>(op))
    return d.getIsAsync();
  if (auto d = dyn_cast<ttpg::WarpGroupDotScaledOp>(op))
    return d.getIsAsync();
  return false;
}

static bool isHeavyComputeOp(Operation *op) {
  return op->walk([](Operation *n) {
             return isa<tt::DotOpInterface, tt::ReduceOp>(n)
                        ? WalkResult::interrupt()
                        : WalkResult::advance();
           }).wasInterrupted();
}

static bool isSyncOrBarrierOp(Operation *op) {
  return isa<ttg::AsyncWaitOp, ttg::LocalBarrierOp, gpu::BarrierOp,
             ttpg::FenceAsyncSharedOp, ttpg::WaitBarrierOp,
             ttpg::ArriveBarrierOp, ttpg::InitBarrierOp, ttpg::InvalBarrierOp,
             ttpg::BarrierExpectOp, ttpg::AsyncCopyMbarrierArriveOp,
             ttpg::ClusterArriveOp, ttpg::ClusterWaitOp, ttpg::TMAStoreWaitOp>(
      op);
}

static bool isKnownNoGlobalWriteOp(Operation *n) {
  if ((n->getNumRegions() == 0 && mlir::isMemoryEffectFree(n)) ||
      isa<scf::IfOp, scf::ForOp, scf::WhileOp, scf::YieldOp, scf::ConditionOp,
          ttg::MaskOp, ttg::MaskReturnOp, tt::ReduceOp, tt::ReduceReturnOp>(n))
    return true;
  if (auto cp = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(n))
    return !cp.getIsVolatile();
  if (auto mem = dyn_cast<MemoryEffectOpInterface>(n)) {
    SmallVector<MemoryEffects::EffectInstance, 4> effects;
    mem.getEffects(effects);
    return llvm::none_of(effects, [](const auto &eff) {
      return isa<MemoryEffects::Write, MemoryEffects::Free>(eff.getEffect()) &&
             eff.getResource() != ttg::SharedMemory::get();
    });
  }
  return isSyncOrBarrierOp(n) ||
         isa<ttg::AsyncCommitGroupOp, ttpg::WarpGroupDotWaitOp,
             ttpg::AsyncAIUCopyGlobalToLocalOp,
             ttpg::AsyncTMACopyGlobalToLocalOp, ttpg::AsyncTMAGatherOp>(n);
}

static bool isHardBarrierOp(Operation *op) {
  return op->walk([](Operation *n) {
             return (isSyncOrBarrierOp(n) || !isKnownNoGlobalWriteOp(n))
                        ? WalkResult::interrupt()
                        : WalkResult::advance();
           }).wasInterrupted();
}

static bool singleOpAccessesRoot(Operation *op, Value root) {
  return !op->hasTrait<OpTrait::MemDescViewTrait>() &&
         llvm::any_of(op->getOperands(),
                      [&](Value v) { return memDescTracesToRoot(v, root); });
}

static bool isHoistableSliceOp(Operation *op) {
  if (isa<tt::DotOpInterface>(op))
    return false;
  if (op->getNumRegions() == 0 && mlir::isMemoryEffectFree(op))
    return true;
  auto load = dyn_cast<tt::LoadOp>(op);
  return load && !load.getIsVolatile();
}

/// If a `local_load` feeds only immediately following dot(s) before `limitOp`
/// with no intervening dots/reduces, return the latest such dot so the early
/// `async_copy` issues right after dispatch and single-dot GEMMs stay intact.
static Operation *findImmediateDotConsumer(ttg::LocalLoadOp load,
                                           scf::ForOp forOp,
                                           Operation *limitOp) {
  Block *body = forOp.getBody();
  SmallVector<Value, 4> worklist{load.getResult()};
  SmallPtrSet<Value, 8> visited{load.getResult()};
  SmallPtrSet<Operation *, 4> consumerDots;
  Operation *latestDot = nullptr;
  while (!worklist.empty()) {
    for (Operation *user : worklist.pop_back_val().getUsers()) {
      if (user->getBlock() != body || !user->isBeforeInBlock(limitOp))
        return nullptr;
      if (isa<tt::DotOpInterface>(user)) {
        consumerDots.insert(user);
        latestDot = laterInBlock(latestDot, user);
      } else if (isa<ttg::ConvertLayoutOp, tt::TransOp, tt::ReshapeOp,
                     tt::SplitOp, tt::JoinOp>(user))
        for (Value res : user->getResults()) {
          if (visited.insert(res).second)
            worklist.push_back(res);
        }
      else
        return nullptr;
    }
  }
  for (Operation *cur = latestDot ? load->getNextNode() : nullptr;
       cur && cur != latestDot; cur = cur->getNextNode())
    if (!consumerDots.contains(cur) && isHeavyComputeOp(cur))
      return nullptr;
  return latestDot;
}

static bool mayHavePreLoopInFlightDot(scf::ForOp forOp, Value root) {
  auto containsDotOrCall = [&](Operation *op) {
    return op->walk([&](Operation *nested) {
               if ((isAsyncDotOp(nested) &&
                    singleOpAccessesRoot(nested, root)) ||
                   isa<tt::CallOp>(nested))
                 return WalkResult::interrupt();
               return WalkResult::advance();
             }).wasInterrupted();
  };
  Operation *cur = forOp;
  while (cur) {
    Block *blk = cur->getBlock();
    bool drained = false;
    for (Operation *prev = cur->getPrevNode(); prev;
         prev = prev->getPrevNode()) {
      if (auto waitOp = dyn_cast<ttpg::WarpGroupDotWaitOp>(prev)) {
        if (waitOp.getPendings() <= 0) {
          drained = true;
          break;
        }
        continue;
      }
      if (containsDotOrCall(prev))
        return true;
    }
    if (drained)
      return false;
    Operation *parent = blk->getParentOp();
    if (!parent)
      return true;
    if (isa<tt::FuncOp, ttg::WarpSpecializePartitionsOp>(parent))
      return !blk->isEntryBlock();
    if (isa<scf::IfOp>(parent)) {
      cur = parent;
      continue;
    }
    if (isa<scf::ForOp, scf::WhileOp>(parent)) {
      for (Region &reg : parent->getRegions())
        for (Block &b : reg)
          for (Operation &op : b.without_terminator())
            if (&op != cur && !op.isAncestor(cur) && containsDotOrCall(&op))
              return true;
      cur = parent;
      continue;
    }
    return true;
  }
  return false;
}

static bool containsPartialAsyncWaitOrCall(Operation *op) {
  return op->walk([](Operation *n) {
             if (auto w = dyn_cast<ttg::AsyncWaitOp>(n))
               return w.getNum() > 0 ? WalkResult::interrupt()
                                     : WalkResult::advance();
             return isa<tt::CallOp>(n) ? WalkResult::interrupt()
                                       : WalkResult::advance();
           }).wasInterrupted();
}

static bool hasReachablePostLoopPartialAsyncWait(scf::ForOp forOp) {
  Operation *curOp = forOp;
  while (curOp) {
    Block *blk = curOp->getBlock();
    bool drained = false;
    for (Operation *next = curOp->getNextNode(); next;
         next = next->getNextNode()) {
      if (auto w = dyn_cast<ttg::AsyncWaitOp>(next)) {
        if (w.getNum() > 0)
          return true;
        drained = true;
        break;
      }
      if (containsPartialAsyncWaitOrCall(next))
        return true;
    }
    if (drained)
      return false;
    Operation *term = blk->getTerminator();
    if (term && term->getNumSuccessors() > 0)
      return true;
    Operation *parent = blk->getParentOp();
    if (!parent || isa<tt::FuncOp, ttg::WarpSpecializePartitionsOp>(parent))
      return false;
    if (isa<scf::IfOp>(parent)) {
      curOp = parent;
      continue;
    }
    if (isa<scf::ForOp>(parent)) {
      bool drainedBefore = false;
      for (Operation &op : blk->without_terminator()) {
        if (&op == curOp)
          break;
        if (auto w = dyn_cast<ttg::AsyncWaitOp>(&op)) {
          if (w.getNum() > 0)
            return true;
          drainedBefore = true;
          break;
        }
        if (containsPartialAsyncWaitOrCall(&op))
          return true;
      }
      if (!drainedBefore && containsPartialAsyncWaitOrCall(curOp))
        return true;
      curOp = parent;
      continue;
    }
    return true;
  }
  return false;
}

struct WaitSpec {
  ttg::AsyncWaitOp waitOp;
  SmallVector<std::pair<ttg::AsyncCommitGroupOp, int>, 4> origins;
};

static bool traceWaitTokenOrigin(Value tok, scf::ForOp forOp,
                                 std::pair<ttg::AsyncCommitGroupOp, int> &out) {
  Block *body = forOp.getBody();
  auto yieldOp = cast<scf::YieldOp>(body->getTerminator());
  unsigned numIVs = forOp.getNumInductionVars();
  Value cur = tok;
  int depth = 0;
  SmallPtrSet<Value, 8> visited;
  while (visited.insert(cur).second) {
    if (forOp.isDefinedOutsideOfLoop(cur)) {
      out = {nullptr, 0};
      return true;
    }
    if (Operation *def = cur.getDefiningOp()) {
      auto commit = dyn_cast<ttg::AsyncCommitGroupOp>(def);
      if (!commit || def->getBlock() != body)
        return false;
      out = {commit, depth};
      return true;
    }
    auto arg = dyn_cast<BlockArgument>(cur);
    if (!arg || arg.getOwner() != body || arg.getArgNumber() < numIVs)
      return false;
    unsigned idx = arg.getArgNumber() - numIVs;
    if (idx >= yieldOp.getNumOperands())
      return false;
    cur = yieldOp.getOperand(idx);
    ++depth;
  }
  out = {nullptr, 0};
  return true;
}

static void updateAsyncWaitNums(scf::ForOp forOp, ArrayRef<WaitSpec> specs) {
  Block *body = forOp.getBody();
  SmallVector<ttg::AsyncCommitGroupOp, 16> commits;
  for (Operation &op : body->without_terminator())
    if (auto c = dyn_cast<ttg::AsyncCommitGroupOp>(&op))
      commits.push_back(c);
  int total = static_cast<int>(commits.size());
  DenseMap<Operation *, int> rankAfter;
  for (int i = 0; i < total; ++i)
    rankAfter[commits[i]] = total - 1 - i;

  auto countCommits = [](Operation *start, Operation *end) {
    int n = 0;
    for (Operation *op = start; op && op != end; op = op->getNextNode())
      n += isa<ttg::AsyncCommitGroupOp>(op);
    return n;
  };
  for (const WaitSpec &spec : specs) {
    ttg::AsyncWaitOp waitOp = spec.waitOp;
    int origNum = waitOp.getNum();
    if (origNum <= 0)
      continue;
    int beforeWait = countCommits(&body->front(), waitOp);
    int minSteady = origNum;
    for (auto [commit, depth] : spec.origins) {
      if (!commit)
        continue;
      if (depth == 0) {
        minSteady =
            std::min(minSteady, countCommits(commit->getNextNode(), waitOp));
      } else if (auto it = rankAfter.find(commit); it != rankAfter.end()) {
        minSteady =
            std::min(minSteady, it->second + (depth - 1) * total + beforeWait);
      } else {
        minSteady = 0;
        break;
      }
    }
    if (minSteady < origNum)
      waitOp.setNum(std::max(0, minSteady));
  }
}

struct HoistCandidate {
  ttg::AsyncCopyGlobalToLocalOp copyOp;
  ttg::AsyncCommitGroupOp commitOp;
  Operation *insertAfter;
  SmallPtrSet<Operation *, 32> sliceOps;
};

static void runOnForOp(scf::ForOp forOp) {
  Block *body = forOp.getBody();
  if (!body || body->empty())
    return;

  // Bail out if any yielded async token escapes to anything other than wait 0,
  // or if a partial async_wait (including tokenless waits) is reachable after
  // the loop before a wait 0 drains all groups.
  for (OpResult res : forOp.getResults())
    if (isa<ttg::AsyncTokenType>(res.getType()))
      for (Operation *user : res.getUsers())
        if (auto w = dyn_cast<ttg::AsyncWaitOp>(user); !w || w.getNum() > 0)
          return;
  if (hasReachablePostLoopPartialAsyncWait(forOp))
    return;

  SmallVector<WaitSpec, 4> waitSpecs;
  SmallPtrSet<Operation *, 16> openCopyAfter;
  DenseMap<Value, unsigned> rootWriteCount;
  SmallVector<std::pair<ttg::AsyncCopyGlobalToLocalOp, Value>, 16> copyEntries;
  unsigned openCopies = 0;
  for (Operation &op : body->without_terminator()) {
    if (op.getNumRegions() > 0 &&
        op.walk([](Operation *n) {
            return isa<ttg::AsyncCopyGlobalToLocalOp,
                       ttpg::AsyncAIUCopyGlobalToLocalOp,
                       ttg::AsyncCommitGroupOp, ttg::AsyncWaitOp>(n)
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          }).wasInterrupted())
      return;
    if (auto waitOp = dyn_cast<ttg::AsyncWaitOp>(&op)) {
      WaitSpec spec{waitOp, {}};
      if (waitOp.getNum() > 0) {
        if (waitOp.getAsyncToken().empty())
          return;
        for (Value tok : waitOp.getAsyncToken()) {
          std::pair<ttg::AsyncCommitGroupOp, int> origin;
          if (!traceWaitTokenOrigin(tok, forOp, origin))
            return;
          spec.origins.push_back(origin);
        }
      }
      waitSpecs.push_back(std::move(spec));
    } else if (auto copyOp = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(&op)) {
      Value root = getMultiBufferedAllocRoot(copyOp.getResult(), forOp);
      if (root)
        ++rootWriteCount[root];
      if (!copyOp.getIsVolatile() && openCopies == 0 && root &&
          copyOp.getToken().hasOneUse())
        copyEntries.push_back({copyOp, root});
      ++openCopies;
    } else if (isa<ttpg::AsyncAIUCopyGlobalToLocalOp>(&op)) {
      ++openCopies;
    } else if (isa<ttg::AsyncCommitGroupOp>(&op)) {
      openCopies = 0;
    }
    if (openCopies > 0)
      openCopyAfter.insert(&op);
  }
  if (copyEntries.empty())
    return;

  SmallVector<HoistCandidate, 16> candidates;
  for (auto [copyOp, root] : copyEntries) {
    if (rootWriteCount[root] != 1)
      continue;
    auto commitOp =
        dyn_cast<ttg::AsyncCommitGroupOp>(*copyOp.getToken().getUsers().begin());
    if (!commitOp || commitOp->getBlock() != body ||
        commitOp.getInputTokens().size() != 1 ||
        commitOp.getInputTokens()[0] != copyOp.getToken())
      continue;
    bool cleanPair = true;
    for (Operation *c = copyOp->getNextNode(); c && c != commitOp;
         c = c->getNextNode())
      if (c->getNumRegions() > 0 || isSyncOrBarrierOp(c) ||
          isa<ttg::AsyncCopyGlobalToLocalOp, ttpg::AsyncAIUCopyGlobalToLocalOp,
              ttg::AsyncCommitGroupOp>(c)) {
        cleanPair = false;
        break;
      }
    if (!cleanPair)
      continue;

    Operation *lastAccess = nullptr, *lastHardBarrier = nullptr;
    // Simulate in-flight async dots across both pre-loop entry (iter 0) and
    // loop backedges (iter 1..N) until the loop-header state stabilizes.
    // `inFlightDots` tracks unconditional top-level async dots in FIFO order;
    // `unknownDepthDot` conservatively tracks any root-reading async dot whose
    // FIFO depth cannot be proved (pre-loop, nested region, or opaque call)
    // and can only be cleared by a top-level `warp_group_dot_wait {pendings = 0}`.
    struct DotState {
      SmallVector<bool, 8> inFlight;
      bool unknownDepth = false;
      bool operator==(const DotState &o) const {
        return unknownDepth == o.unknownDepth && inFlight == o.inFlight;
      }
    };
    DotState state{{}, mayHavePreLoopInFlightDot(forOp, root)};
    SmallVector<DotState, 8> seenHeaderStates;
    bool stillInFlightAtCopy = false;
    constexpr unsigned kMaxSimIters = 8;
    constexpr size_t kMaxTrackedQueue = 16;

    for (unsigned simIter = 0; simIter < kMaxSimIters; ++simIter) {
      if (llvm::is_contained(seenHeaderStates, state))
        break;
      seenHeaderStates.push_back(state);
      bool beforeCopy = true;
      for (Operation &op : body->without_terminator()) {
        if (&op == copyOp.getOperation()) {
          if (state.unknownDepth ||
              llvm::any_of(state.inFlight,
                           [](bool accessesRoot) { return accessesRoot; }))
            stillInFlightAtCopy = true;
          beforeCopy = false;
          continue;
        }
        if (beforeCopy && simIter == 0 && isHardBarrierOp(&op))
          lastHardBarrier = &op;
        // Only unconditional top-level waits may retire in-flight async dots,
        // retiring strictly from the front of the FIFO queue until <= pendings
        // remain.
        if (auto waitOp = dyn_cast<ttpg::WarpGroupDotWaitOp>(&op)) {
          bool retiredRoot = singleOpAccessesRoot(waitOp, root);
          size_t pendings =
              static_cast<size_t>(std::max<int64_t>(0, waitOp.getPendings()));
          if (pendings == 0) {
            if (state.unknownDepth ||
                llvm::any_of(state.inFlight,
                             [](bool accessesRoot) { return accessesRoot; }))
              retiredRoot = true;
            state.inFlight.clear();
            state.unknownDepth = false;
          } else if (state.inFlight.size() > pendings) {
            size_t retireCount = state.inFlight.size() - pendings;
            if (llvm::any_of(
                    ArrayRef<bool>(state.inFlight).take_front(retireCount),
                    [](bool accessesRoot) { return accessesRoot; }))
              retiredRoot = true;
            state.inFlight.erase(state.inFlight.begin(),
                                 state.inFlight.begin() + retireCount);
          }
          if (beforeCopy && retiredRoot)
            lastAccess = laterInBlock(lastAccess, &op);
          continue;
        }
        if (isAsyncDotOp(&op)) {
          bool accessesRoot = singleOpAccessesRoot(&op, root);
          if (beforeCopy && accessesRoot)
            lastAccess = laterInBlock(lastAccess, &op);
          state.inFlight.push_back(accessesRoot);
          if (state.inFlight.size() > kMaxTrackedQueue) {
            if (state.inFlight.front())
              state.unknownDepth = true;
            state.inFlight.erase(state.inFlight.begin());
          }
          continue;
        }
        bool nestedAsyncDotOrCall = false;
        op.walk<WalkOrder::PreOrder>([&](Operation *nested) {
          if ((isAsyncDotOp(nested) && singleOpAccessesRoot(nested, root)) ||
              isa<tt::CallOp>(nested)) {
            if (beforeCopy)
              lastAccess = laterInBlock(lastAccess, &op);
            nestedAsyncDotOrCall = true;
          } else if (beforeCopy && singleOpAccessesRoot(nested, root)) {
            lastAccess = laterInBlock(lastAccess, &op);
          }
        });
        if (nestedAsyncDotOrCall)
          state.unknownDepth = true;
      }
      if (stillInFlightAtCopy)
        break;
    }
    if (!stillInFlightAtCopy && !llvm::is_contained(seenHeaderStates, state) &&
        (state.unknownDepth ||
         llvm::any_of(state.inFlight,
                      [](bool accessesRoot) { return accessesRoot; })))
      stillInFlightAtCopy = true;
    if (stillInFlightAtCopy)
      continue;

    if (auto load = dyn_cast_or_null<ttg::LocalLoadOp>(lastAccess))
      if (Operation *immDot = findImmediateDotConsumer(load, forOp, copyOp))
        lastAccess = immDot;

    SmallPtrSet<Operation *, 32> sliceOps;
    Operation *depFloor = nullptr;
    SmallVector<Value, 16> worklist(copyOp->getOperands().begin(),
                                    copyOp->getOperands().end());
    SmallPtrSet<Value, 32> visitedVals;
    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      if (!visitedVals.insert(v).second || forOp.isDefinedOutsideOfLoop(v) ||
          isa<BlockArgument>(v))
        continue;
      Operation *def = v.getDefiningOp();
      Operation *top = def ? body->findAncestorOpInBlock(*def) : nullptr;
      if (!top)
        continue;
      if (top == def && isHoistableSliceOp(def)) {
        if (sliceOps.insert(def).second)
          llvm::append_range(worklist, def->getOperands());
      } else {
        depFloor = laterInBlock(depFloor, top);
      }
    }

    Operation *insertAfter =
        laterInBlock(laterInBlock(lastAccess, lastHardBarrier), depFloor);
    if (!insertAfter || !insertAfter->isBeforeInBlock(copyOp) ||
        openCopyAfter.contains(insertAfter))
      continue;

    for (Operation *cur = insertAfter->getNextNode(); cur && cur != copyOp;
         cur = cur->getNextNode()) {
      if (!sliceOps.contains(cur) && isHeavyComputeOp(cur)) {
        candidates.push_back(
            {copyOp, commitOp, insertAfter, std::move(sliceOps)});
        break;
      }
    }
  }
  if (candidates.empty())
    return;

  llvm::stable_sort(candidates, [](const HoistCandidate &a,
                                   const HoistCandidate &b) {
    return a.insertAfter->isBeforeInBlock(b.insertAfter);
  });

  DenseMap<Operation *, Operation *> insertCursor;
  for (const HoistCandidate &cand : candidates) {
    Operation *cursor = insertCursor.lookup(cand.insertAfter);
    if (!cursor)
      cursor = cand.insertAfter;
    SmallVector<Operation *, 16> opsToMove;
    for (Operation *op : cand.sliceOps)
      if (cursor->isBeforeInBlock(op))
        opsToMove.push_back(op);
    llvm::sort(opsToMove, [](Operation *a, Operation *b) {
      return a->isBeforeInBlock(b);
    });
    for (Operation *op : opsToMove) {
      op->moveAfter(cursor);
      cursor = op;
    }
    cand.copyOp->moveAfter(cursor);
    cand.commitOp->moveAfter(cand.copyOp);
    insertCursor[cand.insertAfter] = cand.commitOp;
  }
  updateAsyncWaitNums(forOp, waitSpecs);
}

} // namespace

struct TritonPPUGPUEarlyAsyncCopyPass
    : public ::mlir::impl::TritonPPUGPUEarlyAsyncCopyPassBase<
          TritonPPUGPUEarlyAsyncCopyPass> {
  using ::mlir::impl::TritonPPUGPUEarlyAsyncCopyPassBase<
      TritonPPUGPUEarlyAsyncCopyPass>::TritonPPUGPUEarlyAsyncCopyPassBase;

  void runOnOperation() override {
    getOperation().walk([](scf::ForOp forOp) { runOnForOp(forOp); });
  }
};

} // namespace mlir
