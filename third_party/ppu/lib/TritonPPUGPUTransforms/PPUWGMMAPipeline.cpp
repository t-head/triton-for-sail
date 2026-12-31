#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "third_party/ppu/include/Dialect/TritonPPUGPU/IR/Dialect.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipelineExpander.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Schedule.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "ppu/include/Dialect/TritonPPUGPU/Transforms/TMAUtilities.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "triton-wgmma-pipeline"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

#define int_attr(num) builder.getI64IntegerAttr(num)

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttpg = mlir::triton::ppu_gpu;

// Returns whether the dot is such that:
// 1. The LHS comes from registers and
// 1.1  The LHS is defined inside the loop
// 1.2. The LHS does not come from another dot
// For these dots, we assume that we cannot rewrite their
// operands until the previous dot has finished
static bool rsDotNeedsWait(Operation *dot, scf::ForOp forOp) {
  auto dotOp = dyn_cast<ttpg::WarpGroupDotOp>(dot);
  if (!dotOp)
    return false;
  auto a = dotOp.getA();
  if (!isa<RankedTensorType>(a.getType())) {
    return false;
  }
  if (forOp.isDefinedOutsideOfLoop(a)) {
    return false;
  }
  if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(a.getDefiningOp())) {
    return !isa<ttg::PPUMmaEncodingAttr>(cvt.getSrc().getType().getEncoding());
  }
  return true;
}

/// Find the minimum number of async_commit_group ops between the wait
/// and the associated async_commit_group. This can be safely used as the wait
/// number.
static int minNumInterleavedCommitOps(Operation *waitOp) {
  auto countCommitsBetween = [](Operation *op1, Operation *op2) {
    int count = 0;
    for (auto op = op1; op != op2; op = op->getNextNode()) {
      if (isa<ttg::AsyncCommitGroupOp>(op))
        count++;
      // Intentionally skip block ops' children. This will give us
      // convervatively low number of insert ops.
    }
    return count;
  };

  int minCommitNumber = INT_MAX;

  // DFS the def chain of the extract op to find the insert op. On each path
  // we calculate the number of async_commit. Then we select the minimum number
  // of async_commit ops among all the paths.
  std::function<int(Value, Operation *, int)> minOverHistories =
      [&](Value val, Operation *sinkOp, int thisHistorySum) -> int {
    if (Operation *defOp = val.getDefiningOp()) {
      thisHistorySum += countCommitsBetween(defOp->getNextNode(), sinkOp);
      minCommitNumber = std::min(minCommitNumber, thisHistorySum);
      return minCommitNumber;
    }
    if (auto arg = mlir::dyn_cast<BlockArgument>(val)) {
      Block *block = arg.getOwner();
      auto forOp = dyn_cast<scf::ForOp>(block->getParentOp());

      // Failed to track, return 0 conservatively.
      if (!forOp)
        return 0;

      Operation *firstForInst = &*forOp.getBody()->begin();
      int insertsBetween = countCommitsBetween(firstForInst, sinkOp);
      thisHistorySum += insertsBetween;
      if (thisHistorySum >= minCommitNumber)
        return minCommitNumber;

      // get the value assigned to the argument coming from outside the loop
      Value incomingVal = forOp.getInitArgs()[arg.getArgNumber() - 1];
      int min1 = minOverHistories(incomingVal, forOp, thisHistorySum);

      // get the value assigned to the argument coming from the previous
      // iteration
      Operation *yieldOp = block->getTerminator();
      Value prevVal = yieldOp->getOperand(arg.getArgNumber() - 1);
      int min2 = minOverHistories(prevVal, yieldOp, thisHistorySum);
      return std::min(std::min(min1, min2), minCommitNumber);
    }
    // Failed to track, return 0 conservatively.
    return 0;
  };

  if (waitOp->getNumOperands() != 1)
    return 0;
  Value val = waitOp->getOperand(0);
  // If the value resides in a region other than the region of the wait op, then
  // the wait op must be in some nested region. Measure the number of commits
  // between the definition value and the parent op.
  // TODO: We could measure commits in nested regions along the path if
  // necessary.
  while (waitOp->getParentRegion() != val.getParentRegion())
    waitOp = waitOp->getParentOp();
  int minCommits = minOverHistories(val, waitOp, 0);
  return minCommits;
}

// /// Update wait op number by analyzing the number of async_commit_group ops
// /// along all paths.
// void mlir::triton::updateWaits(ModuleOp module) {
//   llvm::SmallSetVector<ttg::AsyncWaitOp, 8> waitOps;
//   module.walk([&](ttg::AsyncWaitOp waitOp) {
//     int minNumCommits = minNumInterleavedCommitOps(waitOp);
//     waitOp.setNum(minNumCommits);
//     waitOps.insert(waitOp);
//   });
//   tt::combineRedundantWaitOps(waitOps);
// }

// Add the given values as operands of the given wait, and replace all uses of
// the values with the wait.  Also adds related MemDesc's to the wait.
//
// Threading %a through the wait transforms
//
//   %a = <...>
//   (%x', %y') = ttpg.async_wait %x, %y
//   %b = fn(%a)
//
// into
//
//   %a = <...>
//   (%x', %y', %a') = ttpg.async_wait %x, %y, %a
//   %b = fn(%a')
//
// The wait must dominate all uses of the elements of `values`.
//
// In addition to adding each value from `values` to the wait, this function
// also adds some MemDesc's to the wait.  The idea is that if you have
//
//   %alloc = ttg.local_alloc ...
//   %a = ttpg.warp_group_dot %alloc
//   %a1 = ttpg.warp_group_dot_wait %a
//
// then we want the wait to depend on %alloc as well as %a.  This extends the
// live range of %alloc, so that it won't be destroyed until after the dot is
// waited on.
//
// Specifically, this function finds all warp_group_dot ops that elements of
// `values` depend on.  Then it adds the MemDesc operands of those dots to the
// wait.
// Returns the top-level op in `forOp`'s body that defines the register A
// operand of an RS-WGMMA dot (tracing through layout/view/bitcast ops), or
// nullptr if A is not defined inside `forOp` (e.g. a loop block argument).
static Operation *getRsDotOperandADefInLoop(Operation *dotOp,
                                            scf::ForOp forOp) {
  auto wgDot = dyn_cast<ttpg::WarpGroupDotOp>(dotOp);
  if (!wgDot || !isa<RankedTensorType>(wgDot.getA().getType()))
    return nullptr;
  Value cur = wgDot.getA();
  Operation *earliestDef = nullptr;
  SmallPtrSet<Value, 8> visited;
  while (cur && visited.insert(cur).second) {
    Operation *def = cur.getDefiningOp();
    if (!def || !forOp->isAncestor(def))
      break;
    Operation *topOp = forOp.getBody()->findAncestorOpInBlock(*def);
    if (!topOp)
      break;
    if (!earliestDef || topOp->isBeforeInBlock(earliestDef))
      earliestDef = topOp;
    if (isa<ttg::ConvertLayoutOp, tt::ReshapeOp, tt::TransOp, tt::SplitOp,
            tt::BitcastOp, arith::BitcastOp>(def) &&
        def->getNumOperands() > 0 &&
        isa<RankedTensorType>(def->getOperand(0).getType())) {
      cur = def->getOperand(0);
      continue;
    }
    break;
  }
  return earliestDef;
}

// Returns the register A operand of `dotOp` if it needs to stay live until
// `dotOp` retires, or a null Value otherwise.
static Value getDotRegA(Operation *dotOp) {
  auto wgDot = dyn_cast<ttpg::WarpGroupDotOp>(dotOp);
  if (!wgDot)
    return Value();
  Value a = wgDot.getA();
  return isa<RankedTensorType>(a.getType()) ? a : Value();
}

static ttpg::WarpGroupDotWaitOp
threadValuesThroughWait(ttpg::WarpGroupDotWaitOp wait,
                        MutableArrayRef<Value> values,
                        ArrayRef<Value> livenessPins = {}) {
  IRRewriter builder(wait.getContext());
  builder.setInsertionPoint(wait);

  // Operands are only added to the wait through this function, so we can have
  // the invariant that the wait has no duplicates.  This makes things a bit
  // easier below.
  size_t origNumOperands = wait.getNumOperands();
  SetVector<Value> newOperands(wait.getOperands().begin(),
                               wait.getOperands().end());
  assert(newOperands.size() == origNumOperands &&
         "Wait op has duplicate operands.");

  SmallPtrSet<Value, 8> threadedValues(values.begin(), values.end());
  newOperands.insert(values.begin(), values.end());

  // Find memdefs depended on by `values` through async dot ops.
  SmallVector<Operation *> asyncDots;
  for (Value v : values) {
    BackwardSliceOptions options;
    options.omitBlockArguments = true;
    options.filter = [&](Operation *op) {
      if (isa<ttpg::WarpGroupDotOp, ttpg::WarpGroupDotScaledOp>(op)) {
        asyncDots.push_back(op);
        return false;
      }
      return op->getBlock() == wait->getBlock();
    };
    SetVector<Operation *> slice;
    (void)getBackwardSlice(v, &slice, options);
  }

  for (auto *dot : asyncDots) {
    for (Value operand : dot->getOperands()) {
      if (isa<ttg::MemDescType>(operand.getType())) {
        newOperands.insert(operand);
      }
    }
  }
  newOperands.insert(livenessPins.begin(), livenessPins.end());

  // We can't use replaceWithNewOp because we're changing the number of return
  // values in the operation.
  auto newWait = ttpg::WarpGroupDotWaitOp::create(
      builder, wait.getLoc(), llvm::to_vector(newOperands), wait.getPendings());

  auto dominatedByNewWait = [&](OpOperand &operand) {
    auto opInThisBlock =
        newWait->getBlock()->findAncestorOpInBlock(*operand.getOwner());
    return opInThisBlock && newWait->isBeforeInBlock(opInThisBlock);
  };
  for (int i = 0; i < origNumOperands; i++) {
    Value operand = wait.getResult(i);
    if (!isa<ttg::MemDescType>(operand.getType()))
      operand.replaceAllUsesWith(newWait.getResult(i));
  }
  for (int i = origNumOperands; i < newOperands.size(); i++) {
    Value operand = newWait.getOperand(i);
    if (threadedValues.contains(operand) &&
        !isa<ttg::MemDescType>(operand.getType()))
      operand.replaceUsesWithIf(newWait.getResult(i), dominatedByNewWait);
  }
  wait->erase();
  return newWait;
}

// Split the LHS of a RSWGMMADot operation into multiple
// tensors of size MxnewK via SplitOps
static SmallVector<Value>
splitLhs(OpBuilder &builder, TypedValue<RankedTensorType> lhs, int64_t newK) {
  auto loc = lhs.getLoc();
  auto type = lhs.getType();
  auto rank = type.getRank();
  auto shape = to_vector(type.getShape());
  auto nSplits = shape.back() / newK;
  assert(nSplits > 1);
  // Reshape K == 2x..x2xnewK
  shape.pop_back();
  for (int i = 1; i < nSplits; i *= 2) {
    shape.push_back(2);
  }
  shape.push_back(newK);
  lhs = tt::ReshapeOp::create(builder, loc, shape, lhs);
  // We want to split first the slowest running dim, then the second slowest,
  // etc.
  auto transOrder = to_vector(llvm::seq<int>(rank - 1));
  transOrder.push_back(shape.size() - 1);
  llvm::append_range(transOrder, llvm::reverse(llvm::seq(
                                     rank - 1, (int64_t)shape.size() - 1)));
  lhs = tt::TransOp::create(builder, loc, lhs, transOrder);
  // We split recursively
  SmallVector<Value> curr;
  SmallVector<Value> ret = {lhs};
  for (int i = 1; i < nSplits; i *= 2) {
    curr = ret;
    ret.clear();
    for (auto v : curr) {
      auto split = tt::SplitOp::create(builder, loc, v);
      ret.push_back(split.getResult(0));
      ret.push_back(split.getResult(1));
    }
  }

  auto mmav3Type =
      type.clone(cast<RankedTensorType>(ret.front().getType()).getShape());
  // Convert the LHS to mmav3 layout
  for (auto &v : ret) {
    v = ttg::ConvertLayoutOp::create(builder, loc, mmav3Type, v);
    // These convert_layout ops are noops by construction
    assert(isNoop(v.getDefiningOp()));
  }
  assert(ret.size() == nSplits);
  return ret;
}

// Split the RHS of a RSWGMMADot operation into multiple multiple
// tensors of size newKxN via MemDescSubslice
static SmallVector<Value>
splitRhs(OpBuilder &builder, TypedValue<ttg::MemDescType> rhs, int64_t newK) {
  auto loc = rhs.getLoc();
  auto type = rhs.getType();
  auto rank = type.getRank();
  auto kDim = rank - 2;
  auto nSplits = type.getShape()[kDim] / newK;
  auto shape = llvm::to_vector(type.getShape());
  shape[kDim] = newK;
  SmallVector<int32_t> offsets(rank, 0);
  auto newType = ttg::MemDescType::get(
      shape, type.getElementType(), type.getEncoding(), type.getMemorySpace(),
      /*isMutable=*/false, type.getAllocShape());
  SmallVector<Value> ret;
  for (int i = 0; i < nSplits; i++) {
    offsets[kDim] = i * newK;
    Value newSmem =
        ttg::MemDescSubsliceOp::create(builder, loc, newType, rhs, offsets);
    ret.push_back(newSmem);
  }
  return ret;
}

std::vector<ttpg::WarpGroupDotOp> splitRSDot(ttpg::WarpGroupDotOp dotOp) {
  // Splits a wgmma(tensor, shmem) MxK, KxN -> MxN into
  // along K into multiple wgmma(tensor, shmem) Mx16, 16xN -> MxN
  // where 16 is the instruction size
  if (!isa<RankedTensorType>(dotOp.getA().getType())) {
    return {dotOp};
  }

  auto a = cast<TypedValue<RankedTensorType>>(dotOp.getA());
  auto b = cast<TypedValue<ttg::MemDescType>>(dotOp.getB());
  auto origK = a.getType().getShape().back();
  auto newK = cast<ttg::PPUMmaEncodingAttr>(dotOp.getType().getEncoding())
                  .getInstrShape()[2];
  auto numSplits = origK / newK;
  // Nothing to split
  if (numSplits <= 1) {
    return {dotOp};
  }

  assert(origK % newK == 0 && "origK must be divisible by newK");
  auto builder = OpBuilder(dotOp);
  auto loc = dotOp.getLoc();
  auto lhss = splitLhs(builder, a, newK);
  auto rhss = splitRhs(builder, b, newK);
  assert(lhss.size() == numSplits && "lhs must have the same number of splits");
  assert(rhss.size() == numSplits && "rhs must have the same number of splits");

  Value useC = dotOp.getUseC();
  Value C = dotOp.getC();
  auto numImpreciseAccLeft = dotOp.getMaxNumImpreciseAcc();
  std::vector<ttpg::WarpGroupDotOp> dots;
  for (int i = 0; i < numSplits; i++) {
    //  2**30 is to prevent the subtile from adding
    // extra imprecise accumulator, See WGMMA.cpp
    auto take = std::min(numImpreciseAccLeft, newK);
    uint32_t numImpreciseAcc = (take == newK) ? (1u << 30) : take;
    numImpreciseAccLeft -= take;

    auto dot = ttpg::WarpGroupDotOp::create(
        builder, loc, dotOp.getType(), lhss[i], rhss[i], C, useC,
        dotOp.getInputPrecision(), numImpreciseAcc, dotOp.getIsAsync());
    dots.push_back(dot);
    C = dot.getResult();
    useC = mlir::arith::ConstantIntOp::create(builder, loc, 1, 1);
  }
  dotOp.replaceAllUsesWith(dots.back().getResult());
  dotOp.erase();
  return dots;
}

// Apply splitRSDot to all dots in the input list.
static llvm::MapVector<Operation *, int>
splitRSDots(const llvm::MapVector<Operation *, int> &dots) {
  llvm::MapVector<Operation *, int> ret;
  for (auto [dot, iterArgIdx] : dots) {
    if (isa<ttpg::WarpGroupDotScaledOp>(dot)) {
      ret.insert({dot, iterArgIdx});
      continue;
    }
    auto newDots = splitRSDot(cast<ttpg::WarpGroupDotOp>(dot));
    for (auto newDot : newDots) {
      ret.insert({newDot, iterArgIdx});
    }
  }
  llvm::stable_sort(ret, [](const auto &lhs, const auto &rhs) {
    return lhs.first->isBeforeInBlock(rhs.first);
  });
  return ret;
}

// Determines whether a given MMAv3 dot op, represented as ttpg.warp_group_dot,
// needs a wait immediately after it.
//
// In PTX, MMAv3 exists only as an asynchronous op.  In Triton, we can represent
// MMAv3 ops as either ttpg.warp_group_dot {isAsync=True} or ttpg.warp_group_dot
// {isAsync=False}.  But even if we use ttpg.warp_group_dot {isAsync=True}, the
// conservative thing is to make a dot "effectively synchronous" by inserting a
// `ttpg.warp_group_dot_wait {pendings=0}` right after it.
//
// We can omit the wait and create a "properly async" dot if all of the
// following are true.
//
//  1. All operands that touch shared memory are multi-buffered, i.e. can't read
//     an incomplete value while it's being written asynchronously by a load.
//     1a. If operand A is in registers, these registers cannot be updated
//     inside
//         the loop.
//         **Exception** if the operand is produced by a preceding WGMMA,
//         then this op can be properly async. Either the f16 shortcut is
//         possible and the WGMMA's can run back-to-back (see rule 3 below), or
//         elementwise truncate is needed, in which case the preceding WGMMA is
//         not async and a WarpGroupDotWait is inserted right after, which
//         guarantees exclusive access to the operand registers.
//
//  2. If the dot is used by any op in the loop, it must be used under an `if`,
//     and will be synced with a `wait 0` at the beginning of the `if` block.
//
//  3. During iteration i, between the start of the loop up until the first
//     `ttpg.warp_group_dot_wait {pendings=0}` op, the result of the dot from
//     iteration i-1 is consumed only by other MMAv3 dots as the `c` operand.
//
//     This is safe because the following pseudo-PTX is valid:
//
//        %accum = warp_group_dot %a1, %b1, %c1
//        %accum = warp_group_dot %a2, %b2, %accum
//
//     That is, the second async dot can use the result of the first one without
//     an intervening wait.  However, the only operation that can legally read
//     %accum before the wait is another warp_group_dot, and this only works for
//     the `c` operand, not `a` or `b`.
//
// If the op can be properly async, this function returns the index of the dot
// in the loop's iter_args.  (Rule (2) above ensures this is well-defined.)
//
template <typename DotOpType>
static std::optional<int> dotPassesCrossIterRules1And2(DotOpType dotOp,
                                                       scf::ForOp forOp) {
  LDBG("Considering whether to make MMAv3 dot properly async: " << dotOp);

  auto checkOperand = [&](Value operand) {
    // We can always make RSGEMM async s long as the RHS can be multi-buffered
    if (isa<RankedTensorType>(operand.getType())) {
      return true;
    }
    // If it's a shmem operand, it must either be defined outside the loop, or
    // come from an MemDescIndex op.  Only ConvertLayout and view ops are
    // allowed in between.
    Value transitiveOperand = operand;
    while (isa_and_nonnull<ttg::ConvertLayoutOp, ttg::MemDescTransOp,
                           ttg::MemDescReshapeOp, ttg::MemDescSubsliceOp>(
               transitiveOperand.getDefiningOp()) ||
           isa<BlockArgument>(transitiveOperand)) {
      auto blockArg = dyn_cast<BlockArgument>(transitiveOperand);
      if (blockArg) {
        if (blockArg.getOwner() != forOp.getBody())
          break;
        transitiveOperand =
            cast<scf::YieldOp>(blockArg.getOwner()->getTerminator())
                .getOperand(blockArg.getArgNumber() - 1);
      } else if (Operation *def = transitiveOperand.getDefiningOp()) {
        transitiveOperand = def->getOperand(0);
      }
    }
    return forOp.isDefinedOutsideOfLoop(transitiveOperand) ||
           transitiveOperand.getDefiningOp<ttg::MemDescIndexOp>();
  };

  // Rule 1: All shmem operands are multi-buffered.
  // We don't have to call checkOperand on getC() because it's always in
  // registers, never in shmem.
  assert(isa<ttg::PPUMmaEncodingAttr>(dotOp.getC().getType().getEncoding()));
  if (!checkOperand(dotOp.getA()) || !checkOperand(dotOp.getB())) {
    LDBG("Can't make dot async because shmem operands aren't multi-buffered");
    return std::nullopt;
  }

  // Rule 2: The dot cannot be unconditionally used by any op in the loop.
  // Uses under `if` are allowed, as can be explicitly synced with a `wait 0`.
  int iterArgIdx = -1;
  Value iterArg = nullptr;
  SmallVector<std::pair<Operation *, int>> queue;
  for (auto &use : dotOp->getUses()) {
    queue.push_back({use.getOwner(), use.getOperandNumber()});
  }
  while (!queue.empty()) {
    auto [user, argIdx] = queue.pop_back_val();
    if (user->getParentOp() == forOp) {
      // We support noops in between the dot and the yield
      if (isNoop(user)) {
        for (auto &use : user->getResult(0).getUses()) {
          queue.push_back({use.getOwner(), use.getOperandNumber()});
        }
        continue;
      }
      if (isa<scf::YieldOp>(user)) {
        if (iterArg) {
          // The dot is used by the loop's yield, but we can't have any other
          // uses.
          LDBG("Can't make dot async because dot is used by multiple ops in "
               "the loop.");
          return std::nullopt;
        }
        iterArgIdx = argIdx;
        iterArg = forOp.getRegionIterArg(argIdx);
        continue;
      }
      LDBG("Can't make dot async because dot is unconditionally used in the "
           "loop.");
      return std::nullopt;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(user->getParentOp())) {
      if (isa<scf::YieldOp>(user)) {
        // The result is returned by the if, follow it further.
        auto uses = ifOp.getResult(argIdx).getUses();
        for (auto &use : uses) {
          queue.push_back({use.getOwner(), use.getOperandNumber()});
        }
      }
    } else {
      return std::nullopt;
    }
  }
  // Rule 2.1: We don't make the dot async if the accumulator is not fp32.
  if (!dotOp.getC().getType().getElementType().isF32()) {
    LDBG("Can't make dot async because the accumulator is not fp32");
    return std::nullopt;
  }

  if (!iterArg)
    return std::nullopt;

  return iterArgIdx;
}

// Rule 3a: Check that every use of the dot's result (iterArg) eventually
// reaches a WarpGroupDotOp/WarpGroupDotScaledOp (with use index 2), possibly
// after passing through a chain of noops.
static bool iterArgUsedOnlyAsDotC(Value iterArg) {
  std::function<bool(OpOperand &)> isTransitivelyWarpGroupDot =
      [&](OpOperand &use) -> bool {
    Operation *user = use.getOwner();
    if (isa<ttpg::WarpGroupDotOp, ttpg::WarpGroupDotScaledOp>(user))
      return use.getOperandNumber() == 2;
    if (isNoop(user))
      return llvm::all_of(user->getResult(0).getUses(),
                          isTransitivelyWarpGroupDot);
    return false;
  };
  return llvm::all_of(iterArg.getUses(), isTransitivelyWarpGroupDot);
}

// Rule 3b: Are all users of the dot's result from iteration i-1 after the
// first `warp_group_dot_wait {pendings=0}` op?  If so, thread `iterArg` through
// that wait and return true.
static bool tryThreadIterArgThroughZeroWait(Operation *dotOp, Value iterArg,
                                            scf::ForOp forOp) {
  auto waitOps = forOp.getBody()->getOps<ttpg::WarpGroupDotWaitOp>();
  auto firstWaitOpIter = llvm::find_if(
      waitOps, [&](auto waitOp) { return waitOp.getPendings() == 0; });
  if (firstWaitOpIter != waitOps.end() &&
      llvm::all_of(iterArg.getUsers(), [&](Operation *user) {
        assert(forOp->isAncestor(user));
        while (user->getParentOp() != forOp) {
          user = user->getParentOp();
        }
        return (*firstWaitOpIter)->isBeforeInBlock(user);
      })) {
    LDBG("MMAv3 dot can be properly async because it follows a "
         "warp_group_dot_wait "
         "{pendings=0}.\n"
         << "  wait: " << *firstWaitOpIter << "\n"
         << "  dot: " << *dotOp);
    threadValuesThroughWait(*firstWaitOpIter, {iterArg});
    return true;
  }

  LDBG("Can't make dot async because its result from i-1 is used by "
       "something other than another MMAv3 dot as the `c` operand.");
  return false;
}

namespace {

// Underlying shared-memory roots of a MemDesc value for SMEM clobber detection
// and bounding concurrent loop-local allocations.
struct SmemRoots {
  // Resolved LocalAllocOp results and function entry-block arguments.
  SmallPtrSet<Value, 4> roots;
  bool hasOpaqueRoot = false;
  bool hasLoopLocalAlloc = false;

  bool mayAlias(const SmemRoots &other) const {
    if (hasOpaqueRoot || other.hasOpaqueRoot)
      return true;
    bool thisHasArg = false;
    for (Value r : roots) {
      if (other.roots.contains(r))
        return true;
      thisHasArg |= isa<BlockArgument>(r);
    }
    return thisHasArg && llvm::any_of(other.roots, [](Value r) {
             return isa<BlockArgument>(r);
           });
  }
};

struct InFlightDot {
  Operation *dotOp;
  SmemRoots smemRoots;
};

void addSmemRoots(Value rootVal, scf::ForOp forOp, SmemRoots &res) {
  if (!isa<ttg::MemDescType>(rootVal.getType()))
    return;
  SmallVector<Value, 8> worklist = {rootVal};
  SmallPtrSet<Value, 8> visited;
  auto enqueueForIter = [&](scf::ForOp loopOp, unsigned idx) {
    auto yieldOp = dyn_cast<scf::YieldOp>(loopOp.getBody()->getTerminator());
    if (!yieldOp || idx >= loopOp.getInitArgs().size() ||
        idx >= yieldOp.getNumOperands())
      res.hasOpaqueRoot = true;
    else {
      worklist.push_back(loopOp.getInitArgs()[idx]);
      worklist.push_back(yieldOp.getOperand(idx));
    }
  };
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!visited.insert(cur).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(cur)) {
      Block *owner = arg.getOwner();
      Operation *parentOp = owner->getParentOp();
      if (auto loopOp = dyn_cast<scf::ForOp>(parentOp)) {
        if (arg == loopOp.getInductionVar())
          res.hasOpaqueRoot = true;
        else
          enqueueForIter(loopOp,
                         arg.getArgNumber() - loopOp.getNumInductionVars());
      } else if (auto wsOp =
                     dyn_cast<ttg::WarpSpecializePartitionsOp>(parentOp)) {
        auto captures = wsOp.getParentOp().getExplicitCaptures();
        if (arg.getArgNumber() < captures.size())
          worklist.push_back(captures[arg.getArgNumber()]);
        else
          res.hasOpaqueRoot = true;
      } else if (owner->isEntryBlock() &&
                 isa_and_nonnull<FunctionOpInterface>(parentOp)) {
        res.roots.insert(cur);
      } else {
        res.hasOpaqueRoot = true;
      }
      continue;
    }
    Operation *defOp = cur.getDefiningOp();
    if (!defOp) {
      res.hasOpaqueRoot = true;
    } else if (auto allocOp = dyn_cast<ttg::LocalAllocOp>(defOp)) {
      res.roots.insert(cur);
      res.hasLoopLocalAlloc |= forOp->isAncestor(allocOp);
    } else if (defOp->hasTrait<OpTrait::MemDescViewTrait>() ||
               isa<ttg::ConvertLayoutOp>(defOp)) {
      worklist.push_back(defOp->getOperand(0));
    } else {
      res.hasOpaqueRoot = true;
    }
  }
}

SmemRoots collectDotSmemRoots(Operation *dotOp, scf::ForOp forOp) {
  SmemRoots roots;
  for (Value operand : dotOp->getOperands())
    addSmemRoots(operand, forOp, roots);
  return roots;
}

bool isHardSyncBarrier(Operation *op) {
  return op->getNumRegions() > 0 ||
         isa<gpu::BarrierOp, ttg::LocalBarrierOp, ttg::AsyncWaitOp,
             ttpg::WarpGroupDotWaitOp, ttpg::WaitBarrierOp,
             ttpg::ArriveBarrierOp, ttpg::InitBarrierOp, ttpg::InvalBarrierOp,
             ttpg::BarrierExpectOp, ttpg::AsyncCopyMbarrierArriveOp,
             ttpg::FenceAsyncSharedOp, ttpg::ClusterArriveOp,
             ttpg::ClusterWaitOp, ttpg::TMAStoreWaitOp>(op);
}

std::optional<SmemRoots> getOpClobberedSmemRoots(Operation *op,
                                                 scf::ForOp forOp) {
  if (isa<ttg::LocalAllocOp, ttg::AsyncCommitGroupOp>(op))
    return std::nullopt;
  auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffect) {
    SmemRoots opaque;
    opaque.hasOpaqueRoot = true;
    return opaque;
  }
  SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>> effects;
  memEffect.getEffects(effects);
  SmemRoots clobbered;
  bool anyClobber = false;
  for (const auto &effect : effects) {
    if (!isa<MemoryEffects::Write, MemoryEffects::Free>(effect.getEffect()) ||
        effect.getResource() == tt::GlobalMemory::get())
      continue;
    anyClobber = true;
    if (Value v = effect.getValue(); v && isa<ttg::MemDescType>(v.getType()))
      addSmemRoots(v, forOp, clobbered);
    else
      clobbered.hasOpaqueRoot = true;
  }
  return anyClobber ? std::optional<SmemRoots>(std::move(clobbered))
                    : std::nullopt;
}

bool isSafeToHoistSliceOp(Operation *op) {
  if (op->getNumRegions() > 0)
    return false;
  if (op->hasTrait<OpTrait::MemDescViewTrait>() || isa<arith::ConstantOp>(op))
    return true;
  if (auto splat = dyn_cast<tt::SplatOp>(op))
    return splat.getSrc().getDefiningOp<arith::ConstantOp>() != nullptr;
  return mlir::isPure(op) && mlir::isSpeculatable(op) &&
         !isa<ttg::LocalAllocOp, ttg::ConvertLayoutOp>(op) &&
         llvm::all_of(op->getResultTypes(), [](Type ty) {
           return !isa<RankedTensorType, ttg::MemDescType>(ty);
         });
}

// Hardware `wgmma.wait_group.sync.aligned N` encodes N in [0, 7].
constexpr unsigned kMaxPendingWgmma = 7;
constexpr unsigned kMaxTotalInFlightWgmma = kMaxPendingWgmma + 1;

// Hoist the next independent intra-iteration dot (and its minimal pure/view
// slice) before `insertBefore` so the wait overlaps (`pendings >= 1`) without
// inflating steady-state register pressure.
std::optional<InFlightDot> tryHoistNextIndependentDot(
    Operation *insertBefore, scf::ForOp forOp,
    const SmallPtrSetImpl<Operation *> &intraIterDotSet,
    const SmallPtrSetImpl<Operation *> &drainBeforeOps,
    const SmallPtrSetImpl<Operation *> &rule3bIterArgUses, bool seenZeroWait,
    const SmallVectorImpl<InFlightDot> &inFlight) {
  Block *body = forOp.getBody();
  Operation *terminator = body->getTerminator();
  constexpr unsigned kMaxHoistScanOps = 64, kMaxHoistSliceOps = 8;

  Operation *candDot = nullptr;
  unsigned scanned = 0;
  for (Operation *cur = insertBefore->getNextNode();
       cur && cur != terminator && scanned < kMaxHoistScanOps;
       cur = cur->getNextNode(), ++scanned) {
    if (isHardSyncBarrier(cur) || drainBeforeOps.contains(cur) ||
        (!seenZeroWait && rule3bIterArgUses.contains(cur)))
      return std::nullopt;
    if (isa<ttpg::WarpGroupDotOp, ttpg::WarpGroupDotScaledOp>(cur)) {
      if (!intraIterDotSet.contains(cur))
        return std::nullopt;
      candDot = cur;
      break;
    }
  }
  if (!candDot)
    return std::nullopt;
  SmemRoots candRoots = collectDotSmemRoots(candDot, forOp);
  if (candRoots.hasLoopLocalAlloc || candRoots.hasOpaqueRoot)
    return std::nullopt;
  for (Operation *cur = insertBefore; cur != candDot; cur = cur->getNextNode())
    if (auto clobbered = getOpClobberedSmemRoots(cur, forOp))
      if (clobbered->mayAlias(candRoots))
        return std::nullopt;

  SmallVector<Operation *, 8> sliceOps;
  SmallPtrSet<Operation *, 16> inSlice;
  SmallVector<Value, 16> worklist(candDot->operand_begin(),
                                  candDot->operand_end());
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (llvm::any_of(inFlight, [&](const InFlightDot &e) {
          return e.dotOp->getResult(0) == v;
        }))
      return std::nullopt;
    Operation *def = v.getDefiningOp();
    if (!def || def->getBlock() != body || def->isBeforeInBlock(insertBefore))
      continue;
    if (def == insertBefore || !isSafeToHoistSliceOp(def))
      return std::nullopt;
    if (!inSlice.insert(def).second)
      continue;
    sliceOps.push_back(def);
    if (sliceOps.size() > kMaxHoistSliceOps)
      return std::nullopt;
    worklist.append(def->operand_begin(), def->operand_end());
  }
  llvm::sort(sliceOps, [](Operation *a, Operation *b) {
    return a->isBeforeInBlock(b);
  });
  for (Operation *sliceOp : sliceOps)
    sliceOp->moveBefore(insertBefore);
  candDot->moveBefore(insertBefore);
  return InFlightDot{candDot, std::move(candRoots)};
}

std::optional<size_t>
findOldestLocalAllocDot(const SmallVectorImpl<InFlightDot> &inFlight,
                        unsigned &localCount) {
  localCount = 0;
  std::optional<size_t> oldestLocalIdx;
  for (size_t i = 0; i < inFlight.size(); ++i)
    if ((inFlight[i].smemRoots.hasLoopLocalAlloc ||
         inFlight[i].smemRoots.hasOpaqueRoot) &&
        ++localCount == 1)
      oldestLocalIdx = i;
  return oldestLocalIdx;
}

void retireInFlightDots(size_t retireEndExclusive, Operation *insertBefore,
                        SmallVectorImpl<InFlightDot> &inFlight,
                        Operation *&lastInsertedWait,
                        unsigned &crossIterInFlight, bool &seenZeroWait) {
  assert(retireEndExclusive > 0 && retireEndExclusive <= inFlight.size());
  unsigned pendings =
      static_cast<unsigned>(inFlight.size() - retireEndExclusive);
  assert(pendings <= kMaxPendingWgmma &&
         "pendings exceeds hardware wgmma.wait_group immediate range");
  OpBuilder builder(insertBefore);
  auto wait = ttpg::WarpGroupDotWaitOp::create(
      builder, inFlight[retireEndExclusive - 1].dotOp->getLoc(),
      ArrayRef<Value>{}, static_cast<int>(pendings));
  SmallVector<Value> waitOperands;
  SmallVector<Value> livenessPins;
  waitOperands.reserve(retireEndExclusive);
  for (size_t i = 0; i < retireEndExclusive; ++i) {
    waitOperands.push_back(inFlight[i].dotOp->getResult(0));
    if (Value regA = getDotRegA(inFlight[i].dotOp)) {
      // Skip pinning if a younger still-in-flight dot uses the same regA
      // (its later retirement wait keeps regA live across both waits).
      bool usedByYoungerInFlight = false;
      for (size_t j = retireEndExclusive; j < inFlight.size(); ++j) {
        if (getDotRegA(inFlight[j].dotOp) == regA) {
          usedByYoungerInFlight = true;
          break;
        }
      }
      if (!usedByYoungerInFlight)
        livenessPins.push_back(regA);
    }
  }
  lastInsertedWait = threadValuesThroughWait(wait, waitOperands, livenessPins);
  inFlight.erase(inFlight.begin(), inFlight.begin() + retireEndExclusive);
  // Every cross-iteration group predates inFlight[0], so retiring even one
  // intra-iteration dot retires all older cross-iteration groups as well.
  crossIterInFlight = 0;
  if (pendings == 0)
    seenZeroWait = true;
}

// Overlap independent intra-iteration async WGMMAs inside `forOp` via wait
// sinking, bounded lookahead dot hoisting, and depth-2 loop-local SMEM caps.
void optimizeIntraIterWgmmaOverlap(
    scf::ForOp forOp, const SmallPtrSetImpl<Operation *> &intraIterDotSet,
    const SmallPtrSetImpl<Operation *> &drainBeforeOps,
    const SmallPtrSetImpl<Operation *> &rule3bIterArgUses,
    unsigned initialCrossIterInFlight) {
  if (intraIterDotSet.empty())
    return;
  // On single-warpgroup (<= 4 warps) CTAs, `wgmma.wait_group.sync.aligned`
  // syncs the whole CTA, allowing safe depth-2 SMEM reuse across loop-local
  // `ttg.local_alloc` ops; stay at depth 1 on multi-warpgroup CTAs.
  unsigned maxLocalAllocDotsInFlight =
      ttg::maybeLookupNumWarps(forOp).value_or(8) <= 4 ? 2u : 1u;

  Block *body = forOp.getBody();
  Operation *terminator = body->getTerminator();
  SmallVector<InFlightDot, 8> inFlight;
  Operation *lastInsertedWait = nullptr;
  unsigned crossIterInFlight = initialCrossIterInFlight;
  bool seenZeroWait = false;
  auto opUsesVal = [](Operation *op, Value v) {
    return llvm::any_of(v.getUses(),
                        [&](OpOperand &u) { return op->isAncestor(u.getOwner()); });
  };

  for (Operation *op = &body->front(); op != terminator;
       op = op->getNextNode()) {
    // Full-drain before cross-iter RS-dot A definitions and before any Rule 3b
    // iter_arg use that precedes the first wait 0.
    if (!inFlight.empty() &&
        (drainBeforeOps.contains(op) ||
         (!seenZeroWait && rule3bIterArgUses.contains(op)))) {
      retireInFlightDots(inFlight.size(), op, inFlight, lastInsertedWait,
                         crossIterInFlight, seenZeroWait);
    }

    if (intraIterDotSet.contains(op)) {
      std::optional<size_t> maxDepIdx;
      for (size_t i = 0; i < inFlight.size(); ++i)
        if (opUsesVal(op, inFlight[i].dotOp->getResult(0)))
          maxDepIdx = i;
      if (maxDepIdx)
        retireInFlightDots(*maxDepIdx + 1, op, inFlight, lastInsertedWait,
                           crossIterInFlight, seenZeroWait);

      SmemRoots opRoots = collectDotSmemRoots(op, forOp);
      if (opRoots.hasLoopLocalAlloc || opRoots.hasOpaqueRoot) {
        unsigned localCount = 0;
        if (auto oldestLocalIdx =
                findOldestLocalAllocDot(inFlight, localCount);
            localCount >= maxLocalAllocDotsInFlight && oldestLocalIdx) {
          retireInFlightDots(*oldestLocalIdx + 1, op, inFlight,
                             lastInsertedWait, crossIterInFlight, seenZeroWait);
        }
      }
      if (!inFlight.empty() &&
          crossIterInFlight + inFlight.size() >= kMaxTotalInFlightWgmma) {
        retireInFlightDots(1, op, inFlight, lastInsertedWait, crossIterInFlight,
                           seenZeroWait);
      }

      inFlight.push_back(InFlightDot{op, std::move(opRoots)});
      continue;
    }

    if (isa<ttpg::WarpGroupDotOp, ttpg::WarpGroupDotScaledOp>(op)) {
      if (!inFlight.empty())
        retireInFlightDots(inFlight.size(), op, inFlight, lastInsertedWait,
                           crossIterInFlight, seenZeroWait);
      ++crossIterInFlight;
      continue;
    }
    if (auto waitOp = dyn_cast<ttpg::WarpGroupDotWaitOp>(op)) {
      if (!inFlight.empty())
        retireInFlightDots(inFlight.size(), op, inFlight, lastInsertedWait,
                           crossIterInFlight, seenZeroWait);
      int p = waitOp.getPendings();
      if (p <= 0) {
        crossIterInFlight = 0;
        seenZeroWait = true;
      } else {
        crossIterInFlight =
            std::min<unsigned>(crossIterInFlight, static_cast<unsigned>(p));
      }
      continue;
    }
    if (inFlight.empty())
      continue;
    if (isHardSyncBarrier(op)) {
      retireInFlightDots(inFlight.size(), op, inFlight, lastInsertedWait,
                         crossIterInFlight, seenZeroWait);
      continue;
    }

    std::optional<size_t> maxRetireIdx;
    bool byConsumer = false, byClobber = false;
    auto clobbered = getOpClobberedSmemRoots(op, forOp);
    for (size_t i = 0; i < inFlight.size(); ++i) {
      if (opUsesVal(op, inFlight[i].dotOp->getResult(0))) {
        maxRetireIdx = i;
        byConsumer = true;
      }
      if (clobbered && clobbered->mayAlias(inFlight[i].smemRoots)) {
        maxRetireIdx = i;
        byClobber = true;
      }
    }
    if (maxRetireIdx) {
      if (byConsumer && !byClobber && *maxRetireIdx + 1 == inFlight.size() &&
          inFlight.size() <= 2 &&
          crossIterInFlight + inFlight.size() < kMaxTotalInFlightWgmma) {
        if (auto hoisted = tryHoistNextIndependentDot(
                op, forOp, intraIterDotSet, drainBeforeOps, rule3bIterArgUses,
                seenZeroWait, inFlight))
          inFlight.push_back(std::move(*hoisted));
      }
      retireInFlightDots(*maxRetireIdx + 1, op, inFlight, lastInsertedWait,
                         crossIterInFlight, seenZeroWait);
    }

    if (isa<ttg::LocalAllocOp>(op)) {
      unsigned localCount = 0;
      if (auto oldestLocalIdx = findOldestLocalAllocDot(inFlight, localCount);
          localCount >= maxLocalAllocDotsInFlight && oldestLocalIdx) {
        // Retire right after the newest dot (or later wait) so `op`'s producer
        // chain stays after the wait even after ReorderInstructions.
        Operation *anchor = inFlight.back().dotOp;
        if (lastInsertedWait && anchor->isBeforeInBlock(lastInsertedWait))
          anchor = lastInsertedWait;
        Operation *insertBefore = anchor->getNextNode();
        assert(insertBefore &&
               (insertBefore == op || insertBefore->isBeforeInBlock(op)));
        retireInFlightDots(*oldestLocalIdx + 1, insertBefore, inFlight,
                           lastInsertedWait, crossIterInFlight, seenZeroWait);
      }
    }
  }
  if (!inFlight.empty())
    retireInFlightDots(inFlight.size(), terminator, inFlight, lastInsertedWait,
                       crossIterInFlight, seenZeroWait);
}

} // namespace

// If necessary, insert a dot-wait inside the loop, waiting for the results of
// the properly-async dots from iteration i-1 to complete.  (We pipeline to
// depth 2, so there are at most 2 copies of each warp_group_dot in flight at a
// time.)
//
// We can skip inserting the wait if we have a `warp_group_dot_wait
// {pendings=0}` somewhere in the loop.  To see why, consider:
//
//   warp_group_dot
//   warp_group_dot; wait 0  // synchronous dot
//   warp_group_dot
//   warp_group_dot
//
// In this example, there are three properly-async dots, so we'd normally put
// `wait 3` at the end of the loop, meaning "wait until there are 3 or fewer
// pending async dots".  But note that when this iteration of the loop
// completes, there are only *two* pending async dots from this iteration, so
// this wait would do nothing.  This is true in general, no matter where the
// `wait 0` appears.
static void insertAsyncWarpGroupDotWaitInLoop(
    scf::ForOp forOp,
    const llvm::MapVector<Operation *, int /*iterArgIdx*/> &properlyAsyncDots) {
  if (properlyAsyncDots.empty())
    return;

  // Insert waits before any non-yield consumers of `properlyAsyncDots` (e.g.
  // under `scf.if` per Rule 2) unless a top-level `wait {pendings = 0}` already
  // lies strictly between `asyncDot` and the consumer's top-level ancestor.
  Block *body = forOp.getBody();
  for (auto asyncDot : llvm::make_first_range(properlyAsyncDots)) {
    DenseMap<Block *, SmallVector<OpOperand *>> blockToUses;
    SmallVector<Value, 4> worklist = {asyncDot->getResult(0)};
    SmallPtrSet<Value, 4> visited = {asyncDot->getResult(0)};
    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      for (auto &use : v.getUses()) {
        Operation *owner = use.getOwner();
        if (isa<scf::YieldOp>(owner) && owner->getBlock() == body)
          continue;
        if (isa<ttpg::WarpGroupDotWaitOp>(owner))
          continue;
        if (owner->getBlock() == body && isNoop(owner) &&
            owner->getNumResults() == 1) {
          if (visited.insert(owner->getResult(0)).second)
            worklist.push_back(owner->getResult(0));
          continue;
        }
        blockToUses[owner->getBlock()].push_back(&use);
      }
    }

    for (auto &[block, uses] : blockToUses) {
      std::sort(uses.begin(), uses.end(), [](OpOperand *lhs, OpOperand *rhs) {
        return lhs->getOwner()->isBeforeInBlock(rhs->getOwner());
      });
      auto firstUse =
          std::find_if_not(uses.begin(), uses.end(), [](OpOperand *operand) {
            return (isa<ttpg::WarpGroupDotOp, ttpg::WarpGroupDotScaledOp>(
                        operand->getOwner()) &&
                    operand->getOperandNumber() == 2);
          });
      if (firstUse == uses.end())
        continue;
      Operation *topUser = body->findAncestorOpInBlock(*(*firstUse)->getOwner());
      bool drainedBeforeUser =
          topUser &&
          llvm::any_of(body->getOps<ttpg::WarpGroupDotWaitOp>(), [&](auto w) {
            return w.getPendings() == 0 && asyncDot->isBeforeInBlock(w) &&
                   w->isBeforeInBlock(topUser);
          });
      if (drainedBeforeUser)
        continue;

      OpBuilder builder((*firstUse)->getOwner());
      auto newWait = ttpg::WarpGroupDotWaitOp::create(
          builder, asyncDot->getLoc(), ArrayRef<Value>{}, 0);
      SmallVector<Value> users;
      for (; firstUse != uses.end(); ++firstUse)
        users.push_back((*firstUse)->get());
      threadValuesThroughWait(newWait, users);
    }
  }

  if (llvm::any_of(body->getOps<ttpg::WarpGroupDotWaitOp>(),
                   [](auto wait) { return wait.getPendings() == 0; })) {
    // Keep RS-WGMMA register-A operands pinned in SSA until an in-loop
    // `wait {pendings = 0}` after `asyncDot` retires them; otherwise LLVM
    // RegAllocGreedy can clobber `regA` before the loop backedge.
    for (auto asyncDot : llvm::make_first_range(properlyAsyncDots)) {
      if (!rsDotNeedsWait(asyncDot, forOp))
        continue;
      ttpg::WarpGroupDotWaitOp firstWaitAfter;
      for (auto wait : body->getOps<ttpg::WarpGroupDotWaitOp>()) {
        if (wait.getPendings() == 0 && asyncDot->isBeforeInBlock(wait)) {
          firstWaitAfter = wait;
          break;
        }
      }
      SmallVector<Value> livenessPins;
      if (Value regA = getDotRegA(asyncDot))
        livenessPins.push_back(regA);
      if (firstWaitAfter) {
        for (Value operand : asyncDot->getOperands())
          if (isa<ttg::MemDescType>(operand.getType()))
            livenessPins.push_back(operand);
        if (!livenessPins.empty())
          threadValuesThroughWait(firstWaitAfter, {}, livenessPins);
      } else {
        OpBuilder builder(asyncDot);
        builder.setInsertionPointAfter(asyncDot);
        auto newWait = ttpg::WarpGroupDotWaitOp::create(
            builder, asyncDot->getLoc(), ArrayRef<Value>{}, 0);
        SmallVector<Value> waitOperands = {asyncDot->getResult(0)};
        threadValuesThroughWait(newWait, waitOperands, livenessPins);
      }
    }
    return;
  }

  for (auto asyncDot : llvm::make_first_range(properlyAsyncDots)) {
    // If the dot takes the LHS on registers i, we add a wait for the number
    // of properly async dots in the loop minus one.
    // This makes sure that the dot will wait until itself from the previous
    // iteration has completed, as to avoid rewriting the registers.
    if (!rsDotNeedsWait(asyncDot, forOp))
      continue;

    OpBuilder builder(asyncDot);
    builder.setInsertionPointAfter(asyncDot);
    auto newWait = ttpg::WarpGroupDotWaitOp::create(
        builder, asyncDot->getLoc(), ArrayRef<Value>{},
        properlyAsyncDots.size() - 1);
    SmallVector<Value> waitOperands = {asyncDot->getResult(0)};
    SmallVector<Value> livenessPins;
    if (properlyAsyncDots.size() == 1)
      if (Value regA = getDotRegA(asyncDot))
        livenessPins.push_back(regA);
    threadValuesThroughWait(newWait, waitOperands, livenessPins);
  }

  // Add the wait right after the last properly-async dot.  This only needs to
  // wait for all properly-async dots from the i-1'th iteration to complete, IOW
  // we wait until there are most `asyncDots.size()` dots in flight.
  //
  // (You might want to put the wait at the end of the loop instead of right
  // after the last dot, but there could be a load into shmem between the last
  // async dot and the end of the loop, and that could clobber memory being used
  // by a dot.)
  IRRewriter builder(forOp.getContext());
  auto lastAsyncDot = properlyAsyncDots.back().first;
  // If the last dot is an RS dot, we don't need to insert a wait
  // as we have already inserted a wait(properlyAsyncDots.size() - 1)
  if (rsDotNeedsWait(lastAsyncDot, forOp)) {
    return;
  }
  builder.setInsertionPointAfter(lastAsyncDot);
  auto wait = ttpg::WarpGroupDotWaitOp::create(builder, lastAsyncDot->getLoc(),
                                               /*inputs=*/ArrayRef<Value>{},
                                               properlyAsyncDots.size());

  // Thread the results of the async dots through the wait.
  SmallVector<Value> addlWaitOperands;
  for (auto [asyncDot, iterArgIdx] : properlyAsyncDots) {
    addlWaitOperands.push_back(asyncDot->getResult(0));
  }
  threadValuesThroughWait(wait, addlWaitOperands);
}

// Convert MMAv3 ttpg::WarpGroupDotOps {isAsync = False} (i.e. PPU0017 wgmma)
// into ttpg::WarpGroupDotOps {isAsync = True} and insert
// ttpg::WarpGroupDotWaitOps as necessary.
//
// We assume we have space for each dot to be pipelined to depth 2, i.e. each
// dot op in the loop can have at most 2 warp_group_dot ops in flight at once.
// (Each warp_group_dot op usually corresponds to a series of wgmma.async ops.)
void triton::asyncLaunchDotsPPU(scf::ForOp forOp) {
  LDBG("Original loop:\n" << *forOp);

  // First, change every MMAv3 ttpg.warp_group_dot {isAsync=false}
  // into ttpg.warp_group_dot {isAsync=true}.
  // The rest of this function is concerned with inserting
  // ttpg.warp_group_dot_wait ops in the appropriate places.
  //
  // We call those dots that don't need to be followed immediately by a `wait 0`
  // "properly async", or sometimes just "async".
  //
  // For each dot, determine whether it can be properly async, or if it needs a
  // sync immediately after.  If it can be properly async, we know its only use
  // is in the loop's `yield` statement; asyncDots maps the op to its index in
  // the yield op.
  IRRewriter builder(forOp.getContext());
  llvm::MapVector<Operation *, int /*iterArgIdx*/> properlyAsyncDots;
  SmallVector<std::pair<Operation *, int>> rule3bCandidates;
  SmallPtrSet<Operation *, 8> intraIterDots;
  SmallVector<Operation *, 4> syncScaledDots;
  for (Operation &op : forOp.getBody()->without_terminator()) {
    std::optional<int> iterArgIdx;
    if (auto dotOp = dyn_cast<ttpg::WarpGroupDotOp>(&op)) {
      dotOp.setIsAsync(true);
      iterArgIdx = dotPassesCrossIterRules1And2(dotOp, forOp);
    } else if (auto scaledOp = dyn_cast<ttpg::WarpGroupDotScaledOp>(&op)) {
      scaledOp.setIsAsync(true);
      iterArgIdx = dotPassesCrossIterRules1And2(scaledOp, forOp);
    } else {
      continue;
    }
    if (!iterArgIdx) {
      // Keep intra-iteration WarpGroupDotScaledOp synchronous so its GP
      // scale-register operands are never clobbered by an overlapped dot.
      if (isa<ttpg::WarpGroupDotScaledOp>(&op))
        syncScaledDots.push_back(&op);
      else
        intraIterDots.insert(&op);
    } else if (iterArgUsedOnlyAsDotC(forOp.getRegionIterArg(*iterArgIdx))) {
      properlyAsyncDots[&op] = *iterArgIdx;
    } else {
      rule3bCandidates.push_back({&op, *iterArgIdx});
    }
  }
  for (Operation *scaledOp : syncScaledDots) {
    builder.setInsertionPointAfter(scaledOp);
    auto wait = ttpg::WarpGroupDotWaitOp::create(
        builder, scaledOp->getLoc(), ArrayRef<Value>{}, 0);
    SmallVector<Value> waitOperands = {scaledOp->getResult(0)};
    threadValuesThroughWait(wait, waitOperands);
  }

  auto collectRsAsyncDrainOps = [&](bool includeRule3b) {
    SmallPtrSet<Operation *, 8> drainOps;
    auto addDot = [&](Operation *dotOp) {
      if (!rsDotNeedsWait(dotOp, forOp))
        return;
      if (Operation *aDef = getRsDotOperandADefInLoop(dotOp, forOp))
        drainOps.insert(aDef);
    };
    for (Operation *dotOp : llvm::make_first_range(properlyAsyncDots))
      addDot(dotOp);
    if (includeRule3b)
      for (auto [dotOp, iterArgIdx] : rule3bCandidates)
        addDot(dotOp);
    return drainOps;
  };

  auto collectRule3bIterArgUses =
      [&](ArrayRef<std::pair<Operation *, int>> cands) {
        SmallPtrSet<Operation *, 8> uses;
        for (auto [dotOp, iterArgIdx] : cands) {
          for (Operation *user : forOp.getRegionIterArg(iterArgIdx).getUsers())
            if (Operation *topUser = forOp.getBody()->findAncestorOpInBlock(*user))
              uses.insert(topUser);
        }
        return uses;
      };

  // Overlap definite intra-iteration dots first so Rule 3b candidates can
  // observe the resulting `pendings = 0` waits.
  optimizeIntraIterWgmmaOverlap(
      forOp, intraIterDots, collectRsAsyncDrainOps(/*includeRule3b=*/true),
      collectRule3bIterArgUses(rule3bCandidates),
      static_cast<unsigned>(properlyAsyncDots.size() +
                            rule3bCandidates.size()));

  // Evaluate Rule 3b candidates sequentially so an earlier failed candidate's
  // `wait 0` can still unblock a later Rule 3b candidate.
  SmallPtrSet<Operation *, 8> remainingIntraIterDots;
  for (size_t i = 0; i < rule3bCandidates.size(); ++i) {
    auto [dotOp, iterArgIdx] = rule3bCandidates[i];
    if (tryThreadIterArgThroughZeroWait(
            dotOp, forOp.getRegionIterArg(iterArgIdx), forOp)) {
      properlyAsyncDots[dotOp] = iterArgIdx;
      continue;
    }
    if (isa<ttpg::WarpGroupDotScaledOp>(dotOp)) {
      builder.setInsertionPointAfter(dotOp);
      auto wait = ttpg::WarpGroupDotWaitOp::create(
          builder, dotOp->getLoc(), ArrayRef<Value>{}, 0);
      SmallVector<Value> waitOperands = {dotOp->getResult(0)};
      threadValuesThroughWait(wait, waitOperands);
      continue;
    }
    if (i + 1 < rule3bCandidates.size()) {
      SmallPtrSet<Operation *, 8> singleDot = {dotOp};
      ArrayRef<std::pair<Operation *, int>> tail(rule3bCandidates.begin() + i + 1,
                                                 rule3bCandidates.end());
      optimizeIntraIterWgmmaOverlap(
          forOp, singleDot, collectRsAsyncDrainOps(/*includeRule3b=*/false),
          collectRule3bIterArgUses(tail),
          static_cast<unsigned>(properlyAsyncDots.size() + tail.size()));
    } else {
      remainingIntraIterDots.insert(dotOp);
    }
  }
  SmallPtrSet<Operation *, 8> emptyRule3bUses;
  optimizeIntraIterWgmmaOverlap(
      forOp, remainingIntraIterDots,
      collectRsAsyncDrainOps(/*includeRule3b=*/false), emptyRule3bUses,
      static_cast<unsigned>(properlyAsyncDots.size()));

  llvm::stable_sort(properlyAsyncDots, [](const auto &lhs, const auto &rhs) {
    return lhs.first->isBeforeInBlock(rhs.first);
  });

  if (properlyAsyncDots.empty()) {
    LDBG("No properly async dots.");
    return;
  }

  // Split RS dots into dots with K = 16 (the instruction size of MMAv3)
  // If we split them in nSplit dots, we will be able to keep nSplit-1 dots
  // in flight at a time.
  // We just do it if there is no wait 0 in the loop, as otherwise the split
  // just creates unnecessary commits and arrives.
  if (llvm::all_of(forOp.getBody()->getOps<ttpg::WarpGroupDotWaitOp>(),
                   [](auto wait) { return wait.getPendings() != 0; })) {
    properlyAsyncDots = splitRSDots(properlyAsyncDots);
  }

  // Next, insert a wait inside the loop.  We pipeline to depth 2, so the third
  // iteration's set of asynchronous dots (and their corresponding async copies
  // from global to shmem) can't start until the first iteration's set has
  // completed.
  insertAsyncWarpGroupDotWaitInLoop(forOp, properlyAsyncDots);

  // Finally, insert a wait after the loop, waiting for dots from the final
  // iteration of the loop. Also pin loop-external MemDesc operands so
  // MembarAnalysis protects post-loop SMEM reuse on multi-warpgroup CTAs.
  SmallVector<Value> waitOperands;
  SmallVector<Value> postLoopPins;
  for (auto [asyncDot, iterArgIdx] : properlyAsyncDots) {
    waitOperands.push_back(forOp.getResult(iterArgIdx));
    for (Value operand : asyncDot->getOperands())
      if (isa<ttg::MemDescType>(operand.getType()) &&
          forOp.isDefinedOutsideOfLoop(operand))
        postLoopPins.push_back(operand);
  }
  // Wait until there are 0 outstanding async dot ops.
  builder.setInsertionPointAfter(forOp);
  auto WarpGroupDotWaitAfterLoop = ttpg::WarpGroupDotWaitOp::create(
      builder, forOp.getLoc(), ArrayRef<Value>{}, 0);
  threadValuesThroughWait(WarpGroupDotWaitAfterLoop, waitOperands,
                          postLoopPins);
}
