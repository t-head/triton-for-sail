#include "TritonPPUGPUTransforms/AIULayoutPlanner.h"
#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "TritonPPUGPUToLLVM/SharedReaderPlan.h"
#include "TritonPPUGPUTransforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "llvm/Support/MathExtras.h"
#include <tuple>

namespace mlir::triton::ppu {

static SmallVector<AIUWriterCandidate>
enumerateImpl(MLIRContext *ctx, unsigned numWarps, ArrayRef<int64_t> shape,
              unsigned bits, ArrayRef<int32_t> order,
              SmallVectorImpl<LinearLayout> &mappings) {
  if (shape.size() != 2 || order.size() != 2 || order[0] < 0 || order[0] > 1 ||
      order[1] != 1 - order[0] || (bits != 8 && bits != 16 && bits != 32) ||
      !llvm::isPowerOf2_32(numWarps) || numWarps > 32)
    return {};
  for (int64_t dim : shape)
    if (dim <= 0 || dim > INT32_MAX || !llvm::isPowerOf2_64(dim))
      return {};
  if (shape[0] > INT32_MAX / shape[1])
    return {};

  const unsigned w = shape[order[1]], c = shape[order[0]], elem = bits / 8;
  auto legacy = LLVM::PPU::AIULoadStrategy(numWarps, w, c, elem, 2);
  if (failed(legacy))
    return {};
  auto cga = gpu::CGAEncodingAttr::get1CTALayout(ctx, 2);
  SmallVector<unsigned> dims(order.begin(), order.end());
  SmallVector<AIUWriterCandidate> candidates;
  auto add = [&](ArrayRef<unsigned> writer, bool isDefault) {
    auto physical =
        gpu::ppuAIUSharedToLinearLayout(shape, bits, dims, cga, writer);
    if (failed(physical))
      return;
    auto it = llvm::find(mappings, *physical);
    unsigned id = it - mappings.begin();
    if (it == mappings.end())
      mappings.push_back(std::move(*physical));
    unsigned wc = writer[2], ww = writer[3], width = writer[4];
    unsigned code = (width << 16) | (wc << 8) | ww;
    // Within one allocation root the panel is followed by C, W, then
    // any remaining C bases. Only W bits after a nonempty C grid split
    // the outer traversal. The panel itself is always swizzled.
    candidates.push_back({code, id, wc * ww, c / (writer[0] * wc),
                          wc > 1 ? llvm::Log2_32(ww) : 0u, isDefault});
  };
  add(*legacy, true);
  // Narrow panels need the legacy root and view. Never silently expand the
  // set of supported tiles, even if another schedule might fit.
  if (candidates.empty() || c * elem < 64)
    return candidates;
  for (unsigned width : {128u, 64u})
    for (unsigned wc = 1; wc <= numWarps; wc *= 2)
      for (unsigned ww = 1; ww <= numWarps / wc; ww *= 2) {
        unsigned code = (width << 16) | (wc << 8) | ww;
        if (code == candidates.front().code)
          continue;
        auto writer =
            LLVM::PPU::getPPU0015FullPanelWriter(code, numWarps, w, c, elem);
        if (succeeded(writer))
          add(*writer, false);
      }
  return candidates;
}

SmallVector<AIUWriterCandidate> enumerateAIUWriters(MLIRContext *ctx,
                                                    unsigned numWarps,
                                                    ArrayRef<int64_t> shape,
                                                    unsigned bits,
                                                    ArrayRef<int32_t> order) {
  SmallVector<LinearLayout> mappings;
  return enumerateImpl(ctx, numWarps, shape, bits, order, mappings);
}

SmallVector<RankedAIUWriter> rankAIUWriters(Operation *op, int32_t readerPlan) {
  auto load = dyn_cast<AIULoadOp>(op);
  if (!load || (readerPlan != 0 && readerPlan != 1))
    return {};
  auto module = op->getParentOfType<ModuleOp>();
  if (!module ||
      module->getAttrOfType<StringAttr>(gpu::AttrTargetName) !=
          StringAttr::get(op->getContext(), "ppu:89") ||
      gpu::TritonGPUDialect::getNumCTAs(module) != 1)
    return {};
  auto type = load.getResult().getType();
  if (type.getRank() != 2 || !type.getElementType().isIntOrFloat() ||
      !isa_and_nonnull<gpu::BlockedEncodingAttr>(type.getEncoding()))
    return {};

  // Do not guess the reader for an unrecognised use, a type-changing
  // conversion or a shared producer with different consumers.
  if (!load.getResult().hasOneUse())
    return {};
  auto cvt = dyn_cast<gpu::ConvertLayoutOp>(*load->getUsers().begin());
  if (!cvt)
    return {};
  auto dst = cast<RankedTensorType>(cvt.getType());
  auto dot = dyn_cast_or_null<gpu::DotOperandEncodingAttr>(dst.getEncoding());
  auto mma = dot ? dyn_cast<gpu::PPUMmaEncodingAttr>(dot.getParent())
                 : gpu::PPUMmaEncodingAttr{};
  if (!mma || mma.getVersionMajor() != 2 || dst.getShape() != type.getShape() ||
      dst.getElementType() != type.getElementType())
    return {};
  MLIRContext *ctx = op->getContext();
  unsigned warps = gpu::lookupNumWarps(op);
  SmallVector<LinearLayout> mappings;
  auto writers =
      enumerateImpl(ctx, warps, type.getShape(), type.getElementTypeBitWidth(),
                    load.getOrder(), mappings);
  if (writers.size() < 2)
    return {};

  // Evaluate the actual dot operand once per physical mapping. Restrict
  // this model to full panels at zero origin. The lowering still validates
  // the final copy root and the reader independently after pipelining.
  SmallVector<std::optional<uint64_t>> readCosts(mappings.size());
  for (auto [id, mapping] : llvm::enumerate(mappings)) {
    auto encoding = gpu::SharedLinearEncodingAttr::get(ctx, mapping, 128);
    auto mem =
        gpu::MemDescType::get(type.getShape(), type.getElementType(), encoding,
                              gpu::SharedMemorySpaceAttr::get(ctx),
                              /*mutableMemory=*/true);
    auto info = inspectSharedReaderPlan(mem, dst, 0, readerPlan, true);
    if (!info || !info->enabled || !info->regions)
      continue;
    unsigned holes =
        llvm::Log2_32(info->envelope) - llvm::Log2_32(info->regions);
    readCosts[id] =
        uint64_t(info->packets) * (16 + info->regions + 16 * holes) +
        16ull * info->actions;
  }
  if (!readCosts[writers.front().layoutID])
    return {};

  SmallVector<RankedAIUWriter> ranked;
  for (auto writer : writers) {
    auto readCost = readCosts[writer.layoutID];
    if (!readCost)
      continue;
    // One unit (16 fixed-point ticks) per copy round at full warp
    // participation, plus one per interleaved outer bit.
    uint64_t rounds = uint64_t(writer.copyRounds) * warps / writer.activeWarps;
    ranked.push_back(
        {writer, 16 * (rounds + writer.interleavedBits), *readCost});
  }
  auto key = [](const RankedAIUWriter &r) {
    return std::make_tuple(r.writeCost + r.readCost, !r.writer.isDefault,
                           r.writer.code);
  };
  llvm::sort(ranked,
             [&](const auto &a, const auto &b) { return key(a) < key(b); });
  return ranked;
}

namespace {
enum class ScalePath { Unknown, Direct, Reordered };

// Track scale producers, not the logical shape at dot_scaled. A direct 5-D
// load and a 2-D load followed by a reshape can have the same result type.
ScalePath classifyScale(Value value) {
  auto stripLayout = [](Value v) {
    while (auto cvt = v.getDefiningOp<gpu::ConvertLayoutOp>())
      v = cvt.getSrc();
    return v;
  };
  if (!value)
    return ScalePath::Unknown;
  value = stripLayout(value);
  bool reordered = false;
  if (auto shape = value.getDefiningOp<ReshapeOp>()) {
    auto trans = stripLayout(shape.getSrc()).getDefiningOp<TransOp>();
    if (!trans)
      return ScalePath::Unknown;
    auto unpack = stripLayout(trans.getSrc()).getDefiningOp<ReshapeOp>();
    if (!unpack)
      return ScalePath::Unknown;
    value = stripLayout(unpack.getSrc());
    reordered = true;
  }
  auto src = dyn_cast<RankedTensorType>(value.getType());
  if (!value.getDefiningOp<LoadOp>() || !src || src.getRank() != 2 ||
      !src.getElementType().isInteger(8))
    return ScalePath::Unknown;
  // The same tile may have a scalar scale load when the runtime stride
  // lacks alignment. Check the coalesced load before any layout conversions.
  auto enc = dyn_cast_or_null<gpu::BlockedEncodingAttr>(src.getEncoding());
  if (!enc || enc.getOrder()[0] != 1 || enc.getSizePerThread()[1] != 8)
    return ScalePath::Unknown;
  return reordered ? ScalePath::Reordered : ScalePath::Direct;
}

// Estimate the packed register footprint of one MMA tile, before allocation.
// The inputs and accumulator are not necessarily live at the same time.
// This is a pressure indicator, not a prediction of physical register count.
uint64_t tileWords(RankedTensorType type) {
  uint64_t bits = uint64_t(gpu::getUniqueElemsPerThread(type)) *
                  type.getElementTypeBitWidth();
  return (bits + 31) / 32;
}

void planUnderPressure(DotScaledOp dot, Builder &builder, int numStages) {
  auto result = dot.getType();
  auto mma = dyn_cast_or_null<gpu::PPUMmaEncodingAttr>(result.getEncoding());
  if (!mma || mma.getVersionMajor() != 2 || !result.getElementType().isF32() ||
      !dot.getLhsKPack() || !dot.getRhsKPack() ||
      dot.getAElemType() != ScaleDotElemType::E2M1 ||
      dot.getBElemType() != ScaleDotElemType::E2M1 || !dot.getAScale() ||
      !dot.getBScale() || dot.deduceScaleFactor() != 32)
    return;
  auto path = classifyScale(dot.getAScale());
  if (path == ScalePath::Unknown || path != classifyScale(dot.getBScale()))
    return;
  if (auto loop = dot->getParentOfType<scf::ForOp>())
    numStages = getNumStagesOrDefault(loop, numStages);
  // Two-stage direct loads showed mixed results even for identical code.
  if (numStages < 1 || numStages > 3 ||
      (path == ScalePath::Direct && numStages == 2))
    return;

  SmallVector<AIULoadOp> loads;
  uint64_t words = tileWords(result);
  for (Value operand : {Value(dot.getA()), Value(dot.getB())}) {
    auto cvt = operand.getDefiningOp<gpu::ConvertLayoutOp>();
    if (!cvt || !operand.hasOneUse())
      return;
    auto load = cvt.getSrc().getDefiningOp<AIULoadOp>();
    if (!load || load->hasAttr("ppu.aiu_plan") || !load->hasOneUse())
      return;
    auto type = cast<RankedTensorType>(operand.getType());
    auto dst =
        dyn_cast_or_null<gpu::DotOperandEncodingAttr>(type.getEncoding());
    if (!dst || dst.getParent() != mma || !type.getElementType().isInteger(8))
      return;
    words += tileWords(type);
    loads.push_back(load);
  }
  // PPU0015: only explore when the tile alone reaches the observed
  // 256-word register ceiling. Leave smaller tiles and wider grids alone.
  if (words < 256)
    return;

  SmallVector<unsigned> codes;
  for (AIULoadOp load : loads) {
    auto ranked = rankAIUWriters(load, 0);
    if (ranked.empty())
      return;
    auto base =
        llvm::find_if(ranked, [](const auto &r) { return r.writer.isDefault; });
    if (base == ranked.end())
      return;
    auto choice = llvm::find_if(ranked, [&](const auto &r) {
      return r.writer.activeWarps == base->writer.activeWarps &&
             r.writer.interleavedBits == 0 && r.writer.copyRounds <= 2 &&
             r.readCost < base->readCost &&
             r.readCost + r.writeCost < base->readCost + base->writeCost;
    });
    if (choice == ranked.end())
      return;
    codes.push_back(choice->writer.code);
  }
  // Limit the change to A for direct scales. With two reordered scales
  // the measured spill benefit extended to both operands. Commit only
  // after validation of the complete pair.
  unsigned count = path == ScalePath::Reordered ? 2 : 1;
  for (unsigned i = 0; i < count; ++i)
    loads[i]->setAttr("ppu.aiu_plan", builder.getI32IntegerAttr(codes[i]));
}
} // namespace
} // namespace mlir::triton::ppu

namespace mlir {
#define GEN_PASS_DEF_TRITONPPUPLANAIULAYOUTS
#include "TritonPPUGPUTransforms/Passes.h.inc"

class TritonPPUPlanAIULayouts
    : public impl::TritonPPUPlanAIULayoutsBase<TritonPPUPlanAIULayouts> {
public:
  using impl::TritonPPUPlanAIULayoutsBase<
      TritonPPUPlanAIULayouts>::TritonPPUPlanAIULayoutsBase;

  void runOnOperation() override {
    if (readerPlan != 0 && readerPlan != 1) {
      getOperation().emitError("expected reader-plan 0 or 1");
      return signalPassFailure();
    }
    Builder builder(&getContext());
    if (strategy == "pressure") {
      if (readerPlan == 0)
        getOperation().walk([&](triton::DotScaledOp dot) {
          triton::ppu::planUnderPressure(dot, builder, numStages);
        });
      return;
    }
    if (strategy != "single" && strategy != "writer" && strategy != "joint") {
      getOperation().emitError(
          "expected single, writer, joint or pressure AIU strategy");
      return signalPassFailure();
    }
    auto setPlan = [&](triton::AIULoadOp load, unsigned code) {
      load->setAttr("ppu.aiu_plan", builder.getI32IntegerAttr(code));
    };
    getOperation().walk([&](triton::FuncOp func) {
      triton::AIULoadOp selected;
      unsigned code = 0;
      int64_t bestSaving = 0;
      bool hasPlan = false;
      func.walk([&](triton::AIULoadOp load) {
        // A manual or previously selected plan consumes the one-load budget.
        // Joint planning can still select other, unannotated loads.
        if (load->hasAttr("ppu.aiu_plan")) {
          hasPlan = true;
          return;
        }
        if (hasPlan && strategy != "joint")
          return;
        auto ranked = triton::ppu::rankAIUWriters(load, readerPlan);
        if (ranked.empty())
          return;
        if (strategy == "joint") {
          if (!ranked.front().writer.isDefault)
            setPlan(load, ranked.front().writer.code);
          return;
        }
        auto base = llvm::find_if(
            ranked, [](const auto &r) { return r.writer.isDefault; });
        if (base == ranked.end())
          return;
        // Writer-only is an exploratory control for autotuning. Preserve
        // the physical mapping even if fewer warps participate in the copy.
        bool writerOnly = strategy == "writer";
        auto candidate = llvm::find_if(ranked, [&](const auto &r) {
          return !r.writer.isDefault &&
                 (r.writer.layoutID == base->writer.layoutID) == writerOnly;
        });
        if (candidate == ranked.end())
          return;
        int64_t saving = int64_t(base->readCost + base->writeCost) -
                         int64_t(candidate->readCost + candidate->writeCost);
        if ((!writerOnly && saving <= 0) || (selected && saving <= bestSaving))
          return;
        selected = load;
        code = candidate->writer.code;
        bestSaving = saving;
      });
      if (selected && !hasPlan)
        setPlan(selected, code);
    });
  }
};
} // namespace mlir
