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
#include "Dialect/PPUWS/IR/Dialect.h"
#include "Dialect/TritonPPUGPU/IR/Dialect.h"
#include "PPUGPUToLLVM/Passes.h"
#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "TritonPPUGPUToLLVM/Passes.h"
#include "TritonPPUGPUTransforms/Passes.h"
#include "acblas_instance.h"
#include "lib/TritonPPUGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "passes.h"
#include "ppu/include/Dialect/PPUWS/Transforms/Passes.h"
#include "ppu/ppu0017/include/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/MathExtras.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace py = nanobind;

void init_triton_ppu_passes_ttgpuir(py::module_ &m) {
  using namespace mlir::triton;
  m.def("add_allocate_shared_memory_ppu", [](mlir::PassManager &pm,
                                             int32_t capability) {
    pm.addPass(mlir::triton::createAllocateSharedMemoryPPUPass(capability));
  });
  m.def(
      "add_to_llvmir",
      [](mlir::PassManager &pm, int32_t capability, bool isFpSanInstrumented,
         int32_t bulkReaderPlan) {
        if (bulkReaderPlan < 0 || bulkReaderPlan > 1)
          throw py::value_error("PPU bulk reader plan must be 0 or 1");
        if (capability != 89 && bulkReaderPlan != 0)
          throw py::value_error("Bulk reader tuning requires PPU0015");
        pm.addPass(mlir::triton::createConvertTritonGPUToLLVMPPUPass(
            capability, isFpSanInstrumented, bulkReaderPlan));
      },
      py::arg("pm"), py::arg("capability"), py::arg("isFpSanInstrumented"),
      py::arg("bulkReaderPlan") = 0);
  ADD_PASS_WRAPPER_0("add_canonicalize_shared_layouts",
                     mlir::createTritonPPUGPUCanonicalizeSharedLayouts);
  ADD_PASS_WRAPPER_0("add_accelerate_matmul",
                     mlir::createTritonPPUGPUAccelerateMatmul);
  ADD_PASS_WRAPPER_0("add_convert_libdevice_func_to_ppu",
                     mlir::triton::createConvertLibdeviceFuncToPPUPass);
  ADD_PASS_WRAPPER_0("add_ppu_reorder_instructions",
                     mlir::createTritonPPUGPUReorderInstructions);
  ADD_PASS_WRAPPER_0("add_optimize_native_fp8_dot_b",
                     mlir::createTritonPPUGPUOptimizeNativeFp8DotB);
}

static std::unique_ptr<mlir::Pass>
createTritonPPUGPUFenceInsertionWrapper(int32_t capability) {
  mlir::TritonPPUGPUFenceInsertionOptions options;
  options.computeCapability = capability;
  return mlir::createTritonPPUGPUFenceInsertion(options);
}

static std::unique_ptr<mlir::Pass>
createTritonPPUGPUProxyFenceInsertionWrapper(int32_t capability) {
  mlir::TritonPPUGPUProxyFenceInsertionOptions options;
  options.computeCapability = capability;
  return mlir::createTritonPPUGPUProxyFenceInsertion(options);
}

void init_triton_ppu_passes_ttppugpuir(py::module_ &m) {
  ADD_PASS_WRAPPER_0("add_plan_cta", mlir::createTritonPPUGPUPlanCTAPass);
  ADD_PASS_WRAPPER_1("add_fence_insertion",
                     createTritonPPUGPUFenceInsertionWrapper, int32_t);
  ADD_PASS_WRAPPER_1("add_proxy_fence_insertion",
                     createTritonPPUGPUProxyFenceInsertionWrapper, int32_t);
  ADD_PASS_WRAPPER_0("add_tma_lowering",
                     mlir::createTritonPPUGPUTMALoweringPass);
  ADD_PASS_WRAPPER_0("add_aiu_lowering", mlir::createTritonPPUAIULoweringPass);
  ADD_PASS_WRAPPER_0("add_ppugpu_to_llvm",
                     mlir::triton::createConvertPPUGPUToLLVM);
  ADD_PASS_WRAPPER_0("add_warp_specialize_to_llvm",
                     mlir::triton::createConvertWarpSpecializeToLLVMPPU);
  ADD_PASS_WRAPPER_0("add_optimize_descriptor_encoding",
                     mlir::createTritonPPUGPUOptimizeDescriptorEncodingPass);
}

void init_triton_ppu_passes_ppuws(py::module_ &m) {
  ADD_PASS_WRAPPER_0("add_lower_warp_group",
                     mlir::triton::createPPUWSLowerWarpGroup);
}

void init_triton_ppu_ppu0017_passes(py::module_ &m) {
  // Meta's autoWS
  ADD_PASS_OPTION_WRAPPER_2("add_ppu0017_warpspec",
                            mlir::createPPUGPUWarpSpecialization, int, bool);
}

static void checkMatmulConstraints(const std::string &A_dtype,
                                   const std::string &B_dtype,
                                   const std::string &C_dtype,
                                   const std::vector<int> &A_shape,
                                   const std::vector<int> &B_shape,
                                   const std::vector<int> &C_shape) {
  if (A_dtype != B_dtype || A_dtype != C_dtype) {
    throw std::runtime_error("Data types do not match.");
  }
  if (A_dtype != "torch.float8_e4m3fn" && A_dtype != "torch.float16" &&
      A_dtype != "torch.float32" && A_dtype != "torch.bfloat16") {
    throw std::runtime_error("Unsupported data type.");
  }

  if (A_shape.size() != 2 || B_shape.size() != 2 || C_shape.size() != 2) {
    throw std::runtime_error("Only 2D matrices are supported.");
  }

  int k = A_shape[1];
  if (k != B_shape[1]) {
    throw std::runtime_error(
        "Matrix dimensions do not match. A is [" + std::to_string(A_shape[0]) +
        ", " + std::to_string(A_shape[1]) + "], B is [" +
        std::to_string(B_shape[0]) + ", " + std::to_string(B_shape[1]) +
        "]. Expected A.shape[1] == B.shape[1]. Note "
        "that B needs to be transposed.");
  }

  int m = A_shape[0];
  if (m != C_shape[0]) {
    throw std::runtime_error(
        "Matrix dimensions do not match. A is [" + std::to_string(A_shape[0]) +
        ", " + std::to_string(A_shape[1]) + "], C is [" +
        std::to_string(C_shape[0]) + ", " + std::to_string(C_shape[1]) +
        "]. Expected A.shape[0] == C.shape[0].");
  }

  int n = B_shape[0];
  if (n != C_shape[1]) {
    throw std::runtime_error(
        "Matrix dimensions do not match. B is [" + std::to_string(B_shape[0]) +
        ", " + std::to_string(B_shape[1]) + "], C is [" +
        std::to_string(C_shape[0]) + ", " + std::to_string(C_shape[1]) +
        "]. Expected B.shape[0] == C.shape[1]. Note "
        "that B needs to be transposed.");
  }
}

void init_triton_ppu(py::module_ &m) {
  m.def("_inspect_shared_reader_plan",
        [](mlir::Type source, mlir::Type target, uint64_t affineMask,
           int32_t readerPlan) {
          if (readerPlan != 0 && readerPlan != 1)
            throw py::value_error("reader plan must be 0 or 1");
          auto info = mlir::triton::ppu::inspectSharedReaderPlan(
              source, target, affineMask, readerPlan);
          return std::vector<unsigned>(info.begin(), info.end());
        });
  mlir::registerConSanPPUHooks();
  auto passes = m.def_submodule("passes");
  auto ppuws_m = passes.def_submodule("ppuws");
  init_triton_ppu_passes_ppuws(ppuws_m);
  auto ttgpuir_m = passes.def_submodule("ttgpuir");
  init_triton_ppu_passes_ttgpuir(ttgpuir_m);
  auto ttppugpuir_m = passes.def_submodule("ttppugpuir");
  init_triton_ppu_passes_ttppugpuir(ttppugpuir_m);
  auto ppu0017_m = passes.def_submodule("ppu0017");
  init_triton_ppu_ppu0017_passes(ppu0017_m);

  // load dialects
  m.def("load_dialects", [](mlir::MLIRContext &context) {
    mlir::DialectRegistry registry;
    registry.insert<mlir::triton::ppu_gpu::TritonPPUGPUDialect,
                    mlir::triton::ppugpu::PPUGPUDialect,
                    mlir::triton::ppuws::PPUWSDialect>();
    mlir::registerNVVMDialectTranslation(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  });

  m.def(
      "compute_aiu_shared_layout",
      [](int64_t numWarps, const std::vector<int64_t> &shape,
         int64_t elementBitWidth, const std::vector<int64_t> &order,
         const std::vector<std::vector<int32_t>> &cgaBases) {
        using namespace mlir;
        using namespace mlir::triton;
        using namespace mlir::triton::gpu;
        if (shape.size() != 2 || order.size() != 2 || order[0] < 0 ||
            order[0] > 1 || order[1] != 1 - order[0])
          throw py::value_error("AIU layout requires rank-2 shape and order");
        if (numWarps <= 0 || numWarps > INT32_MAX ||
            !llvm::isPowerOf2_64(numWarps) ||
            (elementBitWidth != 8 && elementBitWidth != 16 &&
             elementBitWidth != 32))
          throw py::value_error("Invalid AIU warp count or element bit width");
        for (int64_t size : shape)
          if (size <= 0 || size > INT32_MAX || !llvm::isPowerOf2_64(size))
            throw py::value_error(
                "AIU dimensions must be positive powers of two");
        if (shape[0] > INT32_MAX / shape[1])
          throw py::value_error("AIU tile is too large");
        if (cgaBases.size() >= 31)
          throw py::value_error("CGA layout has too many bases");
        for (const auto &basis : cgaBases) {
          if (basis.size() != shape.size())
            throw py::value_error("CGA basis rank must match the AIU tile");
          for (int32_t value : basis)
            if (value < 0 || value >= (1 << 30))
              throw py::value_error("Invalid CGA basis value");
        }

        MLIRContext ctx(MLIRContext::Threading::DISABLED);
        ctx.getOrLoadDialect<TritonGPUDialect>();
        auto kBlock = StringAttr::get(&ctx, "block");
        auto kOffset = StringAttr::get(&ctx, "offset");
        auto cgaLayout = CGAEncodingAttr::get1CTALayout(&ctx, 2);
        if (!cgaBases.empty()) {
          LinearLayout::BasesT bases;
          bases[kBlock] = cgaBases;
          auto outDims = standardOutDimPairs(&ctx, SmallVector<int64_t>(2, 1));
          for (const auto &basis : cgaBases)
            for (unsigned i = 0; i < 2; ++i)
              outDims[i].second = std::max<int64_t>(
                  outDims[i].second, llvm::NextPowerOf2(basis[i]));
          auto cga = LinearLayout::tryCreate(std::move(bases), outDims,
                                             /*requireSurjective=*/true);
          if (!cga || !isPermutationMatrixLayout(*cga))
            throw py::value_error("Invalid CGA layout");
          cgaLayout = CGAEncodingAttr::get(&ctx, std::move(*cga));
        }

        auto strategy = LLVM::PPU::AIULoadStrategy(
            numWarps, shape[order[1]], shape[order[0]], elementBitWidth / 8, 2);
        if (failed(strategy))
          throw py::value_error("Unsupported PPU0015 AIU load tile");
        SmallVector<unsigned> layoutOrder(order.begin(), order.end());
        auto layout = ppuAIUSharedToLinearLayout(
            shape, elementBitWidth, layoutOrder, cgaLayout, *strategy);
        if (failed(layout))
          throw py::value_error("Unsupported PPU0015 AIU shared layout");
        return py::make_tuple(layout->getBases().lookup(kOffset),
                              layout->getBases().lookup(kBlock), 128);
      });

  m.def("set_reflect_ftz", [](llvm::Module *mod) {
    // this will enable fast math path in libdevice
    // for example, when enable reflect-ftz, ppu.sqrt.approx.f32 will change to
    // ppu.sqrt.approx.ftz.f32
    using namespace llvm;
    auto &ctx = mod->getContext();
    llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
    auto *mdFour = ConstantAsMetadata::get(ConstantInt::getSigned(i32, 4));
    auto *mdName = MDString::get(ctx, "nvvm-reflect-ftz");
    auto *mdOne = ConstantAsMetadata::get(ConstantInt::getSigned(i32, 1));
    auto *reflect = MDNode::get(ctx, {mdFour, mdName, mdOne});
    mod->addModuleFlag(reflect);
  });

  // Sets the smemsize property on the given function.
  m.def("set_smemsize", [](llvm::Function *fn, int sharedsize) {
    auto op = llvm::MDNode::get(
        fn->getContext(),
        {
            llvm::ValueAsMetadata::get(fn),
            llvm::MDString::get(fn->getContext(), "smemsize"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(fn->getContext()), sharedsize)),
        });
    fn->getParent()
        ->getOrInsertNamedMetadata("nvvm.annotations")
        ->addOperand(op);
  });

  // Sets the reqntid property on the given function.
  m.def("set_reqntid", [](llvm::Function *fn) {
    if (fn->hasFnAttribute("nvvm.reqntid")) {
      llvm::Attribute attr = fn->getFnAttribute("nvvm.reqntid");
      llvm::StringRef valStr = attr.getValueAsString();

      unsigned reqntidVal = 0;
      valStr.getAsInteger(10, reqntidVal);

      auto op = llvm::MDNode::get(
          fn->getContext(),
          {
              llvm::ValueAsMetadata::get(fn),
              llvm::MDString::get(fn->getContext(), "reqntidx"),
              llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                  llvm::Type::getInt32Ty(fn->getContext()), reqntidVal)),
          });
      fn->getParent()
          ->getOrInsertNamedMetadata("nvvm.annotations")
          ->addOperand(op);
    }
  });

  // Sets the attn forward property on the given function.
  m.def("set_attn_fwd", [](llvm::Function *fn) {
    fn->setMetadata("ppu.triton.fwd", llvm::MDNode::get(fn->getContext(), {}));
  });

  // Sets the attn backward property on the given function.
  m.def("set_attn_bwd", [](llvm::Function *fn) {
    fn->setMetadata("ppu.triton.bwd", llvm::MDNode::get(fn->getContext(), {}));
  });

  // Attach !{"llvm.wgmma.pipeline"} and !{"llvm.loop.unroll.disable"} to
  // innermost async WGMMA pipelined loops (>=2 commit_group & >=1 wait(1))
  // so ppu-llc enables interleaved WGMMA pipelining without injecting spurious
  // wait_group(0).
  m.def("attach_wgmma_pipeline_metadata", [](llvm::Module *mod) {
    using namespace llvm;
    auto &ctx = mod->getContext();
    auto *mdPipe =
        MDNode::get(ctx, {MDString::get(ctx, "llvm.wgmma.pipeline")});
    auto *mdUnroll =
        MDNode::get(ctx, {MDString::get(ctx, "llvm.loop.unroll.disable")});

    for (Function &F : *mod) {
      if (F.isDeclaration())
        continue;
      DominatorTree DT(F);
      LoopInfo LI(DT);
      for (Loop *L : LI.getLoopsInPreorder()) {
        if (!L->isInnermost())
          continue;
        unsigned nCommit = 0, nWait1 = 0, nWait0 = 0;
        for (BasicBlock *BB : L->blocks()) {
          for (Instruction &I : *BB) {
            auto *CB = dyn_cast<CallBase>(&I);
            if (!CB)
              continue;
            StringRef text;
            if (auto *IA = dyn_cast<InlineAsm>(CB->getCalledOperand())) {
              text = IA->getAsmString();
            } else if (auto *Callee = CB->getCalledFunction()) {
              text = Callee->getName();
            }
            if (text.contains("wgmma.commit_group.sync.aligned") ||
                text.contains("wgmma.commit.group.sync.aligned"))
              ++nCommit;
            if (text.contains("wgmma.wait_group.sync.aligned 1"))
              ++nWait1;
            if (text.contains("wgmma.wait_group.sync.aligned 0"))
              ++nWait0;
          }
        }
        // Match either 2-unrolled single-dot (nCommit>=2, nWait1>=2, nWait0==0)
        // or rotated 2-dot intra-WG overlap (nCommit>=2, nWait1>=1, nWait0<=1).
        bool isTwoDotPipelined =
            (nCommit >= 2 && ((nWait1 >= 1 && nWait0 <= 1) ||
                              (nWait0 >= 1 && (nWait0 + nWait1) < nCommit)));
        if (!isTwoDotPipelined)
          continue;
        SmallVector<BasicBlock *, 4> latches;
        L->getLoopLatches(latches);
        for (BasicBlock *Latch : latches) {
          Instruction *Term = Latch->getTerminator();
          if (!Term)
            continue;
          SmallVector<Metadata *, 4> ops;
          ops.push_back(nullptr);
          bool hasPipe = false, hasUnroll = false;
          if (MDNode *existing = Term->getMetadata(LLVMContext::MD_loop)) {
            for (unsigned i = 1; i < existing->getNumOperands(); ++i) {
              Metadata *op = existing->getOperand(i).get();
              if (auto *sub = dyn_cast_or_null<MDNode>(op)) {
                if (sub->getNumOperands() >= 1) {
                  if (auto *s = dyn_cast_or_null<MDString>(
                          sub->getOperand(0).get())) {
                    if (s->getString() == "llvm.wgmma.pipeline")
                      hasPipe = true;
                    if (s->getString() == "llvm.loop.unroll.disable")
                      hasUnroll = true;
                  }
                }
              }
              ops.push_back(op);
            }
          }
          if (!hasPipe)
            ops.push_back(mdPipe);
          if (!hasUnroll)
            ops.push_back(mdUnroll);
          MDNode *loopID = MDNode::getDistinct(ctx, ops);
          loopID->replaceOperandWith(0, loopID);
          Term->setMetadata(LLVMContext::MD_loop, loopID);
        }
      }
    }
  });

  m.def("attach_datalayout", [](llvm::Module &module) {
    const std::string dataLayout =
        "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-i64:"
        "64-f16:16-f32:32-v16:16-v32:32-n16:32:64";
    module.setDataLayout(dataLayout);
  });

  // acblas
  auto acblas = m.def_submodule("acblas");

  py::class_<AcblasLtInstance>(acblas, "AcblasLt")
      .def(py::new_([](py::object workspace) {
        auto wrk_ptr = py::cast<uint64_t>(workspace.attr("data_ptr")());
        auto wrk_size = py::cast<size_t>(workspace.attr("numel")()) *
                        py::cast<size_t>(workspace.attr("element_size")());
        return new AcblasLtInstance(wrk_ptr, wrk_size);
      }))
      .def("matmul",
           [](AcblasLtInstance &self, py::object &A, py::object &B,
              py::object &C) {
             auto A_ptr = py::cast<uint64_t>(A.attr("data_ptr")());
             auto B_ptr = py::cast<uint64_t>(B.attr("data_ptr")());
             auto C_ptr = py::cast<uint64_t>(C.attr("data_ptr")());

             auto A_shape = py::cast<std::vector<int>>(A.attr("shape"));
             auto B_shape = py::cast<std::vector<int>>(B.attr("shape"));
             auto C_shape = py::cast<std::vector<int>>(C.attr("shape"));

             auto A_dtype =
                 py::cast<std::string>(A.attr("dtype").attr("__str__")());
             auto B_dtype =
                 py::cast<std::string>(B.attr("dtype").attr("__str__")());
             auto C_dtype =
                 py::cast<std::string>(C.attr("dtype").attr("__str__")());

             checkMatmulConstraints(A_dtype, B_dtype, C_dtype, A_shape, B_shape,
                                    C_shape);

             std::string dtype_str =
                 A_dtype.substr(A_dtype.find_last_of('.') + 1);
             hggcDataType_t dtype;
             if (dtype_str == "float8_e4m3fn") {
               dtype = HGGC_R_8F_E4M3;
             } else if (dtype_str == "float16") {
               dtype = HGGC_R_16F;
             } else if (dtype_str == "float32") {
               // Use FP32 inputs with TF32 compute in acblasLt (set in compute
               // type)
               dtype = HGGC_R_32F;
             } else if (dtype_str == "bfloat16") {
               dtype = HGGC_R_16BF;
             } else {
               throw std::runtime_error(
                   "Unsupported dtype for acblasLt.matmul: " + dtype_str);
             }

             self.matmul(A_shape[0], B_shape[0], A_shape[1], A_ptr, B_ptr,
                         C_ptr, dtype);
           })
      .def("gemm", [](AcblasLtInstance &self, py::object &A, py::object &B,
                      py::object &C, py::object &D, float alpha, float beta) {
        auto A_ptr = py::cast<uint64_t>(A.attr("data_ptr")());
        auto B_ptr = py::cast<uint64_t>(B.attr("data_ptr")());
        auto C_ptr = py::cast<uint64_t>(C.attr("data_ptr")());
        auto D_ptr = py::cast<uint64_t>(D.attr("data_ptr")());

        auto A_shape = py::cast<std::vector<int>>(A.attr("shape"));
        auto B_shape = py::cast<std::vector<int>>(B.attr("shape"));
        auto C_shape = py::cast<std::vector<int>>(C.attr("shape"));
        auto D_shape = py::cast<std::vector<int>>(D.attr("shape"));

        auto A_dtype = py::cast<std::string>(A.attr("dtype").attr("__str__")());
        auto B_dtype = py::cast<std::string>(B.attr("dtype").attr("__str__")());
        auto C_dtype = py::cast<std::string>(C.attr("dtype").attr("__str__")());
        auto D_dtype = py::cast<std::string>(D.attr("dtype").attr("__str__")());

        checkMatmulConstraints(A_dtype, B_dtype, D_dtype, A_shape, B_shape,
                               D_shape);
        if (C_dtype != "torch.float16") {
          throw std::runtime_error("C dtype must be float16, got " + C_dtype);
        }
        if (C_shape != D_shape) {
          throw std::runtime_error("C and D shapes must match");
        }

        std::string dtype_str = A_dtype.substr(A_dtype.find_last_of('.') + 1);
        hggcDataType_t dtype;
        if (dtype_str == "float8_e4m3fn") {
          dtype = HGGC_R_8F_E4M3;
        } else if (dtype_str == "float16") {
          dtype = HGGC_R_16F;
        } else if (dtype_str == "float32") {
          dtype = HGGC_R_32F;
        } else if (dtype_str == "bfloat16") {
          dtype = HGGC_R_16BF;
        } else {
          throw std::runtime_error("Unsupported dtype for acblasLt.gemm: " +
                                   dtype_str);
        }

        self.gemm(A_shape[0], B_shape[0], A_shape[1], A_ptr, B_ptr, C_ptr,
                  D_ptr, dtype, alpha, beta);
      });

  m.def("has_extern_deps", [](llvm::Module *dstMod) -> bool {
    // `global_smem` is special cased in Triton, so we ignore it here.
    for (const auto &g : dstMod->globals()) {
      if (g.hasExternalLinkage() && g.getName() != "global_smem") {
        return true;
      }
    }
    for (const auto &f : *dstMod) {
      if (f.hasExternalLinkage() && !f.hasExactDefinition() &&
          !f.isIntrinsic()) {
        return true;
      }
    }
    return false;
  });
}
