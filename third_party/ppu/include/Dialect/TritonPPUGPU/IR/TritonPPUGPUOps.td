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

#ifndef TRITON_PPUGPU_OPS
#define TRITON_PPUGPU_OPS

include "mlir/IR/OpBase.td"
include "triton/Dialect/Triton/IR/TritonDialect.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/Triton/IR/TritonAttrDefs.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"
include "triton/Dialect/Triton/IR/TritonOpInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypeInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypes.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUMemoryEffects.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUOpInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td" // Pure
include "TritonPPUGPUDialect.td"
include "TritonPPUGPUAttrDefs.td"
include "TritonPPUGPUOpInterfaces.td"

class TT_PPUGPU_Op<string mnemonic, list<Trait> traits = []>
    : Op<TritonPPUGPU_Dialect, mnemonic, !listconcat(traits, [])>;

// Barrier/TMA ops use the same layout verification as the reference; existing
// AIU/MMA ops keep their current traits.
class TT_PPUGPU_TMA_Op<string mnemonic, list<Trait> traits = []>
    : TT_PPUGPU_Op<mnemonic, !listconcat(traits, [VerifyTensorLayoutsTrait])>;

//
// Interfaces
//
def GlobalMemory : Resource<"::mlir::triton::GlobalMemory">;

def AsyncAIUCopyGlobalToLocalOp
    : TT_PPUGPU_Op<
          "async_aiu_copy_global_to_local", [SameVariadicOperandSize]> {
  let summary = "copy data from global memory to local memory asynchronously";

  let description = [{
    This operation copies data from global memory to local memory asynchronously.
    This is analogue to tt.load except the data are copied to local memory pointed
    by by the memory descriptor instread of a distributed tensor. The rest of the
    operands are the same as tt.load.
  }];

  let arguments = (ins Arg<TT_PtrType, "", [MemRead<GlobalMemory>]>:$src,
      Variadic<I32>:$coord, Variadic<I64>:$shape, Variadic<I64>:$strides,
      Arg<TTG_MemDescType, "", GenericSharedWrite>:$result,
      DefaultValuedAttr<TT_CacheModifierAttr,
                        "triton::CacheModifier::NONE">:$cache,
      DefaultValuedAttr<TT_EvictionPolicyAttr,
                        "triton::EvictionPolicy::NORMAL">:$evict,
      DefaultValuedAttr<BoolAttr, "false">:$isVolatile);

  let results = (outs TTG_AsyncToken:$token);

  // Specify cacheModifier and evictionPolicy explicitly, instead of leaving
  // them in attr-dict, because this way their values get printed as strings,
  // rather than as opaque integers.
  //
  // Note there are no commas between other, cacheModifier, and evictionPolicy,
  // due to limitations in MLIR's asm parser.
  let assemblyFormat = [{
    $src `[` $coord `]` `[` $shape `]` `[` $strides `]` $result
    oilist(`cacheModifier` `=` $cache | `evictionPolicy` `=` $evict)
    attr-dict `:` type($src) `->` type($result)
  }];
}

def TTPG_FenceAsyncSharedOp : TT_PPUGPU_TMA_Op<"fence_async_shared"> {
  let arguments = (ins BoolAttr:$bCluster);

  let summary = "fence proxy async";

  let assemblyFormat = "attr-dict";

  let extraClassDeclaration = [{
    static bool isSupported(int computeCapability) {
      return computeCapability >= 90;
    }
  }];
}

def TTPG_ClusterArriveOp : TT_PPUGPU_Op<"cluster_arrive", []> {
  let arguments = (ins I1Attr:$relaxed);
  let assemblyFormat = "attr-dict";
}

def TTPG_ClusterWaitOp : TT_PPUGPU_Op<"cluster_wait", []> {
  let assemblyFormat = "attr-dict";
}

def TTPG_ClusterBarrierOp : TT_PPUGPU_Op<"cluster_barrier", []> {
  let arguments = (ins DefaultValuedAttr<BoolAttr, "false">:$relaxed);
  let summary = "Synchronize all warps at cluster scope";
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

//
// WarpGroupDot Op
//
def TTPG_WarpGroupDotOp
    : TT_PPUGPU_Op<"warp_group_dot",
                   [DeclareOpInterfaceMethods<InferTypeOpInterface>,
                    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
                    DeclareOpInterfaceMethods<DotOpInterface>,
                    TypesMatchWith<"result's type matches accumulator's type",
                                   "d", "c", "$_self">]> {
  let summary = "warp group dot";

  let description = [{
    $d = matrix_multiply($a, $b) + $c. For docs on InputPrecisionAttr, see TT_DotOp
  }];

  let arguments = (ins TTG_TensorOrMemDesc:$a, TTG_MemDescType:$b,
      TT_FpIntTensor:$c, Optional<I1>:$useC,
      DefaultValuedAttr<TT_InputPrecisionAttr,
                        "::mlir::triton::InputPrecision::IEEE">:$inputPrecision,
      DefaultValuedAttr<I32Attr, "0">:$maxNumImpreciseAcc,
      DefaultValuedAttr<BoolAttr, "false">:$isAsync);

  let results = (outs TT_FpIntTensor:$d);

  let assemblyFormat = [{
    $a`,` $b`,` $c (`,` $useC^)? attr-dict
    `:` type($a) `*` qualified(type($b)) `->` type($d)
  }];

  let extraClassDeclaration = [{
    bool needsPartialAccumulator();
  }];

  let hasVerifier = 1;
}

//
// WarpGroupDotScaled Op
//
def TTPG_WarpGroupDotScaledOp
    : TT_PPUGPU_Op<"warp_group_dot_scaled",
                   [DeclareOpInterfaceMethods<InferTypeOpInterface>,
                    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
                    DeclareOpInterfaceMethods<DotOpInterface, ["verifyDims"]>,
                    TypesMatchWith<"result's type matches accumulator's type",
                                   "d", "c", "$_self">,
                    AttrSizedOperandSegments]> {
  let summary = "warp group scaled dot";

  let description = [{
    $d = matrix_multiply(scale($a, $a_scale), scale($b, $b_scale)) + $c.
    Where scale(x, s) applies per-block microscaling following the MXFP spec.
    This op assumes WGMMA hardware supports block-scaled operations natively.
  }];

  let arguments = (ins TTG_MemDescType:$a, TTG_MemDescType:$b,
      TT_FpIntTensor:$c, Optional<RankedTensorOf<[TT_Float, I8]>>:$a_scale,
      Optional<RankedTensorOf<[TT_Float, I8]>>:$b_scale,
      TT_ScaleDotElemTypeAttr:$a_type, TT_ScaleDotElemTypeAttr:$b_type,
      Optional<I1>:$useC, DefaultValuedAttr<I32Attr, "0">:$maxNumImpreciseAcc,
      DefaultValuedAttr<BoolAttr, "false">:$isAsync);

  let results = (outs TT_FpIntTensor:$d);

  let assemblyFormat = [{
    $a (`scale` $a_scale^)? `,` $b (`scale` $b_scale^)? `,` $c`,` (`,` $useC^)?
    `lhs` `=` $a_type `rhs` `=` $b_type attr-dict
    `:` qualified(type($a)) `*` qualified(type($b)) `->` type($d)
    `,` qualified(type($a_scale)) `,` qualified(type($b_scale))
  }];

  let extraClassDeclaration = [{
    bool needsPartialAccumulator();
  }];

  let hasVerifier = 1;
}

def TTPG_WarpGroupDotWaitOp
    : TT_PPUGPU_Op<"warp_group_dot_wait",
                   [DeclareOpInterfaceMethods<InferTypeOpInterface>,
                    AllTypesMatch<["inputs", "outputs"]>]> {
  let summary = "warp group dot wait";
  let arguments = (ins Variadic<TTG_TensorOrMemDesc>:$inputs, I32Attr:$pendings,
      UnitAttr:$warpGroupLocal);
  let results = (outs Variadic<TTG_TensorOrMemDesc>:$outputs);
  let description = [{
    Waits until there are $pendings or fewer outstanding async dot operations.

    $inputs must be the tensors corresponding to the async dot ops that we're
    waiting on.  For example, if there are N pending async dot ops and we call
    `warp_group_dot_wait 1`, then $inputs must be the result of the first dot op.

    The `warpGroupLocal` attribute specifies that we only wait for the local
    warp group, and if num_warps > 4 then shared memory inputs may still be in
    use by other warp groups. This is useful when only the result register
    values need to be ready and the shared memory inputs will not be overwritten.
  }];

  let assemblyFormat = "$inputs attr-dict `:` type($inputs)";
  let hasVerifier = 1;
}

def TTPG_InitBarrierOp
    : TT_PPUGPU_TMA_Op<
          "init_barrier", [DeclareOpInterfaceMethods<
                              MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "Initialize a barrier in the given shared memory allocation.";

  let description = [{
      Initializes a shared memory allocation with mbarrier information.
      `alloc` is a descriptor to the shared memory allocation. `count` is the
      number of arrives expected by the barrier.

      This lowers to PTX mbarrier.init.shared::cta.b64.
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", GenericSharedWrite>:$alloc,
      I32Attr:$count);
  let assemblyFormat =
      "$alloc `,` $count attr-dict `:` qualified(type($alloc))";
  let hasVerifier = 1;
}

def TTPG_InvalBarrierOp
    : TT_PPUGPU_TMA_Op<
          "inval_barrier", [DeclareOpInterfaceMethods<
                               MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "Invalidate a barrier allocation.";

  let description = [{
    Invalidate a barrier allocation so that it can be re-used. According to PTX
    spec this has to be done before any reuse of the memory used by mbarrier.
  }];

  let hasVerifier = 1;
  let arguments = (ins Arg<TTG_MemDescType, "", GenericSharedWrite>:$alloc);
  let assemblyFormat = "$alloc attr-dict `:` qualified(type($alloc))";
}

def TTPG_BarrierExpectOp
    : TT_PPUGPU_TMA_Op<
          "barrier_expect",
          [DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>,
           DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "Signal a barrier of an expected number of bytes to be copied.";

  let description = [{
    This signal the barrier that `size` bytes are expected to be copied. The
    associated barrier wait will block until the expected number of bytes are copied.
  }];

  let hasVerifier = 1;
  let arguments = (ins Arg<TTG_MemDescType, "", BarrierSharedWrite>:$alloc,
      I32Attr:$size, I1:$pred);

  let assemblyFormat = [{
    $alloc `,` $size attr-dict `,` $pred `:` qualified(type($alloc))
  }];
}

def TTPG_WaitBarrierOp
    : TT_PPUGPU_TMA_Op<
          "wait_barrier", [AttrSizedOperandSegments,
                           DeclareOpInterfaceMethods<
                               MBarrierOpInterface, ["getBarrier"]>,
                           DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "wait until the mbarrier phase completes.";

  let description = [{
    Blocks the program progress until the mbarrier object in `alloc` completes
    its current phase.

    This lowers a waitloop using PTX instruction
    mbarrier.try_wait.parity.shared::cta.b64.

    Accepts optional list of memory. If present, it is assumed that any of the
    dependencies may be accessed until the barrier completes.
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$alloc,
      I32:$phase, Optional<I1>:$pred, Variadic<TTG_MemDescType>:$deps);

  let builders =
      [OpBuilder<(ins "Value":$alloc, "Value":$phase), [{
    build($_builder, $_state, alloc, phase, /*pred=*/static_cast<mlir::Value>(nullptr), /*deps=*/{});
    }]>,
       OpBuilder<(ins "Value":$alloc, "Value":$phase, "Value":$pred), [{
    build($_builder, $_state, alloc, phase, pred, /*deps=*/{});
    }]>,
       OpBuilder<(ins "Value":$alloc, "Value":$phase, "ValueRange":$deps), [{
    build($_builder, $_state, alloc, phase, /*pred=*/static_cast<mlir::Value>(nullptr), deps);
    }]>,
  ];

  let assemblyFormat = [{
    $alloc `,` $phase (`,` $pred^)? (`deps` $deps^)?
    attr-dict `:` qualified(type($alloc)) (`,` type($deps)^)?
  }];
  let hasVerifier = 1;
}

def TTPG_ArriveBarrierOp
    : TT_PPUGPU_TMA_Op<
          "arrive_barrier",
          [DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>,
           DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "perform the arrive operation on an mbarrier";
  let description = [{
    The `ttpg.arrive_barrier` operation performs the "arrive" operation on an
    mbarrier object in shared memory. The operation requires a `count` attribute
    of at least 1, and decreasing the pending arrival count of the mbarrier by
    the specific count.

    The operation accepts an optional predicate.

    Example:

    ```mlir
    ttpg.arrive_barrier %barrier, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttpg.arrive_barrier %barrier, 1, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ```
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$alloc,
      I32Attr:$count, Optional<I1>:$pred);

  let assemblyFormat = [{
    $alloc `,` $count (`,` $pred^)? attr-dict `:` qualified(type($alloc))
  }];

  let builders = [OpBuilder<(ins "Value":$alloc, "uint32_t":$count), [{
      return build($_builder, $_state, alloc, count, /*pred=*/Value());
    }]>];

  let hasVerifier = 1;
}

def TTPG_AsyncCopyMbarrierArriveOp
    : TT_PPUGPU_TMA_Op<"async_copy_mbarrier_arrive",
                       [DeclareOpInterfaceMethods<MBarrierOpInterface>]> {
  let summary =
      "arrive on mbarrier once all previously issued copies are completed";
  let arguments = (ins Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
      UnitAttr:$noIncrement);
  let assemblyFormat = "$barrier attr-dict `:` qualified(type($barrier))";
}

def TTPG_AsyncTMACopyGlobalToLocalOp
    : TT_PPUGPU_TMA_Op<"async_tma_copy_global_to_local",
                       [TMALoadLikeOpInterface,
                        DeclareOpInterfaceMethods<MBarrierOpInterface>,
                        DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "copy data based on descriptor from global memory to local "
                "memory asynchronously";

  let description = [{
    This operation copies data from global memory to local memory
    asynchronously.  This is analogue to tt.load except the data are copied to
    local memory pointed by the memory descriptor instead of a distributed
    tensor. The data copied depends on the global memory descriptor pointed to
    by `desc`.
  }];

  let hasVerifier = 1;
  let arguments =
      (ins Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
          Variadic<I32>:$coord,
          Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
          Arg<TTG_MemDescType, "", AsyncSharedWrite>:$result, I1:$pred,
          DefaultValuedAttr<TT_CacheModifierAttr,
                            "triton::CacheModifier::NONE">:$cache,
          DefaultValuedAttr<TT_EvictionPolicyAttr,
                            "triton::EvictionPolicy::NORMAL">:$evict,
          DefaultValuedAttr<BoolAttr, "false">:$isVolatile);

  let assemblyFormat = [{
    $desc `[` $coord `]` $result `,` $barrier `,` $pred
    oilist(`cacheModifier` `=` $cache | `evictionPolicy` `=` $evict)
    attr-dict `:` qualified(type($desc)) `,` qualified(type($barrier)) `->` qualified(type($result))
  }];
}

def TTPG_AsyncTMACopyLocalToGlobalOp
    : TT_PPUGPU_TMA_Op<"async_tma_copy_local_to_global",
                       [DeclareOpInterfaceMethods<TMAOpInterface>]> {
  let summary = "copy data based on descriptor from local memory to global "
                "memory asynchronously";

  let description = [{
    This operation copies data from local memory to global memory
    asynchronously.  This is analogue to tt.store except the data are copied from
    local memory pointed by the memory descriptor instead of a distributed
    tensor. The data copied depends on the global memory descriptor pointed to
    by `desc`.
  }];

  let arguments =
      (ins Arg<TT_TensorDescType,
               "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
          Variadic<I32>:$coord, Arg<TTG_MemDescType, "", AsyncSharedRead>:$src);

  let assemblyFormat = [{
    $desc `[` $coord `]` $src
    attr-dict `:` qualified(type($desc)) `,` qualified(type($src))
  }];
}

def TTPG_AsyncTMAReduceOp
    : TT_PPUGPU_TMA_Op<
          "async_tma_reduce", [DeclareOpInterfaceMethods<TMAOpInterface>,
                               MemoryEffects<[MemRead<GlobalMemory>,
                                              MemWrite<GlobalMemory>]>]> {
  let summary = "reduce result in gmem based on a TMA descriptor";

  let description = [{
    This operation copies data from local memory to global memory
    asynchronously, and atomically performs the specified reduction kind.
    Atomicity is at the granularity of individual elements, and only relaxed
    semantics are implied.
  }];

  let arguments = (ins TT_DescriptorReduceKindAttr:$kind,
      Arg<TT_TensorDescType,
          "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
      Variadic<I32>:$coord, Arg<TTG_MemDescType, "", AsyncSharedRead>:$src);

  let assemblyFormat = [{
    $kind `,` $desc `[` $coord `]` $src
    attr-dict `:` qualified(type($desc)) `,` qualified(type($src))
  }];
  let extraClassDeclaration = [{
    static bool isSupportedReduceKind(::mlir::triton::DescriptorReduceKind kind,
                                      ::mlir::Type elementType);
  }];
  let hasVerifier = 1;
}

def TTPG_AsyncTMAGatherOp
    : TT_PPUGPU_TMA_Op<"async_tma_gather",
                       [TMALoadLikeOpInterface,
                        DeclareOpInterfaceMethods<MBarrierOpInterface>,
                        DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "gather data based on descriptor from global memory to local "
                "memory asynchronously";

  let description = [{
    This operation gathers multiple rows of data from global memory matrix to
    local memory asynchronously.  This is similar to
    async_tma_copy_global_to_local except that each row is indexed independently.
  }];

  let arguments =
      (ins Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
          RankedTensorOf<[I32]>:$x_offsets, I32:$y_offset,
          Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
          Arg<TTG_MemDescType, "", AsyncSharedWrite>:$result, I1:$pred);

  let assemblyFormat = [{
    $desc `[` $x_offsets `,` $y_offset `]` $result `,` $barrier `,` $pred
    attr-dict `:` type(operands)
  }];

  let hasVerifier = 1;
}

def TTPG_AsyncTMAScatterOp
    : TT_PPUGPU_TMA_Op<
          "async_tma_scatter", [DeclareOpInterfaceMethods<TMAOpInterface>]> {
  let summary = "scatter data from local memory into global memory based on a "
                "descriptor asynchronously";

  let description = [{
    The `ttpg.async_tma_scatter` operation scatters multiple separately-indexed
    rows of data from local memory into global memory asynchronously. The
    operation scatters a 2D tensor in shared memory, laid out by core tensor
    tiles nvmma_shared layout into separately indexed rows in global
    memory at a given `y` offset.
  }];

  let arguments =
      (ins Arg<TT_TensorDescType,
               "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
          RankedTensorOf<[I32]>:$x_offsets, I32:$y_offset,
          Arg<TTG_MemDescType, "", AsyncSharedRead>:$src);

  let assemblyFormat = [{
    $desc `[` $x_offsets `,` $y_offset `]` $src
    attr-dict `:` type(operands)
  }];

  let hasVerifier = 1;
}

def TTPG_TMAStoreWaitOp
    : TT_PPUGPU_TMA_Op<"async_tma_store_wait", [MemWaitOpInterface]> {
  let summary = "wait for pending TMA store operations.";
  let arguments = (ins I32Attr:$pendings, UnitAttr:$read_only);
  let description = [{
    Wait for the associated store operations to complete. When `read_only` is
    set, only wait until their reads from shared memory have completed. This is
    needed before shared memory can be written to again.
  }];

  let builders = [OpBuilder<(ins "int32_t":$pendings), [{
      build($_builder, $_state, pendings, /*read_only=*/false);
    }]>];
  let assemblyFormat = "attr-dict";
  let extraClassDeclaration = [{
    bool getMayCompleteGlobalWrites() { return !getReadOnly(); }
  }];
}

def TTPG_ReinterpretTensorDescOp
    : TT_PPUGPU_TMA_Op<"reinterpret_tensor_descriptor", [Pure]> {
  let summary = "reinterpret a raw PPU TMA descriptor pointer as a typed "
                "tensor descriptor";
  let arguments = (ins TT_Ptr:$rawDesc);
  let results = (outs TT_TensorDescType:$result);
  let assemblyFormat = [{
    $rawDesc attr-dict `:` qualified(type($rawDesc)) `to` qualified(type($result))
  }];
}

def TTPG_TensormapCreateOp
    : TT_PPUGPU_TMA_Op<
          "tensormap_create", [MemoryEffects<[MemRead<GlobalMemory>,
                                              MemWrite<GlobalMemory>]>,
                               AttrSizedOperandSegments]> {
  let summary = "create a PPU TMA descriptor on device";
  let arguments = (ins TT_PtrType:$desc_ptr, TT_PtrType:$global_address,
      Variadic<I32>:$box_dim, Variadic<I32>:$global_dim,
      Variadic<I64>:$global_stride, Variadic<I32>:$element_stride,
      ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<15>]>:$elem_type,
      ConfinedAttr<I32Attr, [IntNonNegative,
                             IntMaxValue<2>]>:$interleave_layout,
      ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<3>]>:$swizzle_mode,
      ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<1>]>:$fill_mode);
  let extraClassDeclaration = [{
    int32_t getRank() {
      return getBoxDim().size();
    }
  }];
  let assemblyFormat = [{
    $desc_ptr `,` $global_address `,`
    `[` $box_dim `]` `,`
    `[` $global_dim `]` `,`
    `[` $global_stride `]` `,`
    `[` $element_stride `]`
    attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def TTPG_TensormapFenceproxyAcquireOp
    : TT_PPUGPU_TMA_Op<"tensormap_fenceproxy_acquire",
                       [MemoryEffects<[MemWrite<GlobalMemory>]>]> {
  let summary = "acquire visibility of a PPU TMA descriptor";
  let arguments = (ins TT_PtrType:$desc_ptr);
  let assemblyFormat = "$desc_ptr attr-dict `:` qualified(type($desc_ptr))";
}

#endif
