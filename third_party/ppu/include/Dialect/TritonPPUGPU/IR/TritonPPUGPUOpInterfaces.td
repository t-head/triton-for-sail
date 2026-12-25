/*
 * Copyright (c) 2026 T-Head Semiconductor Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#ifndef TRITON_PPUGPU_OP_INTERFACES
#define TRITON_PPUGPU_OP_INTERFACES

include "mlir/IR/OpBase.td"

def TMAOpInterface : OpInterface<"TMAOpInterface"> {
  let description = [{
    Common interface for asynchronous PPU TMA operations.
  }];

  let cppNamespace = "::mlir::triton::ppu_gpu";

  let methods = [
    InterfaceMethod<
      /*desc=*/"Get the tensor descriptor",
      /*retType=*/"::mlir::Value",
      /*methodName=*/"getDesc",
      /*args=*/(ins)>,
  ];
}

def TMALoadLikeOpInterface : OpInterface<"TMALoadLikeOpInterface", [TMAOpInterface]> {
  let description = [{
    Common interface for asynchronous PPU TMA operations that write shared memory.
  }];

  let cppNamespace = "::mlir::triton::ppu_gpu";

  let methods = [
    InterfaceMethod<
      /*desc=*/"Get the destination memory descriptor",
      /*retType=*/"::mlir::Value",
      /*methodName=*/"getResult",
      /*args=*/(ins)>,
    InterfaceMethod<
      /*desc=*/"Get the completion barrier",
      /*retType=*/"::mlir::Value",
      /*methodName=*/"getBarrier",
      /*args=*/(ins)>,
    InterfaceMethod<
      /*desc=*/"Get the predicate",
      /*retType=*/"::mlir::Value",
      /*methodName=*/"getPred",
      /*args=*/(ins)>,
    InterfaceMethod<
      /*desc=*/"Return true if this load uses multicast",
      /*retType=*/"bool",
      /*methodName=*/"getMulticast",
      /*args=*/(ins),
      /*methodBody=*/[{}],
      /*defaultImplementation=*/[{
        return $_op->hasAttr("multicast");
      }]>,
  ];
}

#endif // TRITON_PPUGPU_OP_INTERFACES
