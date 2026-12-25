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

#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"

// clang-format off
#include "Dialect/PPUWS/IR/Dialect.h"
#include "Dialect/PPUWS/IR/Dialect.cpp.inc"
#include "llvm/ADT/TypeSwitch.h" // required by `Types.cpp.inc`
// clang-format on

using namespace mlir;
using namespace mlir::triton::ppuws;

void mlir::triton::ppuws::PPUWSDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "Dialect/PPUWS/IR/PPUWSAttrDefs.cpp.inc"
      >();

  addTypes<
#define GET_TYPEDEF_LIST
#include "Dialect/PPUWS/IR/Types.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "Dialect/PPUWS/IR/Ops.cpp.inc"
      >();
}

#define GET_ATTRDEF_CLASSES
#include "Dialect/PPUWS/IR/PPUWSAttrDefs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "Dialect/PPUWS/IR/Types.cpp.inc"
