// RUN: triton-opt %s -test-print-alignment -verify-diagnostics=only-expected -o /dev/null

// Truncating 2 to i1 selects the uniform zero offset.
tt.func public @trunc_select() -> tensor<2xi32> {
  %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
  %two = arith.constant dense<2> : tensor<2xi32>
  %zero = arith.constant dense<0> : tensor<2xi32>
  %p = arith.cmpi slt, %r, %two : tensor<2xi32>
  %even = arith.select %p, %two, %zero : tensor<2xi1>, tensor<2xi32>
  // expected-remark @below {{constant_value = 0}}
  %flag = arith.trunci %even : tensor<2xi32> to tensor<2xi1>
  // expected-remark @below {{contiguity = [1], divisibility = [4611686018427387904], constancy = [2], constant_value = 0}}
  %off = arith.select %flag, %r, %zero : tensor<2xi1>, tensor<2xi32>
  tt.return %off : tensor<2xi32>
}

// Treat -1 as signed or unsigned according to the predicate. A false
// contiguity of 64 on the final select would allow a vectorized load.
tt.func public @signed_select() -> tensor<64xi32> {
  %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %minus_one = arith.constant dense<-1> : tensor<64xi32>
  %zero = arith.constant dense<0> : tensor<64xi32>
  %p = arith.cmpi sgt, %r, %minus_one : tensor<64xi32>
  %neg = arith.select %p, %minus_one, %zero : tensor<64xi1>, tensor<64xi32>
  // expected-remark @below {{constant_value = 1}}
  %cond = arith.cmpi slt, %neg, %zero : tensor<64xi32>
  // expected-remark @below {{constant_value = 0}}
  %unsigned = arith.cmpi ult, %neg, %zero : tensor<64xi32>
  // expected-remark @below {{constant_value = 4294967295}}
  %wide = arith.extui %neg : tensor<64xi32> to tensor<64xi64>
  // expected-remark @below {{constant_value = -1}}
  %signed = arith.extsi %neg : tensor<64xi32> to tensor<64xi64>
  // expected-remark @below {{contiguity = [1], divisibility = [4611686018427387904], constancy = [64], constant_value = 0}}
  %off = arith.select %cond, %zero, %r : tensor<64xi1>, tensor<64xi32>
  tt.return %off : tensor<64xi32>
}

// Fold in i8, then store the zero-extended bit pattern in AxisInfo.
// Undefined or poison results must not be reported as known constants.
tt.func public @integer_folding() {
  %neg = arith.constant dense<-3> : tensor<4xi8>
  %zero = arith.constant dense<0> : tensor<4xi8>
  %two = arith.constant dense<2> : tensor<4xi8>
  %three = arith.constant dense<3> : tensor<4xi8>
  %eight = arith.constant dense<8> : tensor<4xi8>
  %min = arith.constant dense<-128> : tensor<4xi8>
  %minus_one = arith.constant dense<-1> : tensor<4xi8>
  // expected-remark @below {{constant_value = 253}}
  %0 = arith.minsi %neg, %zero : tensor<4xi8>
  // expected-remark @below {{constant_value = 0}}
  %1 = arith.minui %neg, %zero : tensor<4xi8>
  // expected-remark @below {{constant_value = 0}}
  %2 = arith.maxsi %neg, %zero : tensor<4xi8>
  // expected-remark @below {{constant_value = 253}}
  %3 = arith.maxui %neg, %zero : tensor<4xi8>
  // expected-remark @below {{constant_value = 255}}
  %4 = arith.divsi %neg, %two : tensor<4xi8>
  // expected-remark @below {{constant_value = 126}}
  %5 = arith.divui %neg, %two : tensor<4xi8>
  // expected-remark @below {{constant_value = 255}}
  %6 = arith.remsi %neg, %two : tensor<4xi8>
  // expected-remark @below {{constant_value = 1}}
  %7 = arith.remui %neg, %two : tensor<4xi8>
  // expected-remark @below {{constant_value = 255}}
  %8 = arith.shrsi %neg, %two : tensor<4xi8>
  // expected-remark @below {{constant_value = 63}}
  %9 = arith.shrui %neg, %two : tensor<4xi8>
  // expected-remark @below {{constant_value = 244}}
  %10 = arith.shli %neg, %two : tensor<4xi8>
  // expected-remark @below {{constant_value = 0}}
  %11 = arith.addi %neg, %three : tensor<4xi8>
  // expected-remark @below {{constant_value = 254}}
  %12 = arith.subi %zero, %two : tensor<4xi8>
  // expected-remark @below {{constant_value = 250}}
  %13 = arith.muli %neg, %two : tensor<4xi8>
  // expected-remark @below {{constant_value = <none>}}
  %14 = arith.divsi %neg, %zero : tensor<4xi8>
  // expected-remark @below {{constant_value = <none>}}
  %15 = arith.remsi %neg, %zero : tensor<4xi8>
  // expected-remark @below {{constant_value = <none>}}
  %16 = arith.divsi %min, %minus_one : tensor<4xi8>
  // expected-remark @below {{constant_value = <none>}}
  %17 = arith.shrsi %neg, %eight : tensor<4xi8>
  tt.return
}
