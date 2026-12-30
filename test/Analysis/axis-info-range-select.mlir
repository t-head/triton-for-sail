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
