// RUN: triton-opt %s -split-input-file -tritongpu-coalesce | FileCheck %s

// Each signed expression evaluates to -1. The final select therefore
// produces zero for every lane and the load must remain scalar.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: #[[$SCALAR:.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
  // CHECK-LABEL: @uniform_minsi
  tt.func public @uniform_minsi(%out: !tt.ptr<i32>, %base: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #blocked>
    %negative = arith.constant dense<-1> : tensor<64xi32, #blocked>
    %zero = arith.constant dense<0> : tensor<64xi32, #blocked>
    %p = arith.cmpi sgt, %r, %negative : tensor<64xi32, #blocked>
    %neg = arith.select %p, %negative, %zero : tensor<64xi1, #blocked>, tensor<64xi32, #blocked>
    %rhs = arith.constant dense<0> : tensor<64xi32, #blocked>
    %result = arith.minsi %neg, %rhs : tensor<64xi32, #blocked>
    %cond = arith.cmpi slt, %result, %zero : tensor<64xi32, #blocked>
    %off = arith.select %cond, %zero, %r : tensor<64xi1, #blocked>, tensor<64xi32, #blocked>
    %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #blocked>
    %addr = tt.addptr %ptr, %off : tensor<64x!tt.ptr<i32>, #blocked>, tensor<64xi32, #blocked>
    // CHECK: tt.load {{.*}} : tensor<64x!tt.ptr<i32>, #[[$SCALAR]]>
    %val = tt.load %addr : tensor<64x!tt.ptr<i32>, #blocked>
    %out_ptr = tt.splat %out : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #blocked>
    %dst = tt.addptr %out_ptr, %r : tensor<64x!tt.ptr<i32>, #blocked>, tensor<64xi32, #blocked>
    tt.store %dst, %val : tensor<64x!tt.ptr<i32>, #blocked>
    tt.return
  }
}

// -----
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: #[[$SCALAR:.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
  // CHECK-LABEL: @uniform_divsi
  tt.func public @uniform_divsi(%out: !tt.ptr<i32>, %base: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #blocked>
    %negative = arith.constant dense<-2> : tensor<64xi32, #blocked>
    %zero = arith.constant dense<0> : tensor<64xi32, #blocked>
    %p = arith.cmpi sgt, %r, %negative : tensor<64xi32, #blocked>
    %neg = arith.select %p, %negative, %zero : tensor<64xi1, #blocked>, tensor<64xi32, #blocked>
    %rhs = arith.constant dense<2> : tensor<64xi32, #blocked>
    %result = arith.divsi %neg, %rhs : tensor<64xi32, #blocked>
    %cond = arith.cmpi slt, %result, %zero : tensor<64xi32, #blocked>
    %off = arith.select %cond, %zero, %r : tensor<64xi1, #blocked>, tensor<64xi32, #blocked>
    %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #blocked>
    %addr = tt.addptr %ptr, %off : tensor<64x!tt.ptr<i32>, #blocked>, tensor<64xi32, #blocked>
    // CHECK: tt.load {{.*}} : tensor<64x!tt.ptr<i32>, #[[$SCALAR]]>
    %val = tt.load %addr : tensor<64x!tt.ptr<i32>, #blocked>
    %out_ptr = tt.splat %out : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #blocked>
    %dst = tt.addptr %out_ptr, %r : tensor<64x!tt.ptr<i32>, #blocked>, tensor<64xi32, #blocked>
    tt.store %dst, %val : tensor<64x!tt.ptr<i32>, #blocked>
    tt.return
  }
}

// -----
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "ppu:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: #[[$SCALAR:.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
  // CHECK-LABEL: @uniform_shrsi
  tt.func public @uniform_shrsi(%out: !tt.ptr<i32>, %base: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #blocked>
    %negative = arith.constant dense<-2> : tensor<64xi32, #blocked>
    %zero = arith.constant dense<0> : tensor<64xi32, #blocked>
    %p = arith.cmpi sgt, %r, %negative : tensor<64xi32, #blocked>
    %neg = arith.select %p, %negative, %zero : tensor<64xi1, #blocked>, tensor<64xi32, #blocked>
    %rhs = arith.constant dense<1> : tensor<64xi32, #blocked>
    %result = arith.shrsi %neg, %rhs : tensor<64xi32, #blocked>
    %cond = arith.cmpi slt, %result, %zero : tensor<64xi32, #blocked>
    %off = arith.select %cond, %zero, %r : tensor<64xi1, #blocked>, tensor<64xi32, #blocked>
    %ptr = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #blocked>
    %addr = tt.addptr %ptr, %off : tensor<64x!tt.ptr<i32>, #blocked>, tensor<64xi32, #blocked>
    // CHECK: tt.load {{.*}} : tensor<64x!tt.ptr<i32>, #[[$SCALAR]]>
    %val = tt.load %addr : tensor<64x!tt.ptr<i32>, #blocked>
    %out_ptr = tt.splat %out : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #blocked>
    %dst = tt.addptr %out_ptr, %r : tensor<64x!tt.ptr<i32>, #blocked>, tensor<64xi32, #blocked>
    tt.store %dst, %val : tensor<64x!tt.ptr<i32>, #blocked>
    tt.return
  }
}
