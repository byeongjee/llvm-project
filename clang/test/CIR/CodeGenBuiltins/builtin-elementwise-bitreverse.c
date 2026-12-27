// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

typedef int vint4 __attribute__((ext_vector_type(4)));
typedef unsigned int vuint4 __attribute__((ext_vector_type(4)));

short test_signed(short x) { return __builtin_elementwise_bitreverse(x); }
// CIR-LABEL:  cir.func{{.*}} @test_signed
// CIR:          %[[X:.*]] = cir.cast integral %{{.*}} : !s16i -> !u16i
// CIR:          %[[R:.*]] = cir.bitreverse %[[X]] : !u16i
// CIR:          cir.cast integral %[[R]] : !u16i -> !s16i
// LLVM-LABEL: @test_signed(
// LLVM:         call i16 @llvm.bitreverse.i16(i16 %{{.*}})

unsigned long test_unsigned(unsigned long x) {
  return __builtin_elementwise_bitreverse(x);
}
// CIR-LABEL:  cir.func{{.*}} @test_unsigned
// CIR-NOT:      cir.cast
// CIR:          cir.bitreverse %{{.*}} : !u64i
// CIR-NOT:      cir.cast
// LLVM-LABEL: @test_unsigned(
// LLVM:         call i64 @llvm.bitreverse.i64(i64 %{{.*}})

void test_int128(__int128 *x) { *x = __builtin_elementwise_bitreverse(*x); }
// CIR-LABEL:  cir.func{{.*}} @test_int128
// CIR:          cir.bitreverse %{{.*}} : !u128i
// LLVM-LABEL: @test_int128(
// LLVM:         call i128 @llvm.bitreverse.i128(i128 %{{.*}})

void test_bitint(_BitInt(31) *x) { *x = __builtin_elementwise_bitreverse(*x); }
// CIR-LABEL:  cir.func{{.*}} @test_bitint
// CIR:          cir.bitreverse %{{.*}} : !cir.int<u, 31, bitint>
// LLVM-LABEL: @test_bitint(
// LLVM:         call i31 @llvm.bitreverse.i31(i31 %{{.*}})

void test_signed_vector(vint4 *x) {
  *x = __builtin_elementwise_bitreverse(*x);
}
// CIR-LABEL:  cir.func{{.*}} @test_signed_vector
// CIR:          %[[X:.*]] = cir.cast integral %{{.*}} : !cir.vector<4 x !s32i> -> !cir.vector<4 x !u32i>
// CIR:          %[[R:.*]] = cir.bitreverse %[[X]] : !cir.vector<4 x !u32i>
// CIR:          cir.cast integral %[[R]] : !cir.vector<4 x !u32i> -> !cir.vector<4 x !s32i>
// LLVM-LABEL: @test_signed_vector(
// LLVM:         call <4 x i32> @llvm.bitreverse.v4i32(<4 x i32> %{{.*}})

void test_unsigned_vector(vuint4 *x) {
  *x = __builtin_elementwise_bitreverse(*x);
}
// CIR-LABEL:  cir.func{{.*}} @test_unsigned_vector
// CIR:          cir.bitreverse %{{.*}} : !cir.vector<4 x !u32i>
// LLVM-LABEL: @test_unsigned_vector(
// LLVM:         call <4 x i32> @llvm.bitreverse.v4i32(<4 x i32> %{{.*}})

// Reversing a single bit is the identity, so no cir.bitreverse is emitted.
_Bool test_bool(_Bool x) { return __builtin_elementwise_bitreverse(x); }
// CIR-LABEL:  cir.func{{.*}} @test_bool
// CIR-NOT:      cir.bitreverse
// CIR:          cir.return
