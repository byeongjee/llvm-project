// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

void test_memset_inline_0(void *dst, int value) {
  __builtin_memset_inline(dst, value, 0);
}
// CIR-LABEL: cir.func{{.*}} @test_memset_inline_0
// CIR:         cir.memset_inline 0 bytes at %{{.*}} align(1) to %{{.*}} : !cir.ptr<!void>, !u8i
// LLVM-LABEL: @test_memset_inline_0(
// LLVM:         call void @llvm.memset.inline.p0.i64(ptr align 1 %{{.*}}, i8 %{{.*}}, i64 0, i1 false)

void test_memset_inline_4(void *dst, int value) {
  __builtin_memset_inline(dst, value, 4);
}
// CIR-LABEL: cir.func{{.*}} @test_memset_inline_4
// CIR:         %[[BYTE:.*]] = cir.cast integral %{{.*}} : !s32i -> !u8i
// CIR:         cir.memset_inline 4 bytes at %{{.*}} align(1) to %[[BYTE]] : !cir.ptr<!void>, !u8i
// LLVM-LABEL: @test_memset_inline_4(
// LLVM:         %[[BYTE:.*]] = trunc i32 %{{.*}} to i8
// LLVM:         call void @llvm.memset.inline.p0.i64(ptr align 1 %{{.*}}, i8 %[[BYTE]], i64 4, i1 false)

void test_memset_inline_aligned_buffer(unsigned long long *dst) {
  __builtin_memset_inline(dst, 0, sizeof(*dst));
}
// CIR-LABEL: cir.func{{.*}} @test_memset_inline_aligned_buffer
// CIR:         cir.memset_inline 8 bytes at %{{.*}} align(8) to %{{.*}} : !cir.ptr<!void>, !u8i
// LLVM-LABEL: @test_memset_inline_aligned_buffer(
// LLVM:         call void @llvm.memset.inline.p0.i64(ptr align 8 %{{.*}}, i8 0, i64 8, i1 false)
