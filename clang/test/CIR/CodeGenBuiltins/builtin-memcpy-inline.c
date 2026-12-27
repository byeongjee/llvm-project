// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

void test_memcpy_inline_0(void *dst, const void *src) {
  __builtin_memcpy_inline(dst, src, 0);
}
// CIR-LABEL: cir.func{{.*}} @test_memcpy_inline_0
// CIR:         cir.memcpy_inline 0 bytes from %{{.*}} align(1) to %{{.*}} align(1) : !cir.ptr<!void> -> !cir.ptr<!void>
// LLVM-LABEL: @test_memcpy_inline_0(
// LLVM:         call void @llvm.memcpy.inline.p0.p0.i64(ptr align 1 %{{.*}}, ptr align 1 %{{.*}}, i64 0, i1 false)

void test_memcpy_inline_4(void *dst, const void *src) {
  __builtin_memcpy_inline(dst, src, 4);
}
// CIR-LABEL: cir.func{{.*}} @test_memcpy_inline_4
// CIR:         %[[DST:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!void>>, !cir.ptr<!void>
// CIR:         %[[SRC:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!void>>, !cir.ptr<!void>
// CIR:         cir.memcpy_inline 4 bytes from %[[SRC]] align(1) to %[[DST]] align(1) : !cir.ptr<!void> -> !cir.ptr<!void>
// LLVM-LABEL: @test_memcpy_inline_4(
// LLVM:         %[[DST:.*]] = load ptr, ptr %{{.*}}
// LLVM:         %[[SRC:.*]] = load ptr, ptr %{{.*}}
// LLVM:         call void @llvm.memcpy.inline.p0.p0.i64(ptr align 1 %[[DST]], ptr align 1 %[[SRC]], i64 4, i1 false)

void test_memcpy_inline_aligned_buffers(unsigned long long *dst,
                                        const unsigned int *src) {
  __builtin_memcpy_inline(dst, src, sizeof(*dst));
}
// CIR-LABEL: cir.func{{.*}} @test_memcpy_inline_aligned_buffers
// CIR:         cir.memcpy_inline 8 bytes from %{{.*}} align(4) to %{{.*}} align(8) : !cir.ptr<!void> -> !cir.ptr<!void>
// LLVM-LABEL: @test_memcpy_inline_aligned_buffers(
// LLVM:         call void @llvm.memcpy.inline.p0.p0.i64(ptr align 8 %{{.*}}, ptr align 4 %{{.*}}, i64 8, i1 false)
