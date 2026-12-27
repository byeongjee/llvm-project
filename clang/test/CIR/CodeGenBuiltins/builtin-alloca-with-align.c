// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

// The alignment argument is in bits.

void *over_aligned(unsigned long n) {
  return __builtin_alloca_with_align(n, 1024);
}
// CIR-LABEL: cir.func{{.*}} @over_aligned
// CIR:         cir.alloca "bi_alloca" align(128) size(%{{.*}}) : !cir.ptr<!u8i>
// LLVM-LABEL: @over_aligned(
// LLVM:         alloca i8, i64 %{{.*}}, align 128

void *under_aligned(unsigned long n) {
  return __builtin_alloca_with_align(n, 8);
}
// CIR-LABEL: cir.func{{.*}} @under_aligned
// CIR:         cir.alloca "bi_alloca" align(1) size(%{{.*}}) : !cir.ptr<!u8i>
// LLVM-LABEL: @under_aligned(
// LLVM:         alloca i8, i64 %{{.*}}, align 1{{$}}

void *uninitialized(unsigned long n) {
  return __builtin_alloca_with_align_uninitialized(n, 64);
}
// CIR-LABEL: cir.func{{.*}} @uninitialized
// CIR:         cir.alloca "bi_alloca" align(8) size(%{{.*}}) : !cir.ptr<!u8i>
// LLVM-LABEL: @uninitialized(
// LLVM:         alloca i8, i64 %{{.*}}, align 8
