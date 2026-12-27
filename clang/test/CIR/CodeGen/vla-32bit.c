// RUN: %clang_cc1 -triple i686-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple i686-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple i686-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

// The number of elements in a variable-length array, its size and the argument
// of __builtin_alloca are of type size_t, which is 32 bits wide on this target.

void vla(int n) { int a[n]; }

// CIR-LABEL: cir.func{{.*}} @vla(
// CIR:         %[[N:.*]] = cir.load{{.*}} : !cir.ptr<!s32i>, !s32i
// CIR:         %[[COUNT:.*]] = cir.cast integral %[[N]] : !s32i -> !u32i
// CIR:         cir.alloca "a" {{.*}} size(%[[COUNT]]) : !cir.ptr<!s32i>, !u32i

// LLVM-LABEL: define{{.*}} void @vla(
// LLVM:         %[[N:.*]] = load i32, ptr %{{.*}}
// LLVM:         alloca i32, i32 %[[N]], align

void *builtin_alloca(__SIZE_TYPE__ n) { return __builtin_alloca(n); }

// CIR-LABEL: cir.func{{.*}} @builtin_alloca(
// CIR:         %[[N:.*]] = cir.load{{.*}} : !cir.ptr<!u32i>, !u32i
// CIR:         cir.alloca "bi_alloca" align(16) size(%[[N]]) : !cir.ptr<!u8i>, !u32i

// LLVM-LABEL: define{{.*}} ptr @builtin_alloca(
// LLVM:         %[[N:.*]] = load i32, ptr %{{.*}}
// LLVM:         alloca i8, i32 %[[N]], align 16

__SIZE_TYPE__ vla_size(int n) { return sizeof(int[n]); }

// CIR-LABEL: cir.func{{.*}} @vla_size(
// CIR:         %[[COUNT:.*]] = cir.cast integral %{{.*}} : !s32i -> !u32i
// CIR:         %[[ELEMENT_SIZE:.*]] = cir.const #cir.int<4> : !u32i
// CIR:         cir.mul nuw %[[ELEMENT_SIZE]], %[[COUNT]] : !u32i

// LLVM-LABEL: define{{.*}} i32 @vla_size(
// LLVM:         %[[N:.*]] = load i32, ptr %{{.*}}
// LLVM:         mul nuw i32 4, %[[N]]
