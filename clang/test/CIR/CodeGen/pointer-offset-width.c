// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

int *add_int128(int *p, __int128 i) { return p + i; }
// CIR-LABEL: cir.func{{.*}} @add_int128
// CIR:         %[[I:.*]] = cir.cast integral %{{.*}} : !s128i -> !s64i
// CIR:         cir.ptr_stride {{.*}}%{{.*}}, %[[I]] : (!cir.ptr<!s32i>, !s64i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define{{.*}} ptr @add_int128(
// LLVM:         %[[I:.*]] = trunc i128 %{{.*}} to i64
// LLVM:         getelementptr inbounds{{.*}} [4 x i8], ptr %{{.*}}, i64 %[[I]]

int *add_bitint(int *p, unsigned _BitInt(9) i) { return i + p; }
// CIR-LABEL: cir.func{{.*}} @add_bitint
// CIR:         %[[I:.*]] = cir.cast integral %{{.*}} -> !u64i
// CIR:         cir.ptr_stride {{.*}}%{{.*}}, %[[I]] : (!cir.ptr<!s32i>, !u64i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define{{.*}} ptr @add_bitint(
// LLVM:         %[[I:.*]] = zext i9 %{{.*}} to i64
// LLVM:         getelementptr inbounds{{.*}} [4 x i8], ptr %{{.*}}, i64 %[[I]]
