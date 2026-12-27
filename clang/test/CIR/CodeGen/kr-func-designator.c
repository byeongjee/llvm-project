// RUN: %clang_cc1 -std=c17 -triple x86_64-unknown-linux-gnu -Wno-deprecated-non-prototype -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -std=c17 -triple x86_64-unknown-linux-gnu -Wno-deprecated-non-prototype -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -std=c17 -triple x86_64-unknown-linux-gnu -Wno-deprecated-non-prototype -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

// An expression that names a function defined with an identifier list has the
// type int (), even though the function has parameters.
int two(a, b) int a, b; { return a + b; }
int one(a) int a; { return a; }

int (*decay(int k))() { return k ? two : one; }

// CIR-LABEL: cir.func{{.*}} @decay
// CIR-DAG:     %[[TWO:.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.func<(!s32i, !s32i) -> !s32i>> -> !cir.ptr<!cir.func<(...) -> !s32i>>
// CIR-DAG:     %[[ONE:.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.func<(!s32i) -> !s32i>> -> !cir.ptr<!cir.func<(...) -> !s32i>>
// CIR:         cir.select if %{{.*}} then %[[TWO]] else %[[ONE]]

// LLVM-LABEL: define{{.*}} ptr @decay
// LLVM:         select i1 %{{.*}}, ptr @two, ptr @one

int (*address(int k))() { return k ? &two : &one; }

// CIR-LABEL: cir.func{{.*}} @address
// CIR-DAG:     cir.cast bitcast %{{.*}} : !cir.ptr<!cir.func<(!s32i, !s32i) -> !s32i>> -> !cir.ptr<!cir.func<(...) -> !s32i>>
// CIR-DAG:     cir.cast bitcast %{{.*}} : !cir.ptr<!cir.func<(!s32i) -> !s32i>> -> !cir.ptr<!cir.func<(...) -> !s32i>>

// LLVM-LABEL: define{{.*}} ptr @address
// LLVM-DAG:     @two
// LLVM-DAG:     @one
