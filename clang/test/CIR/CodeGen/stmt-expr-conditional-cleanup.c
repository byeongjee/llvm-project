// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

// A conditional in a statement expression doesn't open a cleanup scope for the
// full-expression around the statement expression.

struct S { int x, y; };

int statement_expr_second(int a, int b, struct S s, struct S t) {
  return (a ? s : t).x + ({ int c = a ? b : 3; c; });
}
// CIR-LABEL: cir.func{{.*}} @statement_expr_second(
// CIR:         cir.scope {
// CIR:           %[[INIT:.*]] = cir.ternary
// CIR:           cir.store align(4) %[[INIT]], %[[C:.*]] : !s32i, !cir.ptr<!s32i>
// CIR-NEXT:      %[[VALUE:.*]] = cir.load align(4) %[[C]] : !cir.ptr<!s32i>, !s32i
// CIR-NEXT:      cir.store align(4) %[[VALUE]], %[[TMP:.*]] : !s32i, !cir.ptr<!s32i>
// CIR-NEXT:    }
// CIR-NEXT:    %[[Y:.*]] = cir.load align(4) %[[TMP]]
// CIR-NEXT:    cir.add nsw %{{.*}}, %[[Y]] : !s32i

// LLVM-LABEL: define{{.*}} i32 @statement_expr_second(
// LLVM:         br i1 %{{.*}}, label
// LLVM:         %[[X:.*]] = load i32, ptr %{{.*}}
// LLVM:         br i1 %{{.*}}, label
// LLVM:         %[[INIT:.*]] = phi i32
// LLVM:         store i32 %[[INIT]], ptr %[[C:.*]], align 4
// LLVM:         %[[VALUE:.*]] = load i32, ptr %[[C]], align 4
// LLVM:         store i32 %[[VALUE]], ptr %[[TMP:.*]], align 4
// LLVM:         %[[Y:.*]] = load i32, ptr %[[TMP]], align 4
// LLVM:         add nsw i32 %[[X]], %[[Y]]

int statement_expr_first(int a, int b) {
  return ({ int c = a > 9 ? 7 : b; c; }) + (a ? 1 : ((int[]){1, 2})[b]);
}
// CIR-LABEL: cir.func{{.*}} @statement_expr_first(
// CIR:         cir.scope {
// CIR:           %[[INIT:.*]] = cir.ternary
// CIR:           cir.store align(4) %[[INIT]], %[[C:.*]] : !s32i, !cir.ptr<!s32i>
// CIR-NEXT:      %[[VALUE:.*]] = cir.load align(4) %[[C]] : !cir.ptr<!s32i>, !s32i
// CIR-NEXT:      cir.store align(4) %[[VALUE]], %[[TMP:.*]] : !s32i, !cir.ptr<!s32i>
// CIR-NEXT:    }
// CIR-NEXT:    %[[X:.*]] = cir.load align(4) %[[TMP]]
// CIR:         %[[Y:.*]] = cir.ternary
// CIR:         cir.add nsw %[[X]], %[[Y]] : !s32i

// LLVM-LABEL: define{{.*}} i32 @statement_expr_first(
// LLVM:         %[[INIT:.*]] = phi i32
// LLVM:         store i32 %[[INIT]], ptr %[[C:.*]], align 4
// LLVM:         %[[VALUE:.*]] = load i32, ptr %[[C]], align 4
// LLVM:         store i32 %[[VALUE]], ptr %[[TMP:.*]], align 4
// LLVM:         %[[X:.*]] = load i32, ptr %[[TMP]], align 4
// LLVM:         br i1 %{{.*}}, label
// LLVM:         %[[Y:.*]] = phi i32
// LLVM:         add nsw i32 %[[X]], %[[Y]]
