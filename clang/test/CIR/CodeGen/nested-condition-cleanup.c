// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

// A conditional in an arm of the conditional that is a condition itself doesn't
// open a cleanup scope in that arm.

struct S { int x; long long y; };

int nested_conditional(int a, int b, int c, struct S s, struct S t) {
  return ((a ? b : (b ? a : c)) ? s : t).x;
}
// CIR-LABEL: cir.func{{.*}} @nested_conditional(
// CIR-NOT:     cir.cleanup.scope
// CIR:         %[[COND:.*]] = cir.ternary(%{{.*}}, true {
// CIR-NOT:     cir.cleanup.scope
// CIR:         }, false {
// CIR-NOT:     cir.cleanup.scope
// CIR:           %[[INNER:.*]] = cir.ternary(%{{.*}}, true {
// CIR-NOT:     cir.cleanup.scope
// CIR:           cir.yield %[[INNER]] : !s32i
// CIR-NOT:     cir.cleanup.scope
// CIR:         cir.cast int_to_bool %[[COND]] : !s32i -> !cir.bool

// LLVM-LABEL: define{{.*}} i32 @nested_conditional(
// LLVM:         br i1 %{{.*}}, label
// LLVM:         br i1 %{{.*}}, label
// LLVM:         call void @llvm.memcpy.p0.p0.i64({{.*}}, i64 16, i1 false)
// LLVM:         call void @llvm.memcpy.p0.p0.i64({{.*}}, i64 16, i1 false)
// LLVM:         ret i32

int nested_logical_or(int a, int b, int c, struct S s, struct S t) {
  return ((a ? b : (b || c)) ? s : t).x;
}
// CIR-LABEL: cir.func{{.*}} @nested_logical_or(
// CIR-NOT:     cir.cleanup.scope
// CIR:         %[[COND:.*]] = cir.ternary(%{{.*}}, true {
// CIR-NOT:     cir.cleanup.scope
// CIR:         }, false {
// CIR-NOT:     cir.cleanup.scope
// CIR:           cir.ternary(%{{.*}}, true {
// CIR-NOT:     cir.cleanup.scope
// CIR:         cir.cast int_to_bool %[[COND]] : !s32i -> !cir.bool

// LLVM-LABEL: define{{.*}} i32 @nested_logical_or(
// LLVM:         br i1 %{{.*}}, label
// LLVM:         br i1 %{{.*}}, label
// LLVM:         call void @llvm.memcpy.p0.p0.i64({{.*}}, i64 16, i1 false)
// LLVM:         call void @llvm.memcpy.p0.p0.i64({{.*}}, i64 16, i1 false)
// LLVM:         ret i32
