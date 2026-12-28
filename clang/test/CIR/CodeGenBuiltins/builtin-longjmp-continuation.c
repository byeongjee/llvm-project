// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefixes=LLVM,CIR-LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=LLVM,OGCG

void use(void *);

// The statements after the call are dead, but they still need a block. Classic
// codegen erases it once the function is done.
void dead_code(void **buf) {
  __builtin_longjmp(buf, 1);
  use(0);
}

// CIR-LABEL: cir.func{{.*}} @dead_code
// CIR:         cir.eh.longjmp
// CIR-NEXT:    cir.unreachable
// CIR-NEXT:  ^bb1:
// CIR:         cir.call @use(

// LLVM-LABEL: define {{.*}}void @dead_code(
// LLVM:         call void @llvm.eh.sjlj.longjmp(
// LLVM-NEXT:    unreachable
// CIR-LLVM:     call void @use(
// OGCG-NEXT:  }

int in_expression(void **buf, int c) {
  return c ? (__builtin_longjmp(buf, 1), 1) : 2;
}

// CIR-LABEL: cir.func{{.*}} @in_expression
// CIR:         cir.ternary(%{{.*}}, true {
// CIR:           cir.eh.longjmp
// CIR-NEXT:      cir.unreachable
// CIR-NEXT:    ^bb1:
// CIR-NEXT:      %[[ONE:.*]] = cir.const #cir.int<1> : !s32i
// CIR-NEXT:      cir.yield %[[ONE]] : !s32i
// CIR:         }, false {

// LLVM-LABEL: define {{.*}}i32 @in_expression(
// LLVM:         call void @llvm.eh.sjlj.longjmp(
// LLVM-NEXT:    unreachable
// LLVM:         phi i32 [ 1, %{{.*}} ], [ 2, %{{.*}} ]

// The call ends the scope of a variable that has a cleanup.
void in_cleanup_scope(void **buf) {
  int a[4];
  use(a);
  __builtin_longjmp(buf, 1);
}

// CIR-LABEL: cir.func{{.*}} @in_cleanup_scope
// CIR:         cir.lifetime.start %[[A:.*]] :
// CIR:         cir.cleanup.scope {
// CIR:           cir.call @use(
// CIR:           cir.eh.longjmp
// CIR-NEXT:      cir.unreachable
// CIR-NEXT:    ^bb1:
// CIR-NEXT:      cir.yield
// CIR-NEXT:    } cleanup normal {
// CIR-NEXT:      cir.lifetime.end %[[A]] :

// LLVM-LABEL: define {{.*}}void @in_cleanup_scope(
// LLVM:         call void @llvm.lifetime.start.p0(
// LLVM:         call void @use(
// LLVM:         call void @llvm.eh.sjlj.longjmp(
// LLVM-NEXT:    unreachable
