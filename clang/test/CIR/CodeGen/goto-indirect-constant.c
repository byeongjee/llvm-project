// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

// The destination of the goto is known, so the cleanup of the scope it leaves
// runs before the jump.

int f(int n) {
again: {
  int a[n + 1];
  a[n] = n;
  if (--n > 0)
    goto *&&again;
}
  return n;
}
// CIR-LABEL: cir.func{{.*}} @f(
// CIR-NOT:     cir.block_address
// CIR-NOT:     cir.indirect_goto
// CIR:         cir.label "again"
// CIR:         cir.cleanup.scope {
// CIR-NOT:     cir.block_address
// CIR-NOT:     cir.indirect_goto
// CIR:           cir.goto "again"
// CIR:         } cleanup normal {
// CIR:           cir.stackrestore

// LLVM-LABEL: define{{.*}} i32 @f(
// LLVM:         br label %[[AGAIN:.*]]
// LLVM:       [[AGAIN]]:
// LLVM:         call ptr @llvm.stacksave.p0()
// LLVM-NOT:     indirectbr
// LLVM:         call void @llvm.stackrestore.p0(
// LLVM:         switch i32
// LLVM:         label %[[AGAIN]]{{$}}
// LLVM-NOT:     indirectbr
