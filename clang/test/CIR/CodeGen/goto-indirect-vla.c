// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

// An indirect goto out of the scope of a variable-length array doesn't restore
// the stack.

int f(int n) {
  static void *targets[] = {&&again, &&done};
  int sum = 0;
again: {
  int a[n + 1];
  a[n] = n;
  sum += a[n];
  if (n-- > 0)
    goto *targets[n & 1];
}
done:
  return sum;
}
// CIR-LABEL: cir.func{{.*}} @f(
// CIR:         cir.label "again"
// CIR:         cir.cleanup.scope {
// CIR:           cir.indirect_goto %{{.*}} : !cir.ptr<!void>
// CIR:         } cleanup normal {
// CIR:           cir.stackrestore
// CIR:         cir.label "done"

// LLVM-LABEL: define{{.*}} i32 @f(
// LLVM:         call ptr @llvm.stacksave.p0()
// LLVM:         br i1 %{{.*}}, label %[[GOTO:.*]], label %{{.*}}
// LLVM:       [[GOTO]]:
// LLVM-NOT:     call void @llvm.stackrestore
// LLVM:         br label %[[INDIRECT_GOTO:.*]]
// LLVM:         call void @llvm.stackrestore.p0(
// LLVM:         ret i32
// LLVM:       [[INDIRECT_GOTO]]:
// LLVM:         indirectbr ptr %{{.*}}, [label %{{.*}}, label %{{.*}}]
