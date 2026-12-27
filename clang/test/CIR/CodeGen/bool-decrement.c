// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=OGCG --input-file=%t.ll %s

_Bool postfix(_Bool b) { return b--; }

// CIR-LABEL: cir.func{{.*}} @postfix
// CIR:         %[[RET:.*]] = cir.alloca "" {{.*}}return_slot
// CIR:         %[[OLD:.*]] = cir.load{{.*}} : !cir.ptr<!cir.bool>, !cir.bool
// CIR:         %[[NEW:.*]] = cir.not %[[OLD]] : !cir.bool
// CIR:         cir.store{{.*}} %[[NEW]], %{{.*}} : !cir.bool, !cir.ptr<!cir.bool>
// CIR:         cir.store{{.*}} %[[OLD]], %[[RET]] : !cir.bool, !cir.ptr<!cir.bool>

// LLVM-LABEL: define{{.*}} i1 @postfix
// LLVM:         %[[NEW:.*]] = xor i1 %{{.*}}, true
// LLVM:         %[[NEW_MEM:.*]] = zext i1 %[[NEW]] to i8
// LLVM:         store i8 %[[NEW_MEM]], ptr %{{.*}}, align 1

// Adding true to an i1 is the same operation as a xor with true.
// OGCG-LABEL: define{{.*}} i1 @postfix
// OGCG:         %[[NEW:.*]] = add i1 %[[OLD:.*]], true
// OGCG:         %[[NEW_MEM:.*]] = zext i1 %[[NEW]] to i8
// OGCG:         store i8 %[[NEW_MEM]], ptr %{{.*}}, align 1
// OGCG:         ret i1 %[[OLD]]

_Bool prefix(_Bool b) { return --b; }

// CIR-LABEL: cir.func{{.*}} @prefix
// CIR:         %[[RET:.*]] = cir.alloca "" {{.*}}return_slot
// CIR:         %[[OLD:.*]] = cir.load{{.*}} : !cir.ptr<!cir.bool>, !cir.bool
// CIR:         %[[NEW:.*]] = cir.not %[[OLD]] : !cir.bool
// CIR:         cir.store{{.*}} %[[NEW]], %{{.*}} : !cir.bool, !cir.ptr<!cir.bool>
// CIR:         cir.store{{.*}} %[[NEW]], %[[RET]] : !cir.bool, !cir.ptr<!cir.bool>

// LLVM-LABEL: define{{.*}} i1 @prefix
// LLVM:         %{{.*}} = xor i1 %{{.*}}, true

// OGCG-LABEL: define{{.*}} i1 @prefix
// OGCG:         %[[NEW:.*]] = add i1 %{{.*}}, true
// OGCG:         ret i1 %[[NEW]]
