// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=OGCG

long difference(int n, int (*a)[n], int (*b)[n]) { return a - b; }

// CIR-LABEL: cir.func{{.*}} @difference(
// CIR:         %[[N:.*]] = cir.cast integral %{{.*}} : !s32i -> !u64i
// CIR:         %[[ELEMENTS:.*]] = cir.ptr_diff %{{.*}}, %{{.*}} : !cir.ptr<!s32i> -> !s64i
// CIR:         %[[COUNT:.*]] = cir.cast integral %[[N]] : !u64i -> !s64i
// CIR:         cir.div %[[ELEMENTS]], %[[COUNT]] : !s64i

// CIR divides by the size of the element and by their number one after the
// other, while classic CodeGen divides by the product.
// LLVM-LABEL: define{{.*}} i64 @difference(
// LLVM:         %[[N:.*]] = sext i32 %{{.*}} to i64
// LLVM:         %[[BYTES:.*]] = sub i64 %{{.*}}, %{{.*}}
// LLVM:         %[[ELEMENTS:.*]] = sdiv exact i64 %[[BYTES]], 4
// LLVM:         sdiv i64 %[[ELEMENTS]], %[[N]]

// OGCG-LABEL: define{{.*}} i64 @difference(
// OGCG:         %[[N:.*]] = zext i32 %{{.*}} to i64
// OGCG:         %[[BYTES:.*]] = sub i64 %{{.*}}, %{{.*}}
// OGCG:         %[[SIZE:.*]] = mul nuw i64 4, %[[N]]
// OGCG:         sdiv exact i64 %[[BYTES]], %[[SIZE]]

long difference_2d(int m, int n, int (*a)[m][3][n], int (*b)[m][3][n]) {
  return a - b;
}

// CIR-LABEL: cir.func{{.*}} @difference_2d(
// CIR:         %[[ELEMENTS:.*]] = cir.ptr_diff %{{.*}}, %{{.*}} : !cir.ptr<!s32i> -> !s64i
// CIR:         %[[ROWS:.*]] = cir.mul nuw %{{.*}}, %{{.*}} : !u64i
// CIR:         %[[TOTAL:.*]] = cir.mul nuw %[[ROWS]], %{{.*}} : !u64i
// CIR:         %[[COUNT:.*]] = cir.cast integral %[[TOTAL]] : !u64i -> !s64i
// CIR:         cir.div %[[ELEMENTS]], %[[COUNT]] : !s64i

// LLVM-LABEL: define{{.*}} i64 @difference_2d(
// LLVM:         %[[BYTES:.*]] = sub i64 %{{.*}}, %{{.*}}
// LLVM:         %[[ELEMENTS:.*]] = sdiv exact i64 %[[BYTES]], 4
// LLVM:         %[[ROWS:.*]] = mul nuw i64 %{{.*}}, 3
// LLVM:         %[[COUNT:.*]] = mul nuw i64 %[[ROWS]], %{{.*}}
// LLVM:         sdiv i64 %[[ELEMENTS]], %[[COUNT]]

// OGCG-LABEL: define{{.*}} i64 @difference_2d(
// OGCG:         %[[BYTES:.*]] = sub i64 %{{.*}}, %{{.*}}
// OGCG:         %[[ROWS:.*]] = mul nuw i64 %{{.*}}, 3
// OGCG:         %[[COUNT:.*]] = mul nuw i64 %[[ROWS]], %{{.*}}
// OGCG:         %[[SIZE:.*]] = mul nuw i64 4, %[[COUNT]]
// OGCG:         sdiv exact i64 %[[BYTES]], %[[SIZE]]
