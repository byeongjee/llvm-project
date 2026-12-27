// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

typedef short v8hi __attribute__((vector_size(16)));
typedef long long v2di __attribute__((vector_size(16)));

v8hi narrow(v8hi v, int n) { return v >> n; }
// CIR-LABEL: cir.func{{.*}} @narrow
// CIR:         %[[SPLAT:.*]] = cir.vec.splat %{{.*}} : !s32i, !cir.vector<8 x !s32i>
// CIR:         %[[COUNT:.*]] = cir.cast integral %[[SPLAT]] : !cir.vector<8 x !s32i> -> !cir.vector<8 x !s16i>
// CIR:         cir.shift(right, %{{.*}} : !cir.vector<8 x !s16i>, %[[COUNT]] : !cir.vector<8 x !s16i>)

// LLVM-LABEL: define{{.*}} <8 x i16> @narrow(
// LLVM:         %[[COUNT:.*]] = trunc <8 x i32> %{{.*}} to <8 x i16>
// LLVM:         ashr <8 x i16> %{{.*}}, %[[COUNT]]

// The signed count is zero-extended.
void wide(v2di *v, int n) { *v <<= n; }
// CIR-LABEL: cir.func{{.*}} @wide
// CIR:         %[[SPLAT:.*]] = cir.vec.splat %{{.*}} : !s32i, !cir.vector<2 x !s32i>
// CIR:         %[[UNSIGNED:.*]] = cir.cast integral %[[SPLAT]] : !cir.vector<2 x !s32i> -> !cir.vector<2 x !u32i>
// CIR:         %[[COUNT:.*]] = cir.cast integral %[[UNSIGNED]] : !cir.vector<2 x !u32i> -> !cir.vector<2 x !s64i>
// CIR:         cir.shift(left, %{{.*}} : !cir.vector<2 x !s64i>, %[[COUNT]] : !cir.vector<2 x !s64i>)

// LLVM-LABEL: define{{.*}} void @wide(
// LLVM:         %[[COUNT:.*]] = zext <2 x i32> %{{.*}} to <2 x i64>
// LLVM:         shl <2 x i64> %{{.*}}, %[[COUNT]]
