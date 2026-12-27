// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=OGCG --input-file=%t.ll %s

struct Empty {};
struct S { int a : 20; struct Empty e; };
struct S s = {5};

// Classic CodeGen has no member for the empty field, so its access unit covers
// the byte that the field shares with the tail padding.

// CIR-DAG:  !rec_S = !cir.struct<"S" {bitfield !cir.bitfield<!cir.array<!u8i x 3>, [#cir.bitfield_decl<!s32i, 20>]>, empty !rec_Empty, pad !u8i}>
// LLVM-DAG: %struct.S = type { [3 x i8], %struct.Empty, i8 }

int load(struct S *p) { return p->a; }
// CIR-LABEL: cir.func{{.*}} @load
// CIR:         cir.get_bitfield align(4) (#bfi_a, %{{.*}} : !cir.ptr<!cir.array<!u8i x 3>>) -> !s32i

// LLVM-LABEL: define{{.*}} i32 @load(
// LLVM:         %[[UNIT:.*]] = load i24, ptr %{{.*}}, align 4
// LLVM:         %[[SHL:.*]] = shl i24 %[[UNIT]], 4
// LLVM:         %[[ASHR:.*]] = ashr i24 %[[SHL]], 4
// LLVM:         sext i24 %[[ASHR]] to i32

// OGCG-LABEL: define{{.*}} i32 @load(
// OGCG:         %[[UNIT:.*]] = load i32, ptr %{{.*}}, align 4
// OGCG:         %[[SHL:.*]] = shl i32 %[[UNIT]], 12
// OGCG:         ashr i32 %[[SHL]], 12

void *address(struct S *p) { return &p->e; }
// CIR-LABEL: cir.func{{.*}} @address
// CIR:         %[[OFFSET:.*]] = cir.const #cir.int<3> : !u64i
// CIR:         cir.ptr_stride inbounds %{{.*}}, %[[OFFSET]] : (!cir.ptr<!u8i>, !u64i) -> !cir.ptr<!u8i>

// LLVM-LABEL: define{{.*}} ptr @address(
// LLVM:         getelementptr inbounds{{.*}} i8, ptr %{{.*}}, i64 3

// OGCG-LABEL: define{{.*}} ptr @address(
// OGCG:         getelementptr inbounds{{.*}} i8, ptr %{{.*}}, i64 3
