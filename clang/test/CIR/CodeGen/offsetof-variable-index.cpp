// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -Wno-invalid-offsetof -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -Wno-invalid-offsetof -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -Wno-invalid-offsetof -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

struct Inner { char c; short values[4]; };
struct Outer { int first; Inner inner[3]; };

unsigned long nested(int i, unsigned j) {
  return __builtin_offsetof(Outer, inner[i].values[j]);
}
// CIR-LABEL: cir.func{{.*}} @_Z6nestedij(
// CIR:         %[[INNER:.*]] = cir.const #cir.int<4> : !u64i
// CIR:         %[[I:.*]] = cir.cast integral %{{.*}} : !s32i -> !u64i
// CIR:         %[[INNER_SIZE:.*]] = cir.const #cir.int<10> : !u64i
// CIR:         %[[I_OFFSET:.*]] = cir.mul %[[I]], %[[INNER_SIZE]] : !u64i
// CIR:         %[[ELEMENT:.*]] = cir.add %[[INNER]], %[[I_OFFSET]] : !u64i
// CIR:         %[[TWO:.*]] = cir.const #cir.int<2> : !u64i
// CIR:         %[[VALUES:.*]] = cir.add %[[ELEMENT]], %[[TWO]] : !u64i
// CIR:         %[[J:.*]] = cir.cast integral %{{.*}} : !u32i -> !u64i
// CIR:         %[[SHORT_SIZE:.*]] = cir.const #cir.int<2> : !u64i
// CIR:         %[[J_OFFSET:.*]] = cir.mul %[[J]], %[[SHORT_SIZE]] : !u64i
// CIR:         cir.add %[[VALUES]], %[[J_OFFSET]] : !u64i

// LLVM-LABEL: define{{.*}} i64 @_Z6nestedij(
// LLVM:         %[[I:.*]] = sext i32 %{{.*}} to i64
// LLVM:         %[[I_OFFSET:.*]] = mul i64 %[[I]], 10
// LLVM:         %[[ELEMENT:.*]] = add i64 4, %[[I_OFFSET]]
// LLVM:         %[[VALUES:.*]] = add i64 %[[ELEMENT]], 2
// LLVM:         %[[J:.*]] = zext i32 %{{.*}} to i64
// LLVM:         %[[J_OFFSET:.*]] = mul i64 %[[J]], 2
// LLVM:         add i64 %[[VALUES]], %[[J_OFFSET]]

struct First { int first; };
struct Second { char c; int values[2]; };
struct Derived : First, Second {};

unsigned long base(bool b) { return __builtin_offsetof(Derived, values[b]); }
// CIR-LABEL: cir.func{{.*}} @_Z4baseb(
// CIR:         %[[B:.*]] = cir.cast bool_to_int %{{.*}} : !cir.bool -> !u64i
// CIR:         %[[SIZE:.*]] = cir.const #cir.int<4> : !u64i
// CIR:         %[[OFFSET:.*]] = cir.mul %[[B]], %[[SIZE]] : !u64i
// CIR:         cir.add %{{.*}}, %[[OFFSET]] : !u64i

// LLVM-LABEL: define{{.*}} i64 @_Z4baseb(
// LLVM:         %[[B:.*]] = zext i1 %{{.*}} to i64
// LLVM:         %[[OFFSET:.*]] = mul i64 %[[B]], 4
// LLVM:         add i64 8, %[[OFFSET]]
