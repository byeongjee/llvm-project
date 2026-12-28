// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

// The atomic type is larger than its value type, so its initializer needs tail
// padding.

typedef struct {
  char b[3];
} T;

struct W {
  _Atomic(T) v;
  int x;
};

// CIR-DAG: ![[T:.*]] = !cir.struct<"T" {data !cir.array<!s8i x 3>}>
// CIR-DAG: ![[ATOMIC_T:.*]] = !cir.struct<{data ![[T]], pad !cir.array<!s8i x 1>}>
// CIR-DAG: ![[W:.*]] = !cir.struct<"W" {data ![[ATOMIC_T]], data !s32i}>

_Atomic(T) scalar = (T){{1, 2, 3}};

// CIR-DAG:  cir.global external @scalar = #cir.const_record<{#cir.const_record<{#cir.const_array<[#cir.int<1> : !s8i, #cir.int<2> : !s8i, #cir.int<3> : !s8i]> : !cir.array<!s8i x 3>}> : ![[T]], #cir.zero : !cir.array<!s8i x 1>}> : ![[ATOMIC_T]] align(4)
// LLVM-DAG: @scalar = global { %struct.T, [1 x i8] } { %struct.T { [3 x i8] c"\01\02\03" }, [1 x i8] zeroinitializer }, align 4

_Atomic(T) zero = (T){{0}};

// CIR-DAG:  cir.global external @zero = #cir.zero : ![[ATOMIC_T]] align(4)
// LLVM-DAG: @zero = global { %struct.T, [1 x i8] } zeroinitializer, align 4

struct W member = {(T){{1, 2, 3}}, 4};

// CIR-DAG:  cir.global external @member = #cir.const_record<{#cir.const_record<{#cir.const_record<{{{.*}}}> : ![[T]], #cir.zero : !cir.array<!s8i x 1>}> : ![[ATOMIC_T]], #cir.int<4> : !s32i}> : ![[W]] align(4)
// LLVM-DAG: @member = global %struct.W { { %struct.T, [1 x i8] } { %struct.T { [3 x i8] c"\01\02\03" }, [1 x i8] zeroinitializer }, i32 4 }, align 4

// The elements without an initializer are padded too.
_Atomic(T) array[3] = {(T){{1, 2, 3}}};

// CIR-DAG:  cir.global external @array = #cir.const_array<[#cir.const_record<{#cir.const_record<{{{.*}}}> : ![[T]], #cir.zero : !cir.array<!s8i x 1>}> : ![[ATOMIC_T]]], trailing_zeros> : !cir.array<![[ATOMIC_T]] x 3> align(4)
// LLVM-DAG: @array = global [3 x { %struct.T, [1 x i8] }] [{ %struct.T, [1 x i8] } { %struct.T { [3 x i8] c"\01\02\03" }, [1 x i8] zeroinitializer }, { %struct.T, [1 x i8] } zeroinitializer, { %struct.T, [1 x i8] } zeroinitializer], align 4

void use(struct W *);

void local(void) {
  struct W w = {(T){{5, 6, 7}}, 8};
  use(&w);
}

// CIR-DAG:  cir.global "private" constant cir_private unnamed_addr @__const.local.w = #cir.const_record<{#cir.const_record<{#cir.const_record<{{{.*}}}> : ![[T]], #cir.zero : !cir.array<!s8i x 1>}> : ![[ATOMIC_T]], #cir.int<8> : !s32i}> : ![[W]] align(4)
// LLVM-DAG: @__const.local.w = private unnamed_addr constant %struct.W { { %struct.T, [1 x i8] } { %struct.T { [3 x i8] c"\05\06\07" }, [1 x i8] zeroinitializer }, i32 8 }, align 4

// CIR-LABEL: cir.func{{.*}} @local
// CIR:         %[[VAR:.*]] = cir.alloca "w" {{.*}} : !cir.ptr<![[W]]>
// CIR:         %[[INIT:.*]] = cir.get_global @__const.local.w : !cir.ptr<![[W]]>
// CIR:         cir.copy %[[INIT]] to %[[VAR]] : !cir.ptr<![[W]]>

// LLVM-LABEL: define {{.*}}void @local(
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.*}}, ptr align 4 @__const.local.w, i64 8, i1 false)
