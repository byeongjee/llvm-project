// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

// Loading the pointer is atomic. The access through it is not.

struct S {
  int a, x;
};

int *_Atomic p;
struct S *_Atomic s;

int load(void) { return *p; }

// CIR-LABEL: cir.func{{.*}} @load
// CIR:         %[[P:.*]] = cir.get_global @p : !cir.ptr<!cir.ptr<!s32i>>
// CIR:         %[[PTR:.*]] = cir.load deref align(8) atomic(seq_cst) %[[P]] : !cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>
// CIR:         cir.load align(4) %[[PTR]] : !cir.ptr<!s32i>, !s32i

// LLVM-LABEL: define {{.*}}i32 @load(
// LLVM:         %[[PTR:.*]] = load atomic ptr, ptr @p seq_cst, align 8
// LLVM:         load i32, ptr %[[PTR]], align 4

void store(void) { *p = 1; }

// CIR-LABEL: cir.func{{.*}} @store
// CIR:         %[[ONE:.*]] = cir.const #cir.int<1> : !s32i
// CIR:         %[[P:.*]] = cir.get_global @p : !cir.ptr<!cir.ptr<!s32i>>
// CIR:         %[[PTR:.*]] = cir.load deref align(8) atomic(seq_cst) %[[P]] : !cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>
// CIR:         cir.store align(4) %[[ONE]], %[[PTR]] : !s32i, !cir.ptr<!s32i>

// LLVM-LABEL: define {{.*}}void @store(
// LLVM:         %[[PTR:.*]] = load atomic ptr, ptr @p seq_cst, align 8
// LLVM:         store i32 1, ptr %[[PTR]], align 4

int subscript(void) { return p[1]; }

// CIR-LABEL: cir.func{{.*}} @subscript
// CIR:         %[[PTR:.*]] = cir.load align(8) atomic(seq_cst) %{{.*}} : !cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>
// CIR:         %[[ONE:.*]] = cir.const #cir.int<1> : !s64i
// CIR:         %[[ELT:.*]] = cir.ptr_stride inbounds %[[PTR]], %[[ONE]] : (!cir.ptr<!s32i>, !s64i) -> !cir.ptr<!s32i>
// CIR:         cir.load align(4) %[[ELT]] : !cir.ptr<!s32i>, !s32i

// LLVM-LABEL: define {{.*}}i32 @subscript(
// LLVM:         %[[PTR:.*]] = load atomic ptr, ptr @p seq_cst, align 8
// LLVM:         %[[ELT:.*]] = getelementptr inbounds i8, ptr %[[PTR]], i64 4
// LLVM:         load i32, ptr %[[ELT]], align 4

int member(void) { return s->x; }

// CIR-LABEL: cir.func{{.*}} @member
// CIR:         %[[PTR:.*]] = cir.load align(8) atomic(seq_cst) %{{.*}} : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:         %[[X:.*]] = cir.get_member %[[PTR]][1] {name = "x"} : !cir.ptr<!rec_S> -> !cir.ptr<!s32i>
// CIR:         cir.load align(4) %[[X]] : !cir.ptr<!s32i>, !s32i

// LLVM-LABEL: define {{.*}}i32 @member(
// LLVM:         %[[PTR:.*]] = load atomic ptr, ptr @s seq_cst, align 8
// LLVM:         %[[X:.*]] = getelementptr inbounds nuw i8, ptr %[[PTR]], i64 4
// LLVM:         load i32, ptr %[[X]], align 4
