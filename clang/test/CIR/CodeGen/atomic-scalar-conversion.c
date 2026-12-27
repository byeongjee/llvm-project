// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefixes=LLVM,CIR-LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefixes=LLVM,OGCG

// Scalars that atomic instructions cannot access in their own type are accessed
// as an integer of the same size.

typedef int int2 __attribute__((vector_size(8)));

void store_bool(_Atomic(_Bool) *p, int x) { *p = x; }

// CIR-LABEL: cir.func{{.*}} @store_bool
// CIR:         %[[NEW:.*]] = cir.cast int_to_bool %{{.*}} : !s32i -> !cir.bool
// CIR:         %[[INT:.*]] = cir.cast bool_to_int %[[NEW]] : !cir.bool -> !u8i
// CIR:         cir.store {{.*}}atomic(seq_cst) %[[INT]], %{{.*}} : !u8i, !cir.ptr<!u8i>

// LLVM-LABEL: define {{.*}}void @store_bool(
// LLVM:         %[[NEW:.*]] = icmp ne i32 %{{.*}}, 0
// LLVM:         %[[INT:.*]] = zext i1 %[[NEW]] to i8
// LLVM:         store atomic i8 %[[INT]], ptr %{{.*}} seq_cst, align 1

_Bool load_bool(_Atomic(_Bool) *p) { return *p; }

// CIR-LABEL: cir.func{{.*}} @load_bool
// CIR:         %[[INT:.*]] = cir.load {{.*}}atomic(seq_cst) %{{.*}} : !cir.ptr<!u8i>, !u8i
// CIR:         cir.cast int_to_bool %[[INT]] : !u8i -> !cir.bool

// LLVM-LABEL: define {{.*}}i1 @load_bool(
// LLVM:         %[[INT:.*]] = load atomic i8, ptr %{{.*}} seq_cst, align 1
// CIR-LLVM:     icmp ne i8 %[[INT]], 0
// OGCG:         {{icmp ne|trunc}} i8 %[[INT]]

void store_vector(_Atomic(int2) *p, int2 *v) { *p = *v; }

// CIR-LABEL: cir.func{{.*}} @store_vector
// CIR:         %[[INT:.*]] = cir.cast bitcast %{{.*}} : !cir.vector<2 x !s32i> -> !u64i
// CIR:         cir.store {{.*}}atomic(seq_cst) %[[INT]], %{{.*}} : !u64i, !cir.ptr<!u64i>

// LLVM-LABEL: define {{.*}}void @store_vector(
// LLVM:         %[[INT:.*]] = bitcast <2 x i32> %{{.*}} to i64
// LLVM:         store atomic i64 %[[INT]], ptr %{{.*}} seq_cst, align 8

void load_vector(_Atomic(int2) *p, int2 *v) { *v = *p; }

// CIR-LABEL: cir.func{{.*}} @load_vector
// CIR:         %[[INT:.*]] = cir.load {{.*}}atomic(seq_cst) %{{.*}} : !cir.ptr<!u64i>, !u64i
// CIR:         cir.cast bitcast %[[INT]] : !u64i -> !cir.vector<2 x !s32i>

// LLVM-LABEL: define {{.*}}void @load_vector(
// LLVM:         %[[INT:.*]] = load atomic i64, ptr %{{.*}} seq_cst, align 8
// LLVM:         bitcast i64 %[[INT]] to <2 x i32>

// An x86_fp80 is narrower than its storage, so it goes through a temporary
// whose padding is zeroed.
void store_fp80(_Atomic(long double) *p, long double v) { *p = v; }

// CIR-LABEL: cir.func{{.*}} @store_fp80
// CIR:         %[[TEMP:.*]] = cir.alloca "atomic-temp" {{.*}} : !cir.ptr<!cir.long_double<!cir.f80>>
// CIR:         cir.libc.memset
// CIR:         cir.store {{.*}}%{{.*}}, %[[TEMP]] : !cir.long_double<!cir.f80>, !cir.ptr<!cir.long_double<!cir.f80>>
// CIR:         %[[TEMP_INT:.*]] = cir.cast bitcast %[[TEMP]] : !cir.ptr<!cir.long_double<!cir.f80>> -> !cir.ptr<!u128i>
// CIR:         %[[INT:.*]] = cir.load {{.*}}%[[TEMP_INT]] : !cir.ptr<!u128i>, !u128i
// CIR:         cir.store {{.*}}atomic(seq_cst) %[[INT]], %{{.*}} : !u128i, !cir.ptr<!u128i>

// LLVM-LABEL: define {{.*}}void @store_fp80(
// LLVM:         call void @llvm.memset.p0.i64(ptr align 16 %[[TEMP:.*]], i8 0, i64 16, i1 false)
// LLVM:         store x86_fp80 %{{.*}}, ptr %[[TEMP]], align 16
// LLVM:         %[[INT:.*]] = load i128, ptr %[[TEMP]], align 16
// LLVM:         store atomic i128 %[[INT]], ptr %{{.*}} seq_cst, align 16

long double load_fp80(_Atomic(long double) *p) { return *p; }

// CIR-LABEL: cir.func{{.*}} @load_fp80
// CIR:         %[[TEMP:.*]] = cir.alloca "atomic-temp" {{.*}} : !cir.ptr<!cir.long_double<!cir.f80>>
// CIR:         %[[INT:.*]] = cir.load {{.*}}atomic(seq_cst) %{{.*}} : !cir.ptr<!u128i>, !u128i
// CIR:         %[[TEMP_INT:.*]] = cir.cast bitcast %[[TEMP]] : !cir.ptr<!cir.long_double<!cir.f80>> -> !cir.ptr<!u128i>
// CIR:         cir.store {{.*}}%[[INT]], %[[TEMP_INT]] : !u128i, !cir.ptr<!u128i>
// CIR:         cir.load {{.*}}%[[TEMP]] : !cir.ptr<!cir.long_double<!cir.f80>>, !cir.long_double<!cir.f80>

// LLVM-LABEL: define {{.*}}x86_fp80 @load_fp80(
// LLVM:         %[[INT:.*]] = load atomic i128, ptr %{{.*}} seq_cst, align 16
// LLVM:         store i128 %[[INT]], ptr %[[TEMP:.*]], align 16
// LLVM:         load x86_fp80, ptr %[[TEMP]], align 16
