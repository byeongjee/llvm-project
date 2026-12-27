// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// RUN: %clang_cc1 -triple wasm32-unknown-wasi -fclangir -emit-llvm %s -o %t-wasm-cir.ll
// RUN: FileCheck --input-file=%t-wasm-cir.ll %s -check-prefix=WASM
// RUN: %clang_cc1 -triple wasm32-unknown-wasi -emit-llvm %s -o %t-wasm.ll
// RUN: FileCheck --input-file=%t-wasm.ll %s -check-prefix=WASM

// Atomic objects that are too large for the atomic instructions of the target
// are accessed through library functions.

struct Big { int a[8]; };
struct Padded { char a[9]; };

void load_struct(_Atomic(struct Big) *p, struct Big *s) { *s = *p; }

// CIR-LABEL: cir.func{{.*}} @load_struct
// CIR:         %[[S:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!rec_Big>>, !cir.ptr<!rec_Big>
// CIR:         %[[P:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!rec_Big>>, !cir.ptr<!rec_Big>
// CIR:         %[[SIZE:.*]] = cir.const #cir.int<32> : !u64i
// CIR:         %[[P_VOID:.*]] = cir.cast bitcast %[[P]] : !cir.ptr<!rec_Big> -> !cir.ptr<!void>
// CIR:         %[[S_VOID:.*]] = cir.cast bitcast %[[S]] : !cir.ptr<!rec_Big> -> !cir.ptr<!void>
// CIR:         %[[ORDER:.*]] = cir.const #cir.int<5> : !s32i
// CIR:         cir.call @__atomic_load(%[[SIZE]], %[[P_VOID]], %[[S_VOID]], %[[ORDER]])

// LLVM-LABEL: define {{.*}}void @load_struct(
// LLVM:         call void @__atomic_load(i64 noundef 32, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)

// WASM-LABEL: define {{.*}}void @load_struct(
// WASM:         call void @__atomic_load(i32 noundef 32, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)

void store_struct(_Atomic(struct Big) *p, struct Big *s) { *p = *s; }

// CIR-LABEL: cir.func{{.*}} @store_struct
// CIR:         %[[TEMP:.*]] = cir.alloca "agg.tmp.ensured" {{.*}} : !cir.ptr<!rec_Big>
// CIR:         cir.copy %{{.*}} to %[[TEMP]]
// CIR:         %[[SIZE:.*]] = cir.const #cir.int<32> : !u64i
// CIR:         %[[TEMP_VOID:.*]] = cir.cast bitcast %[[TEMP]] : !cir.ptr<!rec_Big> -> !cir.ptr<!void>
// CIR:         %[[ORDER:.*]] = cir.const #cir.int<5> : !s32i
// CIR:         cir.call @__atomic_store(%[[SIZE]], %{{.*}}, %[[TEMP_VOID]], %[[ORDER]])

// LLVM-LABEL: define {{.*}}void @store_struct(
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align {{[0-9]+}} %[[TEMP:.*]], ptr align 4 %{{.*}}, i64 32, i1 false)
// LLVM:         call void @__atomic_store(i64 noundef 32, ptr noundef %{{.*}}, ptr noundef %[[TEMP]], i32 noundef 5)

// WASM-LABEL: define {{.*}}void @store_struct(
// WASM:         call void @__atomic_store(i32 noundef 32, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)

// On x86_64 the atomic type is padded to 16 bytes, on WebAssembly it is not.
void load_padded(_Atomic(struct Padded) *p, struct Padded *s) { *s = *p; }

// CIR-LABEL: cir.func{{.*}} @load_padded
// CIR:         %[[SIZE:.*]] = cir.const #cir.int<16> : !u64i
// CIR:         cir.call @__atomic_load(%[[SIZE]],
// CIR:         cir.get_member %{{.*}}[0] {name = "value{{.*}}"}
// CIR:         cir.copy

// LLVM-LABEL: define {{.*}}void @load_padded(
// LLVM:         call void @__atomic_load(i64 noundef 16, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)
// LLVM:         call void @llvm.memcpy.p0.p0.i64({{.*}}, i64 9, i1 false)

// WASM-LABEL: define {{.*}}void @load_padded(
// WASM:         call void @__atomic_load(i32 noundef 9, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)

long double load_long_double(_Atomic(long double) *p) { return *p; }

// CIR-LABEL: cir.func{{.*}} @load_long_double
// CIR:         %[[TEMP:.*]] = cir.alloca "atomic-temp" {{.*}} : !cir.ptr<!cir.long_double<!cir.f80>>
// CIR:         cir.call @__atomic_load(
// CIR:         cir.load {{.*}}%[[TEMP]] : !cir.ptr<!cir.long_double<!cir.f80>>, !cir.long_double<!cir.f80>

// LLVM-LABEL: define {{.*}}x86_fp80 @load_long_double(
// LLVM:         call void @__atomic_load(i64 noundef 16, ptr noundef %{{.*}}, ptr noundef %[[TEMP:.*]], i32 noundef 5)
// LLVM:         load x86_fp80, ptr %[[TEMP]], align 16

// WASM-LABEL: define {{.*}}fp128 @load_long_double(
// WASM:         call void @__atomic_load(i32 noundef 16, ptr noundef %{{.*}}, ptr noundef %[[TEMP:.*]], i32 noundef 5)
// WASM:         load fp128, ptr %[[TEMP]], align 16

void store_long_double(_Atomic(long double) *p, long double x) { *p = x; }

// CIR-LABEL: cir.func{{.*}} @store_long_double
// CIR:         cir.libc.memset
// CIR:         cir.store
// CIR:         cir.call @__atomic_store(

// LLVM-LABEL: define {{.*}}void @store_long_double(
// LLVM:         call void @llvm.memset.p0.i64(ptr align 16 %[[TEMP:.*]], i8 0, i64 16, i1 false)
// LLVM:         store x86_fp80 %{{.*}}, ptr %[[TEMP]], align 16
// LLVM:         call void @__atomic_store(i64 noundef 16, ptr noundef %{{.*}}, ptr noundef %[[TEMP]], i32 noundef 5)

// An fp128 has no padding to clear.
// WASM-LABEL: define {{.*}}void @store_long_double(
// WASM:         store fp128 %{{.*}}, ptr %{{.*}}, align 16
// WASM-NOT:     call void @llvm.memset
// WASM:         store fp128 %{{.*}}, ptr %[[TEMP:.*]], align 16
// WASM:         call void @__atomic_store(i32 noundef 16, ptr noundef %{{.*}}, ptr noundef %[[TEMP]], i32 noundef 5)

void load_complex(_Atomic(_Complex double) *p, _Complex double *x) { *x = *p; }

// CIR-LABEL: cir.func{{.*}} @load_complex
// CIR:         %[[TEMP:.*]] = cir.alloca "atomic-temp" {{.*}} : !cir.ptr<!cir.complex<!cir.double>>
// CIR:         cir.call @__atomic_load(
// CIR:         cir.load {{.*}}%[[TEMP]] : !cir.ptr<!cir.complex<!cir.double>>, !cir.complex<!cir.double>

// LLVM-LABEL: define {{.*}}void @load_complex(
// LLVM:         call void @__atomic_load(i64 noundef 16, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)

// WASM-LABEL: define {{.*}}void @load_complex(
// WASM:         call void @__atomic_load(i32 noundef 16, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)

void store_complex(_Atomic(_Complex double) *p, _Complex double *x) { *p = *x; }

// CIR-LABEL: cir.func{{.*}} @store_complex
// CIR:         %[[TEMP:.*]] = cir.alloca "atomic-temp" {{.*}} : !cir.ptr<!cir.complex<!cir.double>>
// CIR:         cir.store {{.*}}%{{.*}}, %[[TEMP]] : !cir.complex<!cir.double>, !cir.ptr<!cir.complex<!cir.double>>
// CIR:         cir.call @__atomic_store(

// LLVM-LABEL: define {{.*}}void @store_complex(
// LLVM:         call void @__atomic_store(i64 noundef 16, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)

// WASM-LABEL: define {{.*}}void @store_complex(
// WASM:         call void @__atomic_store(i32 noundef 16, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)

long double multiply(_Atomic(long double) *p, long double x) { return *p *= x; }

// CIR-LABEL: cir.func{{.*}} @multiply
// CIR:         %[[OLD:.*]] = cir.alloca "atomic-old" {{.*}} : !cir.ptr<!cir.long_double<!cir.f80>>
// CIR:         cir.call @__atomic_load(
// CIR:         cir.do {
// CIR-NEXT:      cir.yield
// CIR-NEXT:    } while {
// CIR:           %[[OLD_VAL:.*]] = cir.load {{.*}}%[[OLD]]
// CIR:           %[[NEW_VAL:.*]] = cir.fmul %[[OLD_VAL]], %{{.*}} : !cir.long_double<!cir.f80>
// CIR:           cir.libc.memset
// CIR:           cir.store {{.*}}%[[OLD_VAL]], %[[EXPECTED:.*]] : !cir.long_double<!cir.f80>
// CIR:           cir.libc.memset
// CIR:           cir.store {{.*}}%[[NEW_VAL]], %[[DESIRED:.*]] : !cir.long_double<!cir.f80>
// CIR:           %[[SIZE:.*]] = cir.const #cir.int<16> : !u64i
// CIR:           %[[EXPECTED_VOID:.*]] = cir.cast bitcast %[[EXPECTED]] : {{.*}} -> !cir.ptr<!void>
// CIR:           %[[DESIRED_VOID:.*]] = cir.cast bitcast %[[DESIRED]] : {{.*}} -> !cir.ptr<!void>
// CIR:           %[[SUCCESS:.*]] = cir.call @__atomic_compare_exchange(%[[SIZE]], %{{.*}}, %[[EXPECTED_VOID]], %[[DESIRED_VOID]], %{{.*}}, %{{.*}}) {{.*}}-> {{.*}}!cir.bool
// CIR:           %[[OBSERVED:.*]] = cir.load {{.*}}%[[EXPECTED]]
// CIR:           cir.store {{.*}}%[[OBSERVED]], %[[OLD]]
// CIR:           %[[FAILED:.*]] = cir.not %[[SUCCESS]] : !cir.bool
// CIR:           cir.condition(%[[FAILED]])

// LLVM-LABEL: define {{.*}}x86_fp80 @multiply(
// LLVM:         call void @__atomic_load(i64 noundef 16, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)
// LLVM:         fmul x86_fp80
// LLVM:         call void @llvm.memset.p0.i64(ptr align 16 %[[EXPECTED:.*]], i8 0, i64 16, i1 false)
// LLVM:         call void @llvm.memset.p0.i64(ptr align 16 %[[DESIRED:.*]], i8 0, i64 16, i1 false)
// LLVM:         call zeroext i1 @__atomic_compare_exchange(i64 noundef 16, ptr noundef %{{.*}}, ptr noundef %[[EXPECTED]], ptr noundef %[[DESIRED]], i32 noundef 5, i32 noundef 5)
// LLVM:         load x86_fp80, ptr %[[EXPECTED]], align 16

// WASM-LABEL: define {{.*}}fp128 @multiply(
// WASM:         call void @__atomic_load(i32 noundef 16, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)
// WASM:         fmul fp128
// WASM:         call {{.*}}i1 @__atomic_compare_exchange(i32 noundef 16, ptr noundef %{{.*}}, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5, i32 noundef 5)

void increment(_Atomic(long double) *p) { ++*p; }

// CIR-LABEL: cir.func{{.*}} @increment
// CIR:         } while {
// CIR:           cir.fadd
// CIR:           cir.call @__atomic_compare_exchange(

// LLVM-LABEL: define {{.*}}void @increment(
// LLVM:         call void @__atomic_load(i64 noundef 16, ptr noundef %{{.*}}, ptr noundef %{{.*}}, i32 noundef 5)
// LLVM:         fadd x86_fp80
// LLVM:         call zeroext i1 @__atomic_compare_exchange(

// The addition of fp128 is an instruction that the backend expands.
// WASM-LABEL: define {{.*}}void @increment(
// WASM:         atomicrmw fadd ptr %{{.*}}, fp128 {{.*}} seq_cst, align 16
