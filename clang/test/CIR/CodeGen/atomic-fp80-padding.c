// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// An x86_fp80 has 10 bytes of data in 16 bytes of storage. An atomic operation
// accesses all 16, so the rest must have a known value.

void init(long double v) {
  _Atomic(long double) x;
  __c11_atomic_init(&x, v);
}

// CIR-LABEL: cir.func{{.*}} @init
// CIR:         %[[X:.*]] = cir.alloca "x" {{.*}} : !cir.ptr<!cir.long_double<!cir.f80>>
// CIR:         %[[X_VOID:.*]] = cir.cast bitcast %[[X]] : !cir.ptr<!cir.long_double<!cir.f80>> -> !cir.ptr<!void>
// CIR:         cir.libc.memset %{{.*}} bytes at %[[X_VOID]] {{.*}}to %{{.*}}
// CIR:         cir.store {{.*}}%{{.*}}, %[[X]] : !cir.long_double<!cir.f80>, !cir.ptr<!cir.long_double<!cir.f80>>

// LLVM-LABEL: define {{.*}}void @init(
// LLVM:         call void @llvm.memset.p0.i64(ptr align 16 %[[X:.*]], i8 0, i64 16, i1 false)
// LLVM:         store x86_fp80 %{{.*}}, ptr %[[X]], align 16

void store(_Atomic(long double) *p, long double v) {
  __c11_atomic_store(p, v, __ATOMIC_SEQ_CST);
}

// CIR-LABEL: cir.func{{.*}} @store
// CIR:         cir.libc.memset
// CIR:         cir.libc.memcpy
// CIR:         %[[INT:.*]] = cir.load {{.*}} : !cir.ptr<!u128i>, !u128i
// CIR:         cir.store {{.*}}atomic(seq_cst) %[[INT]], %{{.*}} : !u128i, !cir.ptr<!u128i>

// LLVM-LABEL: define {{.*}}void @store(
// LLVM:         call void @llvm.memset.p0.i64(ptr align 16 %[[TEMP:.*]], i8 0, i64 16, i1 false)
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 16 %[[TEMP]], ptr align 16 %{{.*}}, i64 10, i1 false)
// LLVM:         %[[INT:.*]] = load i128, ptr %[[TEMP]], align 16
// LLVM:         store atomic i128 %[[INT]], ptr %{{.*}} seq_cst, align 16

_Bool compare_exchange(_Atomic(long double) *p, long double *e, long double d) {
  return __c11_atomic_compare_exchange_strong(p, e, d, __ATOMIC_SEQ_CST,
                                              __ATOMIC_SEQ_CST);
}

// CIR-LABEL: cir.func{{.*}} @compare_exchange
// CIR:         cir.libc.memset
// CIR:         cir.libc.memcpy
// CIR:         cir.libc.memset
// CIR:         cir.libc.memcpy
// CIR:         %[[OLD:.*]], %[[SUCCESS:.*]] = cir.atomic.cmpxchg {{.*}} : (!cir.ptr<!u128i>, !u128i, !u128i) -> (!u128i, !cir.bool)
// CIR:         %[[FAILED:.*]] = cir.not %[[SUCCESS]] : !cir.bool
// CIR:         cir.if %[[FAILED]] {
// CIR:           cir.store {{.*}}%[[OLD]], %{{.*}} : !u128i, !cir.ptr<!u128i>
// CIR:           cir.libc.memcpy
// CIR:         }

// LLVM-LABEL: define {{.*}}i1 @compare_exchange(
// LLVM:         call void @llvm.memset.p0.i64(ptr align 16 %[[EXPECTED:.*]], i8 0, i64 16, i1 false)
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 16 %[[EXPECTED]], ptr align 16 %{{.*}}, i64 10, i1 false)
// LLVM:         call void @llvm.memset.p0.i64(ptr align 16 %[[DESIRED:.*]], i8 0, i64 16, i1 false)
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 16 %[[DESIRED]], ptr align 16 %{{.*}}, i64 10, i1 false)
// LLVM:         cmpxchg ptr %{{.*}}, i128 %{{.*}}, i128 %{{.*}} seq_cst seq_cst, align 16
// LLVM:         store i128 %{{.*}}, ptr %[[OBSERVED:.*]], align 16
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 16 %{{.*}}, ptr align 16 %[[OBSERVED]], i64 10, i1 false)
