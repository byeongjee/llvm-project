// RUN: %clang_cc1 -triple wasm32-unknown-unknown -target-feature +bulk-memory -target-feature +atomics -target-feature +nontrapping-fptoint -target-feature +simd128 -fclangir -emit-cir %s -o %t32.cir
// RUN: FileCheck --check-prefix=CIR -DSIZE=32 --input-file=%t32.cir %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -target-feature +bulk-memory -target-feature +atomics -target-feature +nontrapping-fptoint -target-feature +simd128 -fclangir -emit-llvm %s -o %t32-cir.ll
// RUN: FileCheck --check-prefix=LLVM -DSIZE=32 --input-file=%t32-cir.ll %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -target-feature +bulk-memory -target-feature +atomics -target-feature +nontrapping-fptoint -target-feature +simd128 -emit-llvm %s -o %t32.ll
// RUN: FileCheck --check-prefix=LLVM -DSIZE=32 --input-file=%t32.ll %s

// RUN: %clang_cc1 -triple wasm64-unknown-unknown -target-feature +bulk-memory -target-feature +atomics -target-feature +nontrapping-fptoint -target-feature +simd128 -fclangir -emit-cir %s -o %t64.cir
// RUN: FileCheck --check-prefix=CIR -DSIZE=64 --input-file=%t64.cir %s
// RUN: %clang_cc1 -triple wasm64-unknown-unknown -target-feature +bulk-memory -target-feature +atomics -target-feature +nontrapping-fptoint -target-feature +simd128 -fclangir -emit-llvm %s -o %t64-cir.ll
// RUN: FileCheck --check-prefix=LLVM -DSIZE=64 --input-file=%t64-cir.ll %s
// RUN: %clang_cc1 -triple wasm64-unknown-unknown -target-feature +bulk-memory -target-feature +atomics -target-feature +nontrapping-fptoint -target-feature +simd128 -emit-llvm %s -o %t64.ll
// RUN: FileCheck --check-prefix=LLVM -DSIZE=64 --input-file=%t64.ll %s

typedef int i32x4 __attribute((vector_size(16)));
typedef float f32x4 __attribute((vector_size(16)));
typedef double f64x2 __attribute((vector_size(16)));

__SIZE_TYPE__ memory_size(void) {
  return __builtin_wasm_memory_size(0);
}
// CIR-LABEL: cir.func {{.*}}@memory_size(
// CIR: %[[MEM:.*]] = cir.const #cir.int<0> : !s32i
// CIR: cir.call_llvm_intrinsic "wasm.memory.size" %[[MEM]] : (!s32i) -> !u[[SIZE]]i
// LLVM-LABEL: @memory_size(
// LLVM: call i[[SIZE]] @llvm.wasm.memory.size.i[[SIZE]](i32 0)

__SIZE_TYPE__ memory_grow(__SIZE_TYPE__ delta) {
  // The memory index is an immediate argument of the intrinsic, so a constant
  // expression has to be folded.
  return __builtin_wasm_memory_grow(1 - 1, delta);
}
// CIR-LABEL: cir.func {{.*}}@memory_grow(
// CIR: %[[MEM:.*]] = cir.const #cir.int<0> : !s32i
// CIR: cir.call_llvm_intrinsic "wasm.memory.grow" %[[MEM]], %{{.*}} : (!s32i, !u[[SIZE]]i) -> !u[[SIZE]]i
// LLVM-LABEL: @memory_grow(
// LLVM: call i[[SIZE]] @llvm.wasm.memory.grow.i[[SIZE]](i32 0, i[[SIZE]] %{{.*}})

void memory_copy(void *dest, const void *src, __SIZE_TYPE__ count) {
  __builtin_wasm_memory_copy(0, 0, dest, src, count);
}
// CIR-LABEL: cir.func {{.*}}@memory_copy(
// CIR: cir.call_llvm_intrinsic "wasm.memory.copy" {{.*}} : (!s32i, !s32i, !cir.ptr<!void>, !cir.ptr<!void>, !u[[SIZE]]i) -> !void
// LLVM-LABEL: @memory_copy(
// LLVM: call void @llvm.wasm.memory.copy.i[[SIZE]](i32 0, i32 0, ptr %{{.*}}, ptr %{{.*}}, i[[SIZE]] %{{.*}})

void memory_fill(void *dest, int value, __SIZE_TYPE__ count) {
  __builtin_wasm_memory_fill(0, dest, value, count);
}
// CIR-LABEL: cir.func {{.*}}@memory_fill(
// CIR: cir.call_llvm_intrinsic "wasm.memory.fill" {{.*}} : (!s32i, !cir.ptr<!void>, !s32i, !u[[SIZE]]i) -> !void
// LLVM-LABEL: @memory_fill(
// LLVM: call void @llvm.wasm.memory.fill.i[[SIZE]](i32 0, ptr %{{.*}}, i32 %{{.*}}, i[[SIZE]] %{{.*}})

__SIZE_TYPE__ tls_size(void) { return __builtin_wasm_tls_size(); }
// CIR-LABEL: cir.func {{.*}}@tls_size(
// CIR: cir.call_llvm_intrinsic "wasm.tls.size" : () -> !u[[SIZE]]i
// LLVM-LABEL: @tls_size(
// LLVM: call i[[SIZE]] @llvm.wasm.tls.size.i[[SIZE]]()

__SIZE_TYPE__ tls_align(void) { return __builtin_wasm_tls_align(); }
// CIR-LABEL: cir.func {{.*}}@tls_align(
// CIR: cir.call_llvm_intrinsic "wasm.tls.align" : () -> !u[[SIZE]]i
// LLVM-LABEL: @tls_align(
// LLVM: call i[[SIZE]] @llvm.wasm.tls.align.i[[SIZE]]()

void *tls_base(void) { return __builtin_wasm_tls_base(); }
// CIR-LABEL: cir.func {{.*}}@tls_base(
// CIR: cir.call_llvm_intrinsic "wasm.tls.base" : () -> !cir.ptr<!void>
// LLVM-LABEL: @tls_base(
// LLVM: call ptr @llvm.wasm.tls.base()

int atomic_wait32(int *addr, int expected, long long timeout) {
  return __builtin_wasm_memory_atomic_wait32(addr, expected, timeout);
}
// CIR-LABEL: cir.func {{.*}}@atomic_wait32(
// CIR: cir.call_llvm_intrinsic "wasm.memory.atomic.wait32" {{.*}} : (!cir.ptr<!s32i>, !s32i, !s64i) -> !s32i
// LLVM-LABEL: @atomic_wait32(
// LLVM: call i32 @llvm.wasm.memory.atomic.wait32(ptr %{{.*}}, i32 %{{.*}}, i64 %{{.*}})

int atomic_wait64(long long *addr, long long expected, long long timeout) {
  return __builtin_wasm_memory_atomic_wait64(addr, expected, timeout);
}
// CIR-LABEL: cir.func {{.*}}@atomic_wait64(
// CIR: cir.call_llvm_intrinsic "wasm.memory.atomic.wait64" {{.*}} : (!cir.ptr<!s64i>, !s64i, !s64i) -> !s32i
// LLVM-LABEL: @atomic_wait64(
// LLVM: call i32 @llvm.wasm.memory.atomic.wait64(ptr %{{.*}}, i64 %{{.*}}, i64 %{{.*}})

unsigned atomic_notify(int *addr, unsigned count) {
  return __builtin_wasm_memory_atomic_notify(addr, count);
}
// CIR-LABEL: cir.func {{.*}}@atomic_notify(
// CIR: cir.call_llvm_intrinsic "wasm.memory.atomic.notify" {{.*}} : (!cir.ptr<!s32i>, !u32i) -> !u32i
// LLVM-LABEL: @atomic_notify(
// LLVM: call i32 @llvm.wasm.memory.atomic.notify(ptr %{{.*}}, i32 %{{.*}})

int trunc_s_i32_f32(float f) { return __builtin_wasm_trunc_s_i32_f32(f); }
// CIR-LABEL: cir.func {{.*}}@trunc_s_i32_f32(
// CIR: cir.call_llvm_intrinsic "wasm.trunc.signed" %{{.*}} : (!cir.float) -> !s32i
// LLVM-LABEL: @trunc_s_i32_f32(
// LLVM: call i32 @llvm.wasm.trunc.signed.i32.f32(float %{{.*}})

long long trunc_u_i64_f64(double f) {
  return __builtin_wasm_trunc_u_i64_f64(f);
}
// CIR-LABEL: cir.func {{.*}}@trunc_u_i64_f64(
// CIR: cir.call_llvm_intrinsic "wasm.trunc.unsigned" %{{.*}} : (!cir.double) -> !s64i
// LLVM-LABEL: @trunc_u_i64_f64(
// LLVM: call i64 @llvm.wasm.trunc.unsigned.i64.f64(double %{{.*}})

int trunc_saturate_s_i32_f64(double f) {
  return __builtin_wasm_trunc_saturate_s_i32_f64(f);
}
// CIR-LABEL: cir.func {{.*}}@trunc_saturate_s_i32_f64(
// CIR: cir.call_llvm_intrinsic "fptosi.sat" %{{.*}} : (!cir.double) -> !s32i
// LLVM-LABEL: @trunc_saturate_s_i32_f64(
// LLVM: call i32 @llvm.fptosi.sat.i32.f64(double %{{.*}})

long long trunc_saturate_u_i64_f32(float f) {
  return __builtin_wasm_trunc_saturate_u_i64_f32(f);
}
// CIR-LABEL: cir.func {{.*}}@trunc_saturate_u_i64_f32(
// CIR: cir.call_llvm_intrinsic "fptoui.sat" %{{.*}} : (!cir.float) -> !s64i
// LLVM-LABEL: @trunc_saturate_u_i64_f32(
// LLVM: call i64 @llvm.fptoui.sat.i64.f32(float %{{.*}})

i32x4 trunc_saturate_u_i32x4(f32x4 f) {
  return __builtin_wasm_trunc_saturate_u_i32x4_f32x4(f);
}
// CIR-LABEL: cir.func {{.*}}@trunc_saturate_u_i32x4(
// CIR: cir.call_llvm_intrinsic "fptoui.sat" %{{.*}} : (!cir.vector<4 x !cir.float>) -> !cir.vector<4 x !s32i>
// LLVM-LABEL: @trunc_saturate_u_i32x4(
// LLVM: call <4 x i32> @llvm.fptoui.sat.v4i32.v4f32(<4 x float> %{{.*}})

float min_f32(float x, float y) { return __builtin_wasm_min_f32(x, y); }
// CIR-LABEL: cir.func {{.*}}@min_f32(
// CIR: cir.fminimum %{{.*}}, %{{.*}} : !cir.float
// LLVM-LABEL: @min_f32(
// LLVM: call float @llvm.minimum.f32(float %{{.*}}, float %{{.*}})

double max_f64(double x, double y) { return __builtin_wasm_max_f64(x, y); }
// CIR-LABEL: cir.func {{.*}}@max_f64(
// CIR: cir.fmaximum %{{.*}}, %{{.*}} : !cir.double
// LLVM-LABEL: @max_f64(
// LLVM: call double @llvm.maximum.f64(double %{{.*}}, double %{{.*}})

f32x4 min_f32x4(f32x4 x, f32x4 y) { return __builtin_wasm_min_f32x4(x, y); }
// CIR-LABEL: cir.func {{.*}}@min_f32x4(
// CIR: cir.fminimum %{{.*}}, %{{.*}} : !cir.vector<4 x !cir.float>
// LLVM-LABEL: @min_f32x4(
// LLVM: call <4 x float> @llvm.minimum.v4f32(<4 x float> %{{.*}}, <4 x float> %{{.*}})

f32x4 pmin_f32x4(f32x4 x, f32x4 y) { return __builtin_wasm_pmin_f32x4(x, y); }
// CIR-LABEL: cir.func {{.*}}@pmin_f32x4(
// CIR: cir.call_llvm_intrinsic "wasm.pmin" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>
// LLVM-LABEL: @pmin_f32x4(
// LLVM: call <4 x float> @llvm.wasm.pmin.v4f32(<4 x float> %{{.*}}, <4 x float> %{{.*}})

f64x2 pmax_f64x2(f64x2 x, f64x2 y) { return __builtin_wasm_pmax_f64x2(x, y); }
// CIR-LABEL: cir.func {{.*}}@pmax_f64x2(
// CIR: cir.call_llvm_intrinsic "wasm.pmax" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>
// LLVM-LABEL: @pmax_f64x2(
// LLVM: call <2 x double> @llvm.wasm.pmax.v2f64(<2 x double> %{{.*}}, <2 x double> %{{.*}})
