// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

int add(_Atomic(int) *p, long long x) { return *p += x; }

// CIR-LABEL: cir.func{{.*}} @add
// CIR:         %[[AMOUNT:.*]] = cir.cast integral %{{.*}} : !s64i -> !s32i
// CIR:         %[[NEW:.*]] = cir.atomic.fetch add seq_cst syncscope(system) %{{.*}}, %[[AMOUNT]] align(4) : (!cir.ptr<!s32i>, !s32i) -> !s32i
// CIR:         cir.store {{.*}}%[[NEW]], %{{.*}} : !s32i, !cir.ptr<!s32i>

// LLVM-LABEL: define {{.*}}i32 @add(
// LLVM:         %[[AMOUNT:.*]] = trunc i64 %{{.*}} to i32
// LLVM:         %[[OLD:.*]] = atomicrmw add ptr %{{.*}}, i32 %[[AMOUNT]] seq_cst, align 4
// LLVM:         add i32 %[[OLD]], %[[AMOUNT]]

// OGCG-LABEL: define {{.*}}i32 @add(
// OGCG:         %[[AMOUNT:.*]] = trunc i64 %{{.*}} to i32
// OGCG:         %[[OLD:.*]] = atomicrmw add ptr %{{.*}}, i32 %[[AMOUNT]] seq_cst, align 4
// OGCG:         add i32 %[[OLD]], %[[AMOUNT]]

void bitwise(_Atomic(unsigned char) *p, int x) {
  *p &= x;
  *p |= x;
  *p ^= x;
}

// CIR-LABEL: cir.func{{.*}} @bitwise
// CIR:         cir.atomic.fetch and seq_cst {{.*}} : (!cir.ptr<!u8i>, !u8i) -> !u8i
// CIR:         cir.atomic.fetch or seq_cst {{.*}} : (!cir.ptr<!u8i>, !u8i) -> !u8i
// CIR:         cir.atomic.fetch xor seq_cst {{.*}} : (!cir.ptr<!u8i>, !u8i) -> !u8i

// LLVM-LABEL: define {{.*}}void @bitwise(
// LLVM:         atomicrmw and ptr %{{.*}}, i8 %{{.*}} seq_cst, align 1
// LLVM:         atomicrmw or ptr %{{.*}}, i8 %{{.*}} seq_cst, align 1
// LLVM:         atomicrmw xor ptr %{{.*}}, i8 %{{.*}} seq_cst, align 1

// OGCG-LABEL: define {{.*}}void @bitwise(
// OGCG:         atomicrmw and ptr %{{.*}}, i8 %{{.*}} seq_cst, align 1
// OGCG:         atomicrmw or ptr %{{.*}}, i8 %{{.*}} seq_cst, align 1
// OGCG:         atomicrmw xor ptr %{{.*}}, i8 %{{.*}} seq_cst, align 1

__int128 add_int128(_Atomic(__int128) *p, __int128 x) { return *p += x; }

// CIR-LABEL: cir.func{{.*}} @add_int128
// CIR:         cir.atomic.fetch add seq_cst {{.*}} : (!cir.ptr<!s128i>, !s128i) -> !s128i

// LLVM-LABEL: define {{.*}}i128 @add_int128(
// LLVM:         %[[OLD:.*]] = atomicrmw add ptr %{{.*}}, i128 %[[AMOUNT:.*]] seq_cst, align 16
// LLVM:         add i128 %[[OLD]], %[[AMOUNT]]

// OGCG-LABEL: define {{.*}}i128 @add_int128(
// OGCG:         %[[OLD:.*]] = atomicrmw add ptr %{{.*}}, i128 %[[AMOUNT:.*]] seq_cst, align 16
// OGCG:         add i128 %[[OLD]], %[[AMOUNT]]

float sub_float(_Atomic(float) *p, float x) { return *p -= x; }

// CIR-LABEL: cir.func{{.*}} @sub_float
// CIR:         cir.atomic.fetch sub seq_cst syncscope(system) %{{.*}}, %{{.*}} align(4) : (!cir.ptr<!cir.float>, !cir.float) -> !cir.float

// LLVM-LABEL: define {{.*}}float @sub_float(
// LLVM:         %[[OLD:.*]] = atomicrmw fsub ptr %{{.*}}, float %[[AMOUNT:.*]] seq_cst, align 4
// LLVM:         fsub float %[[OLD]], %[[AMOUNT]]

// OGCG-LABEL: define {{.*}}float @sub_float(
// OGCG:         %[[OLD:.*]] = atomicrmw fsub ptr %{{.*}}, float %[[AMOUNT:.*]] seq_cst, align 4
// OGCG:         fsub float %[[OLD]], %[[AMOUNT]]

// There is no atomic multiplication, so this is a loop.
short multiply(_Atomic(short) *p, int x) { return *p *= x; }

// CIR-LABEL: cir.func{{.*}} @multiply
// CIR:         %[[OLD:.*]] = cir.alloca "atomic-old" {{.*}} : !cir.ptr<!s16i>
// CIR:         %[[NEW:.*]] = cir.alloca "atomic-new" {{.*}} : !cir.ptr<!s16i>
// CIR:         %[[X:.*]] = cir.load align(4) %{{.*}} : !cir.ptr<!s32i>, !s32i
// CIR:         %[[PTR:.*]] = cir.load deref align(8) %{{.*}} : !cir.ptr<!cir.ptr<!s16i>>, !cir.ptr<!s16i>
// CIR:         %[[INITIAL:.*]] = cir.load {{.*}}atomic(seq_cst) %[[PTR]] : !cir.ptr<!s16i>, !s16i
// CIR:         cir.store {{.*}}%[[INITIAL]], %[[OLD]] : !s16i, !cir.ptr<!s16i>
// CIR:         cir.do {
// CIR-NEXT:      cir.yield
// CIR-NEXT:    } while {
// CIR:           %[[EXPECTED:.*]] = cir.load {{.*}}%[[OLD]] : !cir.ptr<!s16i>, !s16i
// CIR:           %[[WIDE:.*]] = cir.cast integral %[[EXPECTED]] : !s16i -> !s32i
// CIR:           %[[PRODUCT:.*]] = cir.mul nsw %[[WIDE]], %[[X]] : !s32i
// CIR:           %[[DESIRED:.*]] = cir.cast integral %[[PRODUCT]] : !s32i -> !s16i
// CIR:           cir.store {{.*}}%[[DESIRED]], %[[NEW]] : !s16i, !cir.ptr<!s16i>
// CIR:           %[[OBSERVED:.*]], %[[SUCCESS:.*]] = cir.atomic.cmpxchg success(seq_cst) failure(seq_cst) syncscope(system) %[[PTR]], %[[EXPECTED]], %[[DESIRED]] align(2) : (!cir.ptr<!s16i>, !s16i, !s16i) -> (!s16i, !cir.bool)
// CIR:           cir.store {{.*}}%[[OBSERVED]], %[[OLD]] : !s16i, !cir.ptr<!s16i>
// CIR:           %[[FAILED:.*]] = cir.not %[[SUCCESS]] : !cir.bool
// CIR:           cir.condition(%[[FAILED]])
// CIR:         }
// CIR:         cir.load {{.*}}%[[NEW]] : !cir.ptr<!s16i>, !s16i

// LLVM-LABEL: define {{.*}}i16 @multiply(
// LLVM:         %[[INITIAL:.*]] = load atomic i16, ptr %[[PTR:.*]] seq_cst, align 2
// LLVM:         store i16 %[[INITIAL]], ptr %[[OLD:.*]], align 2
// LLVM:         %[[EXPECTED:.*]] = load i16, ptr %[[OLD]], align 2
// LLVM:         %[[WIDE:.*]] = sext i16 %[[EXPECTED]] to i32
// LLVM:         %[[PRODUCT:.*]] = mul nsw i32 %[[WIDE]], %{{.*}}
// LLVM:         %[[DESIRED:.*]] = trunc i32 %[[PRODUCT]] to i16
// LLVM:         %[[RES:.*]] = cmpxchg ptr %[[PTR]], i16 %[[EXPECTED]], i16 %[[DESIRED]] seq_cst seq_cst, align 2

// OGCG-LABEL: define {{.*}}i16 @multiply(
// OGCG:         load atomic i16, ptr %{{.*}} seq_cst, align 2
// OGCG:         mul nsw i32
// OGCG:         cmpxchg ptr %{{.*}}, i16 %{{.*}}, i16 %{{.*}} seq_cst seq_cst, align 2

// The addition is done in double, which an atomic float operation cannot
// express.
void add_double(_Atomic(float) *p, double x) { *p += x; }

// CIR-LABEL: cir.func{{.*}} @add_double
// CIR:         } while {
// CIR:           %[[SUM:.*]] = cir.fadd %{{.*}}, %{{.*}} : !cir.double
// CIR:           %[[NEW:.*]] = cir.cast floating %[[SUM]] : !cir.double -> !cir.float
// CIR:           %[[DESIRED:.*]] = cir.cast bitcast %[[NEW]] : !cir.float -> !u32i
// CIR:           cir.atomic.cmpxchg success(seq_cst) failure(seq_cst) syncscope(system) %{{.*}}, %{{.*}}, %[[DESIRED]] align(4) : (!cir.ptr<!u32i>, !u32i, !u32i) -> (!u32i, !cir.bool)

// LLVM-LABEL: define {{.*}}void @add_double(
// LLVM:         fadd double
// LLVM:         %[[EXPECTED:.*]] = bitcast float %{{.*}} to i32
// LLVM:         %[[DESIRED:.*]] = bitcast float %{{.*}} to i32
// LLVM:         cmpxchg ptr %{{.*}}, i32 %[[EXPECTED]], i32 %[[DESIRED]] seq_cst seq_cst, align 4

// OGCG-LABEL: define {{.*}}void @add_double(
// OGCG:         fadd double
// OGCG:         %[[EXPECTED:.*]] = bitcast float %{{.*}} to i32
// OGCG:         %[[DESIRED:.*]] = bitcast float %{{.*}} to i32
// OGCG:         cmpxchg ptr %{{.*}}, i32 %[[EXPECTED]], i32 %[[DESIRED]] seq_cst seq_cst, align 4

void add_bool(_Atomic(_Bool) *p) { *p += 2; }

// CIR-LABEL: cir.func{{.*}} @add_bool
// CIR:         } while {
// CIR:           %[[SUM:.*]] = cir.add {{.*}} : !s32i
// CIR:           cir.cast int_to_bool %[[SUM]] : !s32i -> !cir.bool
// CIR:           cir.atomic.cmpxchg {{.*}} : (!cir.ptr<!u8i>, !u8i, !u8i) -> (!u8i, !cir.bool)

// LLVM-LABEL: define {{.*}}void @add_bool(
// LLVM:         %[[SUM:.*]] = add nsw i32
// LLVM:         icmp ne i32 %[[SUM]], 0
// LLVM:         cmpxchg ptr %{{.*}}, i8 %{{.*}}, i8 %{{.*}} seq_cst seq_cst, align 1

// OGCG-LABEL: define {{.*}}void @add_bool(
// OGCG:         %[[SUM:.*]] = add nsw i32
// OGCG:         icmp ne i32 %[[SUM]], 0
// OGCG:         cmpxchg ptr %{{.*}}, i8 %{{.*}}, i8 %{{.*}} seq_cst seq_cst, align 1

void multiply_fp80(_Atomic(long double) *p, long double x) { *p *= x; }

// CIR-LABEL: cir.func{{.*}} @multiply_fp80
// CIR:         } while {
// CIR:           cir.fmul %{{.*}}, %{{.*}} : !cir.long_double<!cir.f80>
// CIR:           cir.atomic.cmpxchg {{.*}} : (!cir.ptr<!u128i>, !u128i, !u128i) -> (!u128i, !cir.bool)

// LLVM-LABEL: define {{.*}}void @multiply_fp80(
// LLVM:         fmul x86_fp80
// LLVM:         cmpxchg ptr %{{.*}}, i128 %{{.*}}, i128 %{{.*}} seq_cst seq_cst, align 16

// OGCG-LABEL: define {{.*}}void @multiply_fp80(
// OGCG:         fmul x86_fp80
// OGCG:         cmpxchg ptr %{{.*}}, i128 %{{.*}}, i128 %{{.*}} seq_cst seq_cst, align 16
