// RUN: %clang_cc1 -std=c23 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c23 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -std=c23 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

// Increments and decrements that no atomic read-modify-write instruction can
// express are loops on a compare-exchange.

enum E : bool { Zero, One };

_Bool post_dec_bool(_Atomic(_Bool) *p) { return (*p)--; }

// CIR-LABEL: cir.func{{.*}} @post_dec_bool
// CIR:         %[[OLD:.*]] = cir.alloca "atomic-old" {{.*}} : !cir.ptr<!cir.bool>
// CIR:         %[[NEW:.*]] = cir.alloca "atomic-new" {{.*}} : !cir.ptr<!cir.bool>
// CIR:         %[[INT:.*]] = cir.load {{.*}}atomic(seq_cst) %{{.*}} : !cir.ptr<!u8i>, !u8i
// CIR:         %[[INITIAL:.*]] = cir.cast int_to_bool %[[INT]] : !u8i -> !cir.bool
// CIR:         cir.store {{.*}}%[[INITIAL]], %[[OLD]] : !cir.bool, !cir.ptr<!cir.bool>
// CIR:         cir.do {
// CIR-NEXT:      cir.yield
// CIR-NEXT:    } while {
// CIR:           %[[OLD_VAL:.*]] = cir.load {{.*}}%[[OLD]] : !cir.ptr<!cir.bool>, !cir.bool
// CIR:           %[[NEW_VAL:.*]] = cir.not %[[OLD_VAL]] : !cir.bool
// CIR:           cir.store {{.*}}%[[NEW_VAL]], %[[NEW]] : !cir.bool, !cir.ptr<!cir.bool>
// CIR:           %[[EXPECTED:.*]] = cir.cast bool_to_int %[[OLD_VAL]] : !cir.bool -> !u8i
// CIR:           %[[DESIRED:.*]] = cir.cast bool_to_int %[[NEW_VAL]] : !cir.bool -> !u8i
// CIR:           %[[OBSERVED:.*]], %[[SUCCESS:.*]] = cir.atomic.cmpxchg success(seq_cst) failure(seq_cst) syncscope(system) %{{.*}}, %[[EXPECTED]], %[[DESIRED]] align(1) : (!cir.ptr<!u8i>, !u8i, !u8i) -> (!u8i, !cir.bool)
// CIR:           %[[OBSERVED_BOOL:.*]] = cir.cast int_to_bool %[[OBSERVED]] : !u8i -> !cir.bool
// CIR:           cir.store {{.*}}%[[OBSERVED_BOOL]], %[[OLD]] : !cir.bool, !cir.ptr<!cir.bool>
// CIR:           %[[FAILED:.*]] = cir.not %[[SUCCESS]] : !cir.bool
// CIR:           cir.condition(%[[FAILED]])
// CIR:         }
// CIR:         cir.load {{.*}}%[[OLD]] : !cir.ptr<!cir.bool>, !cir.bool

// LLVM-LABEL: define {{.*}}i1 @post_dec_bool(
// LLVM:         load atomic i8, ptr %{{.*}} seq_cst, align 1
// LLVM:         xor i1 %{{.*}}, true
// LLVM:         %[[RES:.*]] = cmpxchg ptr %{{.*}}, i8 %{{.*}}, i8 %{{.*}} seq_cst seq_cst, align 1
// LLVM:         extractvalue { i8, i1 } %[[RES]], 0
// LLVM:         extractvalue { i8, i1 } %[[RES]], 1

// OGCG-LABEL: define {{.*}}i1 @post_dec_bool(
// OGCG:         load atomic i8, ptr %{{.*}} seq_cst, align 1
// OGCG:         cmpxchg ptr %{{.*}}, i8 %{{.*}}, i8 %{{.*}} seq_cst seq_cst, align 1

enum E pre_dec_enum(_Atomic(enum E) *p) { return --*p; }

// CIR-LABEL: cir.func{{.*}} @pre_dec_enum
// CIR:         %[[NEW:.*]] = cir.alloca "atomic-new" {{.*}} : !cir.ptr<!cir.bool>
// CIR:         } while {
// CIR:           cir.not %{{.*}} : !cir.bool
// CIR:           cir.atomic.cmpxchg {{.*}} : (!cir.ptr<!u8i>, !u8i, !u8i) -> (!u8i, !cir.bool)
// CIR:         }
// CIR:         cir.load {{.*}}%[[NEW]] : !cir.ptr<!cir.bool>, !cir.bool

// LLVM-LABEL: define {{.*}}i1 @pre_dec_enum(
// LLVM:         cmpxchg ptr %{{.*}}, i8 %{{.*}}, i8 %{{.*}} seq_cst seq_cst, align 1

// OGCG-LABEL: define {{.*}}i1 @pre_dec_enum(
// OGCG:         cmpxchg ptr %{{.*}}, i8 %{{.*}}, i8 %{{.*}} seq_cst seq_cst, align 1

int *pre_inc_pointer(_Atomic(int *) *p) { return ++*p; }

// CIR-LABEL: cir.func{{.*}} @pre_inc_pointer
// CIR:         cir.load {{.*}}atomic(seq_cst) %{{.*}} : !cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>
// CIR:         } while {
// CIR:           %[[OLD:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>
// CIR:           %[[NEW:.*]] = cir.ptr_stride {{.*}}%[[OLD]]
// CIR:           cir.atomic.cmpxchg success(seq_cst) failure(seq_cst) syncscope(system) %{{.*}}, %[[OLD]], %[[NEW]] align(8) : (!cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>, !cir.ptr<!s32i>) -> (!cir.ptr<!s32i>, !cir.bool)

// LLVM-LABEL: define {{.*}}ptr @pre_inc_pointer(
// LLVM:         load atomic ptr, ptr %{{.*}} seq_cst, align 8
// LLVM:         %[[NEW:.*]] = getelementptr {{.*}}, ptr %[[OLD:.*]], i{{32|64}} {{.*}}
// LLVM:         cmpxchg ptr %{{.*}}, ptr %[[OLD]], ptr %[[NEW]] seq_cst seq_cst, align 8

// OGCG-LABEL: define {{.*}}ptr @pre_inc_pointer(
// OGCG:         load atomic ptr, ptr %{{.*}} seq_cst, align 8
// OGCG:         cmpxchg ptr %{{.*}}, ptr %{{.*}}, ptr %{{.*}} seq_cst seq_cst, align 8

long double post_inc_fp80(volatile _Atomic(long double) *p) { return (*p)++; }

// CIR-LABEL: cir.func{{.*}} @post_inc_fp80
// CIR:         cir.load {{.*}}volatile {{.*}}atomic(seq_cst) %{{.*}} : !cir.ptr<!u128i>, !u128i
// CIR:         } while {
// CIR:           cir.fadd %{{.*}}, %{{.*}} : !cir.long_double<!cir.f80>
// CIR:           cir.libc.memset
// CIR:           %[[EXPECTED:.*]] = cir.load {{.*}} : !cir.ptr<!u128i>, !u128i
// CIR:           cir.libc.memset
// CIR:           %[[DESIRED:.*]] = cir.load {{.*}} : !cir.ptr<!u128i>, !u128i
// CIR:           cir.atomic.cmpxchg success(seq_cst) failure(seq_cst) syncscope(system) %{{.*}}, %[[EXPECTED]], %[[DESIRED]] align(16) volatile : (!cir.ptr<!u128i>, !u128i, !u128i) -> (!u128i, !cir.bool)

// LLVM-LABEL: define {{.*}}x86_fp80 @post_inc_fp80(
// LLVM:         load atomic volatile i128, ptr %{{.*}} seq_cst, align 16
// LLVM:         fadd x86_fp80
// LLVM:         cmpxchg volatile ptr %{{.*}}, i128 %{{.*}}, i128 %{{.*}} seq_cst seq_cst, align 16

// OGCG-LABEL: define {{.*}}x86_fp80 @post_inc_fp80(
// OGCG:         load atomic volatile i128, ptr %{{.*}} seq_cst, align 16
// OGCG:         fadd x86_fp80
// OGCG:         cmpxchg volatile ptr %{{.*}}, i128 %{{.*}}, i128 %{{.*}} seq_cst seq_cst, align 16

// A single instruction can increment an __int128.
__int128 post_inc_int128(_Atomic(__int128) *p) { return (*p)++; }

// CIR-LABEL: cir.func{{.*}} @post_inc_int128
// CIR:         cir.atomic.fetch add seq_cst syncscope(system) fetch_first %{{.*}}, %{{.*}} align(16) : (!cir.ptr<!s128i>, !s128i) -> !s128i

// LLVM-LABEL: define {{.*}}i128 @post_inc_int128(
// LLVM:         atomicrmw add ptr %{{.*}}, i128 1 seq_cst, align 16

// OGCG-LABEL: define {{.*}}i128 @post_inc_int128(
// OGCG:         atomicrmw add ptr %{{.*}}, i128 1 seq_cst, align 16
