// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefixes=CIR,CIR-LE --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-LE --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-LE --input-file=%t.ll %s
// RUN: %clang_cc1 -triple aarch64_be-unknown-linux-gnu -fclangir -emit-cir %s -o %t-be.cir
// RUN: FileCheck --check-prefixes=CIR,CIR-BE --input-file=%t-be.cir %s
// RUN: %clang_cc1 -triple aarch64_be-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-be-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-BE --input-file=%t-be-cir.ll %s
// RUN: %clang_cc1 -triple aarch64_be-unknown-linux-gnu -emit-llvm %s -o %t-be.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-BE --input-file=%t-be.ll %s

typedef _Bool vbool5 __attribute__((ext_vector_type(5)));
typedef _Bool vbool8 __attribute__((ext_vector_type(8)));

int popcountg_vbool8(vbool8 *x) { return __builtin_popcountg(*x); }
// CIR-LABEL:  cir.func{{.*}} @popcountg_vbool8
// CIR:          %[[BITS:.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !cir.bool> -> !u8i
// CIR-LE-NEXT:  %[[COUNT:.*]] = cir.popcount %[[BITS]] : !u8i
// CIR-BE-NEXT:  %[[REVERSED:.*]] = cir.bitreverse %[[BITS]] : !u8i
// CIR-BE-NEXT:  %[[COUNT:.*]] = cir.popcount %[[REVERSED]] : !u8i
// CIR-NEXT:     cir.cast integral %[[COUNT]] : !u8i -> !s32i
// LLVM-LABEL: @popcountg_vbool8(
// LLVM:         %[[BITS:.*]] = bitcast <8 x i1> %{{.*}} to i8
// LLVM-LE-NEXT: call i8 @llvm.ctpop.i8(i8 %[[BITS]])
// LLVM-BE-NEXT: %[[REVERSED:.*]] = call i8 @llvm.bitreverse.i8(i8 %[[BITS]])
// LLVM-BE-NEXT: call i8 @llvm.ctpop.i8(i8 %[[REVERSED]])

// The integer is as wide as the vector, not as its storage.
int popcountg_vbool5(vbool5 *x) { return __builtin_popcountg(*x); }
// CIR-LABEL:  cir.func{{.*}} @popcountg_vbool5
// CIR:          cir.cast bitcast %{{.*}} : !cir.vector<5 x !cir.bool> -> !cir.int<u, 5>
// LLVM-LABEL: @popcountg_vbool5(
// LLVM:         bitcast <5 x i1> %{{.*}} to i5
// LLVM:         call i5 @llvm.ctpop.i5(i5 %{{.*}})

int popcountg_bool(_Bool *x) { return __builtin_popcountg(*x); }
// CIR-LABEL:  cir.func{{.*}} @popcountg_bool
// CIR:          cir.cast bool_to_int %{{.*}} : !cir.bool -> !cir.int<u, 1>
// CIR:          cir.popcount
// LLVM-LABEL: @popcountg_bool(
// LLVM:         call i1 @llvm.ctpop.i1(i1 %{{.*}})

int clzg_vbool8(vbool8 *x) { return __builtin_clzg(*x); }
// CIR-LABEL:  cir.func{{.*}} @clzg_vbool8
// CIR:          %[[BITS:.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !cir.bool> -> !u8i
// CIR-LE-NEXT:  cir.clz %[[BITS]] poison_zero : !u8i
// CIR-BE-NEXT:  %[[REVERSED:.*]] = cir.bitreverse %[[BITS]] : !u8i
// CIR-BE-NEXT:  cir.clz %[[REVERSED]] : !u8i
// LLVM-LABEL: @clzg_vbool8(
// LLVM:         %[[BITS:.*]] = bitcast <8 x i1> %{{.*}} to i8
// LLVM-LE-NEXT: call i8 @llvm.ctlz.i8(i8 %[[BITS]], i1 true)
// LLVM-BE-NEXT: %[[REVERSED:.*]] = call i8 @llvm.bitreverse.i8(i8 %[[BITS]])
// LLVM-BE-NEXT: call i8 @llvm.ctlz.i8(i8 %[[REVERSED]], i1 false)

int clzg_bool(_Bool *x) { return __builtin_clzg(*x); }
// CIR-LABEL:  cir.func{{.*}} @clzg_bool
// CIR:          %[[BIT:.*]] = cir.cast bool_to_int %{{.*}} : !cir.bool -> !cir.int<u, 1>
// CIR:          cir.clz %[[BIT]]
// LLVM-LABEL: @clzg_bool(
// LLVM-LE:      call i1 @llvm.ctlz.i1(i1 %{{.*}}, i1 true)
// LLVM-BE:      call i1 @llvm.ctlz.i1(i1 %{{.*}}, i1 false)

// The fallback is chosen by comparing the integer with zero.
int ctzg_vbool8_fallback(vbool8 *x, int fallback) {
  return __builtin_ctzg(*x, fallback);
}
// CIR-LABEL:  cir.func{{.*}} @ctzg_vbool8_fallback
// CIR:          %[[BITS:.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !cir.bool> -> !u8i
// CIR-BE:       cir.bitreverse %[[BITS]] : !u8i
// CIR:          %[[CTZ:.*]] = cir.ctz %{{.*}} poison_zero : !u8i
// CIR:          %[[RESULT:.*]] = cir.cast integral %[[CTZ]] : !u8i -> !s32i
// CIR:          %[[IS_ZERO:.*]] = cir.cmp eq %{{.*}}, %{{.*}} : !u8i
// CIR:          cir.select if %[[IS_ZERO]] then %{{.*}} else %[[RESULT]] : (!cir.bool, !s32i, !s32i) -> !s32i
// LLVM-LABEL: @ctzg_vbool8_fallback(
// LLVM:         %[[BITS:.*]] = bitcast <8 x i1> %{{.*}} to i8
// LLVM-BE:      call i8 @llvm.bitreverse.i8(i8 %[[BITS]])
// LLVM:         %[[CTZ:.*]] = call i8 @llvm.cttz.i8(i8 %{{.*}}, i1 true)
// LLVM:         %[[RESULT:.*]] = zext i8 %[[CTZ]] to i32
// LLVM:         %[[IS_ZERO:.*]] = icmp eq i8 %{{.*}}, 0
// LLVM:         select i1 %[[IS_ZERO]], i32 %{{.*}}, i32 %[[RESULT]]
