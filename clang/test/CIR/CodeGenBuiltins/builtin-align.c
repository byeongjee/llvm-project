// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

_Bool is_aligned_ptr(int *p, unsigned a) { return __builtin_is_aligned(p, a); }
// CIR-LABEL: cir.func{{.*}} @is_aligned_ptr
// CIR:         %[[P:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>
// CIR:         %[[A:.*]] = cir.cast integral %{{.*}} : !u32i -> !u64i
// CIR:         %[[MASK:.*]] = cir.sub %[[A]], %{{.*}} : !u64i
// CIR:         %[[INT:.*]] = cir.cast ptr_to_int %[[P]] : !cir.ptr<!s32i> -> !u64i
// CIR:         %[[BITS:.*]] = cir.and %[[INT]], %[[MASK]] : !u64i
// CIR:         cir.cmp eq %[[BITS]], %{{.*}} : !u64i
// LLVM-LABEL: @is_aligned_ptr(
// LLVM:         %[[A:.*]] = zext i32 %{{.*}} to i64
// LLVM:         %[[MASK:.*]] = sub i64 %[[A]], 1
// LLVM:         %[[INT:.*]] = ptrtoint ptr %{{.*}} to i64
// LLVM:         %[[BITS:.*]] = and i64 %[[INT]], %[[MASK]]
// LLVM:         icmp eq i64 %[[BITS]], 0

// The array is not known to be aligned to more than 16 bytes, so this is not a
// constant.
_Bool is_aligned_array(void) {
  char buffer[32];
  return __builtin_is_aligned(buffer, 64);
}
// CIR-LABEL: cir.func{{.*}} @is_aligned_array
// CIR:         %[[DECAY:.*]] = cir.cast array_to_ptrdecay %{{.*}} : !cir.ptr<!cir.array<!s8i x 32>> -> !cir.ptr<!s8i>
// CIR:         cir.cast ptr_to_int %[[DECAY]] : !cir.ptr<!s8i> -> !u64i
// LLVM-LABEL: @is_aligned_array(
// LLVM:         %[[INT:.*]] = ptrtoint ptr %{{.*}} to i64
// LLVM:         %[[BITS:.*]] = and i64 %[[INT]], 63
// LLVM:         icmp eq i64 %[[BITS]], 0

// A signed alignment is zero-extended.
long align_up_signed_alignment(long x, int a) {
  return __builtin_align_up(x, a);
}
// CIR-LABEL: cir.func{{.*}} @align_up_signed_alignment
// CIR:         %[[U:.*]] = cir.cast integral %{{.*}} : !s32i -> !u32i
// CIR:         %[[A:.*]] = cir.cast integral %[[U]] : !u32i -> !s64i
// CIR:         cir.sub %[[A]], %{{.*}} : !s64i
// LLVM-LABEL: @align_up_signed_alignment(
// LLVM:         zext i32 %{{.*}} to i64

// The alignment can be wider than the value.
unsigned short align_up_narrow(unsigned short x, unsigned a) {
  return __builtin_align_up(x, a);
}
// CIR-LABEL: cir.func{{.*}} @align_up_narrow
// CIR:         %[[A:.*]] = cir.cast integral %{{.*}} : !u32i -> !u16i
// CIR:         %[[MASK:.*]] = cir.sub %[[A]], %{{.*}} : !u16i
// CIR:         %[[OVER:.*]] = cir.add %{{.*}}, %[[MASK]] : !u16i
// CIR:         %[[INVERTED:.*]] = cir.not %[[MASK]] : !u16i
// CIR:         cir.and %[[OVER]], %[[INVERTED]] : !u16i
// LLVM-LABEL: @align_up_narrow(
// LLVM:         %[[A:.*]] = trunc i32 %{{.*}} to i16
// LLVM:         %[[MASK:.*]] = sub i16 %[[A]], 1
// LLVM:         %[[OVER:.*]] = add i16 %{{.*}}, %[[MASK]]
// LLVM:         %[[INVERTED:.*]] = xor i16 %[[MASK]], -1
// LLVM:         and i16 %[[OVER]], %[[INVERTED]]

int align_up_int(int x) { return __builtin_align_up(x, 16); }
// CIR-LABEL: cir.func{{.*}} @align_up_int
// CIR:         %[[MASK:.*]] = cir.const #cir.int<15> : !s32i
// CIR:         %[[OVER:.*]] = cir.add %{{.*}}, %[[MASK]] : !s32i
// CIR:         %[[INVERTED:.*]] = cir.const #cir.int<-16> : !s32i
// CIR:         cir.and %[[OVER]], %[[INVERTED]] : !s32i
// LLVM-LABEL: @align_up_int(
// LLVM:         %[[OVER:.*]] = add i32 %{{.*}}, 15
// LLVM:         and i32 %[[OVER]], -16

int align_down_int(int x) { return __builtin_align_down(x, 16); }
// CIR-LABEL: cir.func{{.*}} @align_down_int
// CIR-NOT:     cir.add
// CIR:         cir.and %{{.*}}, %{{.*}} : !s32i
// LLVM-LABEL: @align_down_int(
// LLVM-NOT:     = add
// LLVM:         and i32 %{{.*}}, -16

int *align_up_ptr(int *p) { return __builtin_align_up(p, 16); }
// CIR-LABEL: cir.func{{.*}} @align_up_ptr
// CIR:         %[[BYTES:.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!s32i> -> !cir.ptr<!u8i>
// CIR:         %[[OVER:.*]] = cir.ptr_stride inbounds %[[BYTES]], %{{.*}} : (!cir.ptr<!u8i>, !u64i) -> !cir.ptr<!u8i>
// CIR:         %[[ALIGNED:.*]] = cir.ptr_mask %[[OVER]], %{{.*}} : (!cir.ptr<!u8i>, !u64i) -> !cir.ptr<!u8i>
// CIR:         cir.cast bitcast %[[ALIGNED]] : !cir.ptr<!u8i> -> !cir.ptr<!s32i>
// LLVM-LABEL: @align_up_ptr(
// LLVM:         %[[OVER:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i64 15
// LLVM:         call ptr @llvm.ptrmask.p0.i64(ptr %[[OVER]], i64 -16)

int *align_down_ptr(int *p) { return __builtin_align_down(p, 16); }
// CIR-LABEL: cir.func{{.*}} @align_down_ptr
// CIR-NOT:     cir.ptr_stride
// CIR:         cir.ptr_mask %{{.*}}, %{{.*}} : (!cir.ptr<!u8i>, !u64i) -> !cir.ptr<!u8i>
// LLVM-LABEL: @align_down_ptr(
// LLVM-NOT:     getelementptr
// LLVM:         call ptr @llvm.ptrmask.p0.i64(ptr %{{.*}}, i64 -16)
