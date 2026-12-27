// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

int x;
int arr[4];
int f(void);

unsigned long gx = (unsigned long)&x;
// CIR: cir.global external @gx = #cir.global_view<@x> : !u64i
// LLVM: @gx = global i64 ptrtoint (ptr @x to i64), align 8

unsigned long garr2 = (unsigned long)&arr[2];
// CIR: cir.global external @garr2 = #cir.global_view<@arr, [2 : i32]> : !u64i
// LLVM: @garr2 = global i64 ptrtoint (ptr getelementptr {{.*}}(i8, ptr @arr, i64 8) to i64), align 8

unsigned long garr1_unaligned = (unsigned long)&arr[1] + 3;
// CIR: cir.global external @garr1_unaligned = #cir.global_offset<@arr, 7> : !u64i
// LLVM: @garr1_unaligned = global i64 ptrtoint (ptr getelementptr {{.*}}(i8, ptr @arr, i64 7) to i64), align 8

unsigned long gf = (unsigned long)&f;
// CIR: cir.global external @gf = #cir.global_view<@f> : !u64i
// LLVM: @gf = global i64 ptrtoint (ptr @f to i64), align 8

long arr_with_addr[] = { 1L, (long)&x };
// CIR: cir.global external @arr_with_addr =
// CIR-SAME: #cir.const_array<[#cir.int<1> : !s64i, #cir.global_view<@x> : !s64i]>
// CIR-SAME: : !cir.array<!s64i x 2>
// LLVM: @arr_with_addr = global [2 x i64] [i64 1, i64 ptrtoint (ptr @x to i64)]

long nested_with_addr[2][2] = { { (long)&x, 1L }, { 2L, 3L } };
// CIR: cir.global external @nested_with_addr =
// CIR-SAME: #cir.const_array<[#cir.global_view<@x> : !s64i, #cir.int<1> : !s64i]> : !cir.array<!s64i x 2>
// LLVM: @nested_with_addr = global [2 x [2 x i64]] {{\[\[}}2 x i64] [i64 ptrtoint (ptr @x to i64), i64 1], [2 x i64] [i64 2, i64 3]]

long arr_with_offset[] = { (long)&arr[1] + 3 };
// CIR: cir.global external @arr_with_offset =
// CIR-SAME: #cir.const_array<[#cir.global_offset<@arr, 7> : !s64i]>
// LLVM: @arr_with_offset = global [1 x i64] [i64 ptrtoint (ptr getelementptr {{.*}}(i8, ptr @arr, i64 7) to i64)]

long arr_with_offset_and_zeros[4] = { 1L, (long)&arr[1] + 3 };
// CIR: cir.global external @arr_with_offset_and_zeros =
// CIR-SAME: #cir.const_array<[#cir.int<1> : !s64i, #cir.global_offset<@arr, 7> : !s64i], trailing_zeros>
// LLVM: @arr_with_offset_and_zeros = global [4 x i64] [i64 1, i64 ptrtoint (ptr getelementptr {{.*}}(i8, ptr @arr, i64 7) to i64), i64 0, i64 0]

long nested_with_offset[2][2] = { { 1L, 2L }, { (long)&arr[1] + 3, (long)&arr } };
// CIR: cir.global external @nested_with_offset =
// CIR-SAME: #cir.const_array<[#cir.global_offset<@arr, 7> : !s64i, #cir.global_view<@arr> : !s64i]> : !cir.array<!s64i x 2>
// LLVM: @nested_with_offset = global [2 x [2 x i64]] {{\[\[}}2 x i64] [i64 1, i64 2], [2 x i64] [i64 ptrtoint (ptr getelementptr {{.*}}(i8, ptr @arr, i64 7) to i64), i64 ptrtoint (ptr @arr to i64)]]
