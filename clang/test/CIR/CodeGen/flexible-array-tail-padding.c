// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVMCIR --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM,OGCG --input-file=%t.ll %s

// The array starts in the tail padding that follows the bit-field.
struct Bits { unsigned a : 4; char d[]; };
// CIR-DAG: !rec_Bits = !cir.struct<"Bits" {{.*}}data !cir.array<!s8i x 0>, pad !cir.array<!u8i x 3>}>

struct Bits shorter = {5, {1, 2}};
// CIR-DAG:     cir.global external @shorter = #cir.const_record<{#cir.int<5> : !u8i, #cir.const_array<[#cir.int<1> : !s8i, #cir.int<2> : !s8i]> : !cir.array<!s8i x 2>}> : !rec_Bits
// LLVMCIR-DAG: @shorter = global { i8, [2 x i8], [1 x i8] } { i8 5, [2 x i8] c"\01\02", [1 x i8] zeroinitializer }, align 4
// OGCG-DAG:    @shorter = global { i8, [2 x i8], i8 } { i8 5, [2 x i8] c"\01\02", i8 0 }, align 4

struct Bits longer = {5, {1, 2, 3, 4, 5, 6}};
// CIR-DAG:  cir.global external @longer = #cir.const_record<{#cir.int<5> : !u8i, #cir.const_array<{{.*}}> : !cir.array<!s8i x 6>}> : !rec_Bits
// LLVM-DAG: @longer = global { i8, [6 x i8] } { i8 5, [6 x i8] c"\01\02\03\04\05\06" }, align 4

struct Bits zeros = {0, {0, 0, 0, 0, 0, 0}};
// CIR-DAG:  cir.global external @zeros = #cir.const_record<{#cir.int<0> : !u8i, #cir.zero : !cir.array<!s8i x 6>}> : !rec_Bits
// LLVM-DAG: @zeros = global { i8, [6 x i8] } zeroinitializer, align 4

struct Bits without_array = {5};
// CIR-DAG:  cir.global external @without_array = #cir.const_record<{#cir.int<5> : !u8i, #cir.zero : !cir.array<!s8i x 0>, #cir.zero : !cir.array<!u8i x 3>}> : !rec_Bits
// LLVM-DAG: @without_array = global %struct.Bits { i8 5, [0 x i8] zeroinitializer, [3 x i8] zeroinitializer }, align 4

// The type has no member for the tail padding, since it follows from the
// alignment of the integer.
struct Tail { int n; char c; char d[]; };

struct Tail within = {1, 2, {3}};
// LLVM-DAG: @within = global { i32, i8, [1 x i8], [2 x i8] } { i32 1, i8 2, [1 x i8] c"\03", [2 x i8] zeroinitializer }, align 4

struct Tail beyond = {1, 2, {3, 4, 5, 6, 7}};
// LLVM-DAG: @beyond = global <{ i32, i8, [5 x i8] }> <{ i32 1, i8 2, [5 x i8] c"\03\04\05\06\07" }>, align 4
