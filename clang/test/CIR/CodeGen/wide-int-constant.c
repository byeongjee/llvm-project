// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

const struct { unsigned __int128 u; __int128 s; } g = {
    (unsigned __int128)1 << 100, -((__int128)1 << 100)};

void wide_unsigned(unsigned __int128 *p) { *p = g.u; }
// CIR-LABEL: cir.func{{.*}} @wide_unsigned
// CIR:         cir.const #cir.int<1267650600228229401496703205376> : !u128i

// LLVM-LABEL: define{{.*}} void @wide_unsigned(
// LLVM:         store i128 1267650600228229401496703205376, ptr

void wide_signed(__int128 *p) { *p = g.s; }
// CIR-LABEL: cir.func{{.*}} @wide_signed
// CIR:         cir.const #cir.int<-1267650600228229401496703205376> : !s128i

// LLVM-LABEL: define{{.*}} void @wide_signed(
// LLVM:         store i128 -1267650600228229401496703205376, ptr
