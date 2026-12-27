// RUN: %clang_cc1 -triple wasm32-unknown-unknown -std=c17 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -std=c17 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -std=c17 -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

// Only the declaration without a prototype is marked. A definition has a known
// signature even when it is written without a prototype.

int foo();

int bar(int a) { return foo(); }

int baz() { return foo(); }

// CIR-NOT: "no-prototype"
// CIR: cir.func {{.*}}@foo(...) -> {{.*}}"no-prototype"
// CIR-NOT: "no-prototype"

// LLVM: declare i32 @foo(...) #[[FOO:[0-9]+]]
// LLVM-NOT: "no-prototype"
// LLVM: attributes #[[FOO]] = { {{.*}}"no-prototype"
// LLVM-NOT: "no-prototype"
