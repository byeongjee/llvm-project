// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -verify -o %t.cir %s

typedef _Bool bool8 __attribute__((ext_vector_type(8)));

// expected-error@*:* {{ClangIR code gen Not Yet Implemented: passing or returning an atomic vector of bools}}
void bool_vector(_Atomic(bool8) v) {}
