// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir %s -verify -emit-cir -o -

typedef _Bool vbool4 __attribute__((ext_vector_type(4)));

void test_bool_count_zeros(_Bool a, vbool4 va) {
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: elementwise clzg/ctzg on a boolean operand}}
  (void)__builtin_elementwise_clzg(a);
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: elementwise clzg/ctzg on a boolean operand}}
  (void)__builtin_elementwise_ctzg(a);
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: elementwise clzg/ctzg on a boolean operand}}
  (void)__builtin_elementwise_clzg(va);
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: elementwise clzg/ctzg on a boolean operand}}
  (void)__builtin_elementwise_ctzg(va, va);
}
