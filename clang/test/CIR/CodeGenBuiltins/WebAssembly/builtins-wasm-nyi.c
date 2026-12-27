// RUN: %clang_cc1 -triple wasm32-unknown-unknown -target-feature +exception-handling -fclangir -emit-cir %s -o /dev/null -verify

void test_throw_rethrow(int again, void *obj) {
  if (again)
    // expected-error@+1 {{unimplemented builtin call: __builtin_wasm_rethrow}}
    __builtin_wasm_rethrow();
  // expected-error@+1 {{unimplemented builtin call: __builtin_wasm_throw}}
  __builtin_wasm_throw(0, obj);
}
