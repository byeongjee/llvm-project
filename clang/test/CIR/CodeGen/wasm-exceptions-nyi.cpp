// RUN: %clang_cc1 -triple wasm32-unknown-unknown -target-feature +exception-handling -exception-model=wasm -fexceptions -fcxx-exceptions -fclangir -emit-llvm -verify -verify-ignore-unexpected=note -o /dev/null %s
// RUN: %clang_cc1 -triple wasm32-unknown-emscripten -fexceptions -fcxx-exceptions -fclangir -emit-llvm -o %t-cir.ll %s
// RUN: FileCheck --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple wasm32-unknown-emscripten -fexceptions -fcxx-exceptions -emit-llvm -o %t.ll %s
// RUN: FileCheck --input-file=%t.ll %s

// The WebAssembly exception model needs funclets, which are not implemented.
// Without it, exceptions use the same landing pads as on other Itanium targets.

void may_throw();

int catch_int() {
  // expected-error@+1 {{EH ABI lowering is not yet implemented for WebAssembly exceptions}}
  try {
    may_throw();
  } catch (int e) {
    return e;
  }
  return 0;
}

// CHECK-LABEL: define {{.*}}i32 @_Z9catch_intv() {{.*}}personality ptr @__gxx_personality_v0
// CHECK:         invoke void @_Z9may_throwv()
// CHECK:         landingpad { ptr, i32 }
// CHECK-NEXT:      catch ptr @_ZTIi
