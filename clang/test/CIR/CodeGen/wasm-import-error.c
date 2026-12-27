// RUN: %clang_cc1 -triple wasm32-unknown-unknown -fclangir -emit-cir -o /dev/null -verify=fun -DTEST_FUN %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -fclangir -emit-cir -o /dev/null -Wno-extern-initializer -verify=var -DTEST_VAR %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -fclangir -emit-cir -o /dev/null -verify=addrspace -DTEST_ADDRSPACE %s

#ifdef TEST_FUN
void defined_fn(void) __attribute__((import_module("js"))) {} // fun-error {{import attribute cannot be applied to a definition}}
#endif

#ifdef TEST_VAR
extern const int __attribute__((address_space(1))) defined_g
    __attribute__((import_module("js"))) = 42; // var-error {{import attribute cannot be applied to a definition}}
#endif

#ifdef TEST_ADDRSPACE
extern const int memory_g
    __attribute__((import_module("js"))); // addrspace-error {{import attribute cannot be applied to a non-wasm-variable global}}

int get_val(void) { return memory_g; }
#endif
