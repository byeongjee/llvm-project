// RUN: %clang_cc1 -std=c++17 -triple wasm32-unknown-unknown -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -std=c++17 -triple wasm32-unknown-unknown -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefixes=LLVM,LLVMCIR --implicit-check-not='@__cxa_atexit(ptr @_ZN3FooD1Ev'
// RUN: %clang_cc1 -std=c++17 -triple wasm32-unknown-unknown -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=LLVM,OGCG --implicit-check-not='@__cxa_atexit(ptr @_ZN3FooD1Ev'

// WebAssembly destructors return `this`, so their signature differs from the
// one __cxa_atexit calls, and an indirect call with the wrong signature traps.
// They have to be registered through a helper that returns void.

struct Foo {
  ~Foo();
};

Foo global;

// CIR: cir.global external @global = #cir.zero : !rec_Foo
// CIR: cir.func internal private @__cxx_global_array_dtor(%[[ARG:.*]]: !cir.ptr<!void> {{.*}})
// CIR:   %[[THIS:.*]] = cir.cast bitcast %[[ARG]] : !cir.ptr<!void> -> !cir.ptr<!rec_Foo>
// CIR:   cir.call @_ZN3FooD1Ev(%[[THIS]]) : (!cir.ptr<!rec_Foo>) -> !cir.ptr<!rec_Foo>
// CIR:   cir.return
// CIR: cir.func internal private @__cxx_global_var_init()
// CIR:   %[[GLOBAL:.*]] = cir.get_global @global : !cir.ptr<!rec_Foo>
// CIR:   %[[HELPER:.*]] = cir.get_global @__cxx_global_array_dtor : !cir.ptr<!cir.func<(!cir.ptr<!void>)>>
// CIR:   cir.call @__cxa_atexit(

// The helper takes the address of the variable as its argument in CIR, and uses
// the global directly in classic codegen.
// LLVMCIR-DAG: call i32 @__cxa_atexit(ptr @__cxx_global_array_dtor, ptr @global, ptr @__dso_handle)
// OGCG-DAG: call i32 @__cxa_atexit(ptr @__cxx_global_array_dtor, ptr null, ptr @__dso_handle)
// OGCG-DAG: call noundef ptr @_ZN3FooD1Ev(ptr {{.*}}@global)

// The same holds for temporaries that are lifetime-extended by a reference with
// static storage duration.
const Foo &global_ref = Foo();

// LLVM-DAG: call i32 @__cxa_atexit(ptr @__cxx_global_array_dtor.{{[0-9]+}}, ptr null, ptr @__dso_handle)
// LLVM-DAG: call {{.*}}ptr @_ZN3FooD1Ev(ptr {{.*}}@_ZGR10global_ref_)
