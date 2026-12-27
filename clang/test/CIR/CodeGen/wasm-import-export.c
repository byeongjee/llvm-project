// RUN: %clang_cc1 -triple wasm32-unknown-unknown -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

#define WASM_VAR __attribute__((address_space(1)))
#define IMPORT(module, name)                                                   \
  __attribute__((import_module(module), import_name(name)))
#define EXPORT(name) __attribute__((export_name(name)))

// Globals.

extern const int WASM_VAR imported_g IMPORT("js", "global_g");
int get_imported_g(void) { return imported_g; }
// CIR-DAG: cir.global {{.*}}target_address_space(1) @imported_g : !s32i {{.*}}"cir.wasm-import-module" = "js", "cir.wasm-import-name" = "global_g"
// LLVM-DAG: @imported_g = external addrspace(1) constant i32, align 4 #[[IMPORTED_G:[0-9]+]]

// A definition after a declaration with import attributes is not an import.
extern const int WASM_VAR defined_g IMPORT("js", "global_def");
const int WASM_VAR defined_g = 99;
// CIR-DAG: cir.global {{.*}}target_address_space(1) @defined_g = #cir.int<99> : !s32i align(4) loc(
// LLVM-DAG: @defined_g = addrspace(1) constant i32 99, align 4{{$}}

int WASM_VAR exported_g EXPORT("global_e") = 42;
// CIR-DAG: cir.global {{.*}}target_address_space(1) @exported_g = #cir.int<42> : !s32i {{.*}}"cir.wasm-export-name" = "global_e"
// LLVM-DAG: @exported_g = addrspace(1) global i32 42, align 4 #[[EXPORTED_G:[0-9]+]]

int exported_mem EXPORT("mem_e") = 100;
// CIR-DAG: cir.global {{.*}}@exported_mem = #cir.int<100> : !s32i {{.*}}"cir.wasm-export-name" = "mem_e"
// LLVM-DAG: @exported_mem = global i32 100, align 4 #[[EXPORTED_MEM:[0-9]+]]

// Functions.

void imported_fn(void) IMPORT("env", "fn");
void imported_module_only(void) __attribute__((import_module("env2")));
void imported_name_only(void) __attribute__((import_name("fn2")));
void call(void) {
  imported_fn();
  imported_module_only();
  imported_name_only();
}
// CIR-DAG: cir.func {{.*}}@imported_fn(){{.*}}"cir.wasm-import-module" = "env", "cir.wasm-import-name" = "fn"
// CIR-DAG: cir.func {{.*}}@imported_module_only(){{.*}}"cir.wasm-import-module" = "env2"
// CIR-DAG: cir.func {{.*}}@imported_name_only(){{.*}}"cir.wasm-import-name" = "fn2"
// LLVM-DAG: declare void @imported_fn() #[[IMPORTED_FN:[0-9]+]]
// LLVM-DAG: declare void @imported_module_only() #[[IMPORTED_MODULE_ONLY:[0-9]+]]
// LLVM-DAG: declare void @imported_name_only() #[[IMPORTED_NAME_ONLY:[0-9]+]]

int exported_fn(void) EXPORT("fn_e");
int exported_fn(void) { return 43; }
// CIR-DAG: cir.func {{.*}}@exported_fn(){{.*}}"cir.wasm-export-name" = "fn_e"
// LLVM-DAG: define {{.*}}i32 @exported_fn() #[[EXPORTED_FN:[0-9]+]]

// LLVM-DAG: attributes #[[IMPORTED_G]] = { "wasm-import-module"="js" "wasm-import-name"="global_g" }
// LLVM-DAG: attributes #[[EXPORTED_G]] = { "wasm-export-name"="global_e" }
// LLVM-DAG: attributes #[[EXPORTED_MEM]] = { "wasm-export-name"="mem_e" }
// LLVM-DAG: attributes #[[IMPORTED_FN]] = { {{.*}}"wasm-import-module"="env" "wasm-import-name"="fn"
// LLVM-DAG: attributes #[[IMPORTED_MODULE_ONLY]] = { {{.*}}"wasm-import-module"="env2"
// LLVM-DAG: attributes #[[IMPORTED_NAME_ONLY]] = { {{.*}}"wasm-import-name"="fn2"
// LLVM-DAG: attributes #[[EXPORTED_FN]] = { {{.*}}"wasm-export-name"="fn_e"
