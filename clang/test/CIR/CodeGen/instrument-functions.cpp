// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -finstrument-functions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: FileCheck --check-prefix=CIR-INIT --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -finstrument-functions -disable-llvm-passes -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -finstrument-functions -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -finstrument-functions-after-inlining -fclangir -emit-cir %s -o %t-inlined.cir
// RUN: FileCheck --check-prefix=CIR-INLINED --input-file=%t-inlined.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -finstrument-functions-after-inlining -disable-llvm-passes -fclangir -emit-llvm %s -o %t-inlined-cir.ll
// RUN: FileCheck --check-prefix=LLVM-INLINED --input-file=%t-inlined-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -finstrument-functions-after-inlining -disable-llvm-passes -emit-llvm %s -o %t-inlined.ll
// RUN: FileCheck --check-prefix=LLVM-INLINED --input-file=%t-inlined.ll %s

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -finstrument-function-entry-bare -fclangir -emit-cir %s -o %t-bare.cir
// RUN: FileCheck --check-prefix=CIR-BARE --input-file=%t-bare.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -finstrument-function-entry-bare -disable-llvm-passes -fclangir -emit-llvm %s -o %t-bare-cir.ll
// RUN: FileCheck --check-prefix=LLVM-BARE --input-file=%t-bare-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -finstrument-function-entry-bare -disable-llvm-passes -emit-llvm %s -o %t-bare.ll
// RUN: FileCheck --check-prefix=LLVM-BARE --input-file=%t-bare.ll %s

extern "C" int instrumented(int x) { return x; }

// CIR: cir.func{{.*}} @instrumented(
// CIR-SAME: "cir.instrument-function-entry" = "__cyg_profile_func_enter"
// CIR-SAME: "cir.instrument-function-exit" = "__cyg_profile_func_exit"

// CIR-INLINED: cir.func{{.*}} @instrumented(
// CIR-INLINED-SAME: "cir.instrument-function-entry-inlined" = "__cyg_profile_func_enter"
// CIR-INLINED-SAME: "cir.instrument-function-exit-inlined" = "__cyg_profile_func_exit"

// CIR-BARE: cir.func{{.*}} @instrumented(
// CIR-BARE-SAME: "cir.instrument-function-entry-inlined" = "__cyg_profile_func_enter_bare"

// LLVM: define{{.*}} i32 @instrumented({{.*}} #[[ATTR:[0-9]+]]
// LLVM-INLINED: define{{.*}} i32 @instrumented({{.*}} #[[ATTR:[0-9]+]]
// LLVM-BARE: define{{.*}} i32 @instrumented({{.*}} #[[ATTR:[0-9]+]]

extern "C" __attribute__((no_instrument_function)) int excluded(int x) {
  return x;
}

// CIR: cir.func{{.*}} @excluded(
// CIR-NOT: cir.instrument-function
// CIR-INLINED: cir.func{{.*}} @excluded(
// CIR-INLINED-NOT: cir.instrument-function
// CIR-BARE: cir.func{{.*}} @excluded(
// CIR-BARE-NOT: cir.instrument-function

// LLVM: define{{.*}} i32 @excluded({{.*}} #[[EXCLUDED_ATTR:[0-9]+]]
// LLVM-INLINED: define{{.*}} i32 @excluded({{.*}} #[[EXCLUDED_ATTR:[0-9]+]]
// LLVM-BARE: define{{.*}} i32 @excluded({{.*}} #[[EXCLUDED_ATTR:[0-9]+]]

// The function that initializes a global has no declaration of its own, so it is
// not instrumented.
int global = instrumented(1);

// CIR-INIT: cir.func{{.*}} @__cxx_global_var_init()
// CIR-INIT-NOT: cir.instrument-function
// CIR-INIT: cir.return

// LLVM: attributes #[[ATTR]] = {
// LLVM-SAME: "instrument-function-entry"="__cyg_profile_func_enter"
// LLVM-SAME: "instrument-function-exit"="__cyg_profile_func_exit"
// LLVM: attributes #[[EXCLUDED_ATTR]] = {
// LLVM-NOT: "instrument-function

// LLVM-INLINED: attributes #[[ATTR]] = {
// LLVM-INLINED-SAME: "instrument-function-entry-inlined"="__cyg_profile_func_enter"
// LLVM-INLINED-SAME: "instrument-function-exit-inlined"="__cyg_profile_func_exit"
// LLVM-INLINED: attributes #[[EXCLUDED_ATTR]] = {
// LLVM-INLINED-NOT: "instrument-function

// LLVM-BARE: attributes #[[ATTR]] = {
// LLVM-BARE-NOT: "instrument-function-exit
// LLVM-BARE-SAME: "instrument-function-entry-inlined"="__cyg_profile_func_enter_bare"
// LLVM-BARE: attributes #[[EXCLUDED_ATTR]] = {
// LLVM-BARE-NOT: "instrument-function
