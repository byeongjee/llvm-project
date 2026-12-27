// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -pg -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: FileCheck --check-prefix=CIR-INIT --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -pg -disable-llvm-passes -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: FileCheck --check-prefix=LLVM-INIT --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -pg -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s
// RUN: FileCheck --check-prefix=LLVM-INIT --input-file=%t.ll %s

// The name of the function depends on the target.
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -pg -fclangir -emit-cir %s -o %t-aarch64.cir
// RUN: FileCheck --check-prefix=CIR-AARCH64 --input-file=%t-aarch64.cir %s

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -pg -mfentry -mnop-mcount -mrecord-mcount -fclangir -emit-cir %s -o %t-fentry.cir
// RUN: FileCheck --check-prefix=CIR-FENTRY --input-file=%t-fentry.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -pg -mfentry -mnop-mcount -mrecord-mcount -disable-llvm-passes -fclangir -emit-llvm %s -o %t-fentry-cir.ll
// RUN: FileCheck --check-prefix=LLVM-FENTRY --input-file=%t-fentry-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -pg -mfentry -mnop-mcount -mrecord-mcount -disable-llvm-passes -emit-llvm %s -o %t-fentry.ll
// RUN: FileCheck --check-prefix=LLVM-FENTRY --input-file=%t-fentry.ll %s

// RUN: not %clang_cc1 -triple x86_64-unknown-linux-gnu -pg -mnop-mcount -mrecord-mcount -fclangir -emit-cir %s -o /dev/null 2>&1 | FileCheck --check-prefix=ERROR %s

// ERROR: error: option '-mnop-mcount' cannot be specified without '-mfentry'
// ERROR: error: option '-mrecord-mcount' cannot be specified without '-mfentry'

extern "C" int profiled(int x) { return x; }

// CIR: cir.func{{.*}} @profiled(
// CIR-SAME: "cir.instrument-function-entry-inlined" = "mcount"

// CIR-AARCH64: cir.func{{.*}} @profiled(
// CIR-AARCH64-SAME: "cir.instrument-function-entry-inlined" = "_mcount"

// CIR-FENTRY: cir.func{{.*}} @profiled(
// CIR-FENTRY-NOT: "cir.instrument-function-entry-inlined"
// CIR-FENTRY-SAME: "cir.fentry-call" = "true"
// CIR-FENTRY-SAME: "cir.mnop-mcount" = ""
// CIR-FENTRY-SAME: "cir.mrecord-mcount" = ""

// LLVM: define{{.*}} i32 @profiled({{.*}} #[[ATTR:[0-9]+]]
// LLVM-FENTRY: define{{.*}} i32 @profiled({{.*}} #[[ATTR:[0-9]+]]

extern "C" __attribute__((no_instrument_function)) int excluded(int x) {
  return x;
}

// CIR: cir.func{{.*}} @excluded(
// CIR-NOT: mcount
// CIR: cir.return

// LLVM: define{{.*}} i32 @excluded({{.*}} #[[EXCLUDED_ATTR:[0-9]+]]

// The functions that initialize globals are profiled too.
int global = profiled(1);

// CIR-INIT: cir.func{{.*}} @__cxx_global_var_init()
// CIR-INIT-SAME: "cir.instrument-function-entry-inlined" = "mcount"
// CIR-INIT: cir.func{{.*}} @_GLOBAL__sub_I_mcount.cpp()
// CIR-INIT-SAME: "cir.instrument-function-entry-inlined" = "mcount"

// LLVM-INIT: define internal void @__cxx_global_var_init(){{.*}} #[[INIT_ATTR:[0-9]+]]
// LLVM-INIT: define internal void @_GLOBAL__sub_I_mcount.cpp(){{.*}} #[[INIT_ATTR]]
// LLVM-INIT: attributes #[[INIT_ATTR]] = {{.*}}"instrument-function-entry-inlined"="mcount"

// LLVM: attributes #[[ATTR]] = {{.*}}"instrument-function-entry-inlined"="mcount"
// LLVM: attributes #[[EXCLUDED_ATTR]] = {
// LLVM-NOT: "mcount"
// LLVM-SAME: }

// LLVM-FENTRY: attributes #[[ATTR]] = {
// LLVM-FENTRY-NOT: "instrument-function-entry-inlined"
// LLVM-FENTRY-SAME: "fentry-call"="true"
// LLVM-FENTRY-SAME: "mnop-mcount"
// LLVM-FENTRY-SAME: "mrecord-mcount"
