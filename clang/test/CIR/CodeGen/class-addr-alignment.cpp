// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

struct A { long a; };
struct B { long b; };
struct alignas(16) Derived : A, B { long c; };

// A base at a non-zero offset is less aligned than the derived object.
void storeSecondBase(Derived *d) { d->b = 0; }

// CIR-LABEL: cir.func {{.*}} @_Z15storeSecondBaseP7Derived(
// CIR:         %[[BASE:.*]] = cir.base_class_addr nonnull %{{.*}} [8] : !cir.ptr<!rec_Derived> -> !cir.ptr<!rec_B>
// CIR:         %[[FIELD:.*]] = cir.get_member %[[BASE]][0] {name = "b"}
// CIR:         cir.store align(8) %{{.*}}, %[[FIELD]]

// LLVM-LABEL: define {{.*}}void @_Z15storeSecondBaseP7Derived(
// LLVM:         store i64 0, ptr %{{.*}}, align 8

void storeFirstBase(Derived *d) { d->a = 0; }

// CIR-LABEL: cir.func {{.*}} @_Z14storeFirstBaseP7Derived(
// CIR:         %[[BASE:.*]] = cir.base_class_addr nonnull %{{.*}} [0] : !cir.ptr<!rec_Derived> -> !cir.ptr<!rec_A>
// CIR:         %[[FIELD:.*]] = cir.get_member %[[BASE]][0] {name = "a"}
// CIR:         cir.store align(16) %{{.*}}, %[[FIELD]]

// LLVM-LABEL: define {{.*}}void @_Z14storeFirstBaseP7Derived(
// LLVM:         store i64 0, ptr %{{.*}}, align 16

struct Plain : A, B {};
typedef B AlignedB __attribute__((aligned(16)));

// An overaligned base doesn't make the derived object overaligned.
void storeDerived(AlignedB *b) { static_cast<Plain &>(*b).a = 0; }

// CIR-LABEL: cir.func {{.*}} @_Z12storeDerivedP1B(
// CIR:         %[[DERIVED:.*]] = cir.derived_class_addr nonnull %{{.*}} [8] : !cir.ptr<!rec_B> -> !cir.ptr<!rec_Plain>
// CIR:         %[[BASE:.*]] = cir.base_class_addr nonnull %[[DERIVED]] [0] : !cir.ptr<!rec_Plain> -> !cir.ptr<!rec_A>
// CIR:         %[[FIELD:.*]] = cir.get_member %[[BASE]][0] {name = "a"}
// CIR:         cir.store align(8) %{{.*}}, %[[FIELD]]

// LLVM-LABEL: define {{.*}}void @_Z12storeDerivedP1B(
// LLVM:         store i64 0, ptr %{{.*}}, align 8

// The derived object can be more aligned than its base.
void storeAlignedDerived(B *b) { static_cast<Derived *>(b)->a = 0; }

// CIR-LABEL: cir.func {{.*}} @_Z19storeAlignedDerivedP1B(
// CIR:         cir.derived_class_addr %{{.*}} [8] : !cir.ptr<!rec_B> -> !cir.ptr<!rec_Derived>
// CIR:         cir.store align(16) %{{.*}}, %{{.*}} : !s64i, !cir.ptr<!s64i>

// LLVM-LABEL: define {{.*}}void @_Z19storeAlignedDerivedP1B(
// LLVM:         store i64 0, ptr %{{.*}}, align 16
