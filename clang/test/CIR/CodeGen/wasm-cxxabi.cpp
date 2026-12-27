// RUN: %clang_cc1 -triple wasm32-unknown-unknown -std=c++17 -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-cxxabi-lowering %s -o %t.cir 2> %t-before.cir
// RUN: FileCheck --check-prefix=CIR-BEFORE --input-file=%t-before.cir %s
// RUN: FileCheck --check-prefix=CIR-AFTER --input-file=%t.cir %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -std=c++17 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM -DPTRINT=i32 --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -std=c++17 -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM -DPTRINT=i32 --input-file=%t.ll %s
// RUN: %clang_cc1 -triple wasm64-unknown-unknown -std=c++17 -fclangir -emit-llvm %s -o %t-cir64.ll
// RUN: FileCheck --check-prefix=LLVM -DPTRINT=i64 --input-file=%t-cir64.ll %s
// RUN: %clang_cc1 -triple wasm64-unknown-unknown -std=c++17 -emit-llvm %s -o %t64.ll
// RUN: FileCheck --check-prefix=LLVM -DPTRINT=i64 --input-file=%t64.ll %s

struct Foo {
  Foo();
  ~Foo();
  void m1(int);
  virtual void m2(int);
};

// The static local guard (see static_local below) is as wide as a pointer.
// LLVM-DAG: @_ZGVZ12static_localvE1a = internal global [[PTRINT]] 0

// Non-virtual: {function pointer, adjustment}.
void (Foo::*m1_ptr)(int) = &Foo::m1;
// CIR-BEFORE: cir.global external @m1_ptr = #cir.method<@_ZN3Foo2m1Ei>
// CIR-AFTER: cir.global external @m1_ptr = #cir.const_record<{#cir.global_view<@_ZN3Foo2m1Ei> : !s32i, #cir.int<0> : !s32i}>
// LLVM-DAG: @m1_ptr = global { [[PTRINT]], [[PTRINT]] } { [[PTRINT]] ptrtoint (ptr @_ZN3Foo2m1Ei to [[PTRINT]]), [[PTRINT]] 0 }

// Virtual: {vtable offset, adjustment | 1}.
void (Foo::*m2_ptr)(int) = &Foo::m2;
// CIR-BEFORE: cir.global external @m2_ptr = #cir.method<vtable_index = 0>
// CIR-AFTER: cir.global external @m2_ptr = #cir.const_record<{#cir.int<0> : !s32i, #cir.int<1> : !s32i}>
// LLVM-DAG: @m2_ptr = global { [[PTRINT]], [[PTRINT]] } { [[PTRINT]] 0, [[PTRINT]] 1 }

void call_local(Foo *f) {
  void (Foo::*p)(int) = &Foo::m2;
  (f->*p)(1);
}

// The ARM-style representation shifts the adjustment right by one, and tests
// the low bit of the adjustment (not of the function pointer field).
// LLVM: define {{.*}}void @_Z10call_localP3Foo(
// LLVM:   %[[ADJ:.*]] = extractvalue { [[PTRINT]], [[PTRINT]] } {{.*}}, 1
// LLVM:   ashr [[PTRINT]] %[[ADJ]], 1
// LLVM:   and [[PTRINT]] %[[ADJ]], 1

int bar();

// Static local guards follow the ARM rule that only bit 0 is significant.
void static_local() {
  static int a = bar();
}

// LLVM: define {{.*}}void @_Z12static_localv()
// LLVM:   %[[GUARD:.*]] = load atomic i8, ptr @_ZGVZ12static_localvE1a acquire
// LLVM:   %[[BIT0:.*]] = and i8 %[[GUARD]], 1
// LLVM:   icmp eq i8 %[[BIT0]], 0
// LLVM:   call i32 @__cxa_guard_acquire(ptr @_ZGVZ12static_localvE1a)

// Constructors and destructors return `this`.
void ctor_dtor() {
  Foo f;
}

// CIR-AFTER: cir.func {{.*}}@_Z9ctor_dtorv()
// CIR-AFTER:   cir.call @_ZN3FooC1Ev({{.*}}) : ({{.*}}) -> (!cir.ptr<!rec_Foo> {llvm.noundef})
// CIR-AFTER:   cir.call @_ZN3FooD1Ev({{.*}}) nothrow : ({{.*}}) -> (!cir.ptr<!rec_Foo> {llvm.noundef})

// LLVM: define {{.*}}void @_Z9ctor_dtorv()
// LLVM:   call noundef ptr @_ZN3FooC1Ev(ptr
// LLVM:   call noundef ptr @_ZN3FooD1Ev(ptr
