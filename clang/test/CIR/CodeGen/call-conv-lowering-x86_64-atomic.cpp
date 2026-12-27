// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

struct AtomicBase {
  _Atomic(int) x;
};
struct AtomicDerived : AtomicBase {};

// An atomic member of a base class makes the derived class go in memory.
void atomic_base(AtomicDerived d) {}

// LLVM-LABEL: define dso_local void @_Z11atomic_base13AtomicDerived(
// LLVM-SAME: ptr noundef byval(%struct.AtomicDerived) align 8 %{{.*}})

// A reference to an atomic type is an ordinary reference.
void atomic_ref(_Atomic(int) &x) {}

// LLVM-LABEL: define dso_local void @_Z10atomic_refRU7_Atomici(
// LLVM-SAME: ptr noundef nonnull align 4 dereferenceable(4) %{{.*}})
