// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fclangir-call-conv-lowering -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s --implicit-check-not=cir.atomic_align
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fclangir-call-conv-lowering -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

// SysV has no register class for an atomic type, so a record with an atomic
// member is passed in memory at any size, and so is an atomic record or
// complex number.  An atomic scalar is passed as its value type, without the
// sign or zero extension that value type would get.

struct AtomicFloats {
  _Atomic(float) a, b;
};
struct AtomicArray {
  _Atomic(int) a[2];
};
struct Outer {
  struct AtomicFloats f;
};
union AtomicUnion {
  int i;
  _Atomic(float) f;
};
struct AtomicPtr {
  _Atomic(int) *p;
};
struct Pair {
  int a, b;
};
struct Triple {
  char c[3];
};

// The lowering removes the attributes that mark the atomic values of a
// signature, which the RUN line checks.
// CIR: cir.record_layouts = {
// CIR-SAME: AtomicArray = #cir.record_layout<{{[^>]*}}, atomic_members = [0]>
// CIR-SAME: AtomicFloats = #cir.record_layout<{{[^>]*}}, atomic_members = [0, 1]>
// CIR-SAME: AtomicPtr = #cir.record_layout<arg_passing_kind = can_pass_in_regs, has_trivial_dtor = true, record_align = 8>
// CIR-SAME: AtomicUnion = #cir.record_layout<{{[^>]*}}, atomic_members = [1]>
// CIR-SAME: Outer = #cir.record_layout<arg_passing_kind = can_pass_in_regs, has_trivial_dtor = true, record_align = 4>

void take_atomic_float(struct AtomicFloats s) {}

// CIR: cir.func {{.*}}@take_atomic_float(
// CIR-SAME: %arg0: !cir.ptr<!rec_AtomicFloats>
// CIR-SAME: llvm.align = 8 : i64
// CIR-SAME: llvm.byval = !rec_AtomicFloats
// LLVM-LABEL: define dso_local void @take_atomic_float(
// LLVM-SAME: ptr noundef byval(%struct.AtomicFloats) align 8 %{{.*}})

void take_array(struct AtomicArray s) {}

// LLVM-LABEL: define dso_local void @take_array(
// LLVM-SAME: ptr noundef byval(%struct.AtomicArray) align 8 %{{.*}})

void take_nested(struct Outer s) {}

// LLVM-LABEL: define dso_local void @take_nested(
// LLVM-SAME: ptr noundef byval(%struct.Outer) align 8 %{{.*}})

void take_union(union AtomicUnion u) {}

// LLVM-LABEL: define dso_local void @take_union(
// LLVM-SAME: ptr noundef byval(%union.AtomicUnion) align 8 %{{.*}})

// A pointer to an atomic type is an ordinary pointer.
void take_ptr_member(struct AtomicPtr s) {}

// LLVM-LABEL: define dso_local void @take_ptr_member(
// LLVM-SAME: ptr %{{[^,]*}})

struct AtomicFloats ret_atomic_float(struct AtomicFloats *p) { return *p; }

// LLVM-LABEL: define dso_local void @ret_atomic_float(
// LLVM-SAME: ptr dead_on_unwind noalias writable sret(%struct.AtomicFloats) align 4 %{{.*}}, ptr noundef %{{.*}})

void take_scalars(_Atomic(int) i, _Atomic(char) c, _Atomic(float) f) {}

// CIR: cir.func {{.*}}@take_scalars(%arg0: !s32i loc({{.*}}), %arg1: !s8i loc({{.*}}), %arg2: !cir.float loc({{.*}}))
// LLVM-LABEL: define dso_local void @take_scalars(
// LLVM-SAME: i32 %{{.*}}, i8 %{{.*}}, float %{{.*}})

_Atomic(int) ret_scalar(void) { return 0; }

// LLVM-LABEL: define dso_local i32 @ret_scalar()

// An atomic bool is passed in its memory representation, unlike a plain bool.
_Atomic(_Bool) pass_bool(_Atomic(_Bool) b, _Bool plain) { return b; }

// CIR: cir.func {{.*}}@pass_bool(%arg0: !u8i loc({{.*}}), %arg1: !cir.bool {{.*}}) -> !u8i
// LLVM-LABEL: define dso_local i8 @pass_bool(
// LLVM-SAME: i8 %{{[^,]*}}, i1 noundef %{{.*}})

void call_bool(_Atomic(_Bool) (*fn)(_Atomic(_Bool)), int x) { fn(x); }

// LLVM-LABEL: define dso_local void @call_bool(
// LLVM: call i8 %{{.*}}(i8 %{{.*}})

// A parameter is initialized like any other atomic object, which zeroes its
// padding.
void take_long_double(_Atomic(long double) f) {}

// LLVM-LABEL: define dso_local void @take_long_double(
// LLVM-SAME: x86_fp80 %[[F:.*]])
// LLVM: call void @llvm.memset.p0.i64(ptr align 16 %[[ADDR:.*]], i8 0, i64 16, i1 false)
// LLVM: store x86_fp80 %[[F]], ptr %[[ADDR]], align 16

void take_pair(_Atomic(struct Pair) p) {}

// LLVM-LABEL: define dso_local void @take_pair(
// LLVM-SAME: ptr noundef byval(%struct.Pair) align 8 %{{.*}})

// The atomic type is padded to four bytes.
void take_triple(_Atomic(struct Triple) p) {}

// LLVM-LABEL: define dso_local void @take_triple(
// LLVM-SAME: ptr noundef byval({ %struct.Triple, [1 x i8] }) align 8 %{{.*}})

void take_complex(_Atomic(_Complex float) c) {}

// LLVM-LABEL: define dso_local void @take_complex(
// LLVM-SAME: ptr noundef byval({ float, float }) align 8 %{{.*}})

void call_atomic_float(struct AtomicFloats *p) { take_atomic_float(*p); }

// LLVM-LABEL: define dso_local void @call_atomic_float(
// LLVM: call void @take_atomic_float(ptr noundef byval(%struct.AtomicFloats) align 8 %{{.*}})

// The callee is not known here, so the call itself has to say that the argument
// is atomic.
void call_indirect(void (*fn)(_Atomic(struct Pair)), struct Pair *p) { fn(*p); }

// LLVM-LABEL: define dso_local void @call_indirect(
// LLVM: call void %{{.*}}(ptr noundef byval(%struct.Pair) align 8 %{{.*}})
