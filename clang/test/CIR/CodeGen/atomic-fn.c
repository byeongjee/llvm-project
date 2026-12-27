// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fno-clangir-call-conv-lowering -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple wasm32-unknown-wasi -fclangir -emit-cir %s -o %t-wasm.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t-wasm.cir %s
// RUN: %clang_cc1 -triple wasm32-unknown-wasi -fclangir -emit-llvm %s -o %t-wasm-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-wasm-cir.ll %s
// RUN: %clang_cc1 -triple wasm32-unknown-wasi -emit-llvm %s -o %t-wasm.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-wasm.ll %s

// An atomic parameter or result has the CIR type of its value.  The signature
// and the calls carry the alignment of the atomic type, from which the
// calling-convention lowering of a target can tell that the value is atomic.

struct Pair {
  int a, b;
};
struct Triple {
  char c[3];
};
struct HasAtomic {
  _Atomic(int) x;
};

// CIR-DAG: !rec_anon_struct = !cir.struct<{data !rec_Triple, pad !cir.array<!s8i x 1>}>
// CIR-DAG: HasAtomic = #cir.record_layout<{{[^>]*}}, atomic_members = [0]>

_Atomic(int) scalar(_Atomic(int) x) { return x; }

// CIR: cir.func {{.*}}@scalar(%arg0: !s32i {cir.atomic_align = 4 : i64}{{.*}}) -> (!s32i {cir.atomic_align = 4 : i64})
// LLVM: define {{.*}}i32 @scalar(i32 %{{.*}})

int narrow(_Atomic(signed char) c) { return c; }

// CIR: cir.func {{.*}}@narrow(%arg0: !s8i {cir.atomic_align = 1 : i64}{{.*}}) -> !s32i
// LLVM: define {{.*}}i32 @narrow(i8 %{{.*}})

// The atomic type is more aligned than the struct.
void aggregate(_Atomic(struct Pair) p) {}

// CIR: cir.func {{.*}}@aggregate(%arg0: !rec_Pair {cir.atomic_align = 8 : i64}

// The atomic type is larger than the struct.
void padded(_Atomic(struct Triple) t) {}

// CIR: cir.func {{.*}}@padded(%arg0: !rec_anon_struct {cir.atomic_align = 4 : i64}

// The record's layout tells that its member is atomic.
void record(struct HasAtomic s) {}

// CIR: cir.func {{.*}}@record(%arg0: !rec_HasAtomic loc(

// A pointer to an atomic type is an ordinary pointer, and an array parameter
// is a pointer.
void pointer(_Atomic(int) *p, _Atomic(int) a[2]) {}

// CIR: cir.func {{.*}}@pointer(%arg0: !cir.ptr<!s32i> {llvm.noundef}{{.*}}, %arg1: !cir.ptr<!s32i> {llvm.noundef}

void call(int x) { scalar(x); }

// CIR: cir.func {{.*}}@call(
// CIR: cir.call @scalar(%{{.*}}) : (!s32i {cir.atomic_align = 4 : i64}) -> (!s32i {cir.atomic_align = 4 : i64})
// LLVM: define {{.*}}void @call(
// LLVM: call i32 @scalar(i32 %{{.*}})

// An atomic bool is passed as an integer that holds its memory representation,
// since an ABI extends a bool but not an atomic object.
_Atomic(_Bool) boolean(_Atomic(_Bool) b) { return b; }

// CIR: cir.func {{.*}}@boolean(%[[B:.*]]: !u8i {cir.atomic_align = 1 : i64}{{.*}}) -> (!u8i {cir.atomic_align = 1 : i64})
// CIR: %[[ADDR:.*]] = cir.alloca "b" {{.*}} : !cir.ptr<!cir.bool>
// CIR: %[[VAL:.*]] = cir.cast int_to_bool %[[B]] : !u8i -> !cir.bool
// CIR: cir.store {{.*}}%[[VAL]], %[[ADDR]] : !cir.bool, !cir.ptr<!cir.bool>
// CIR: %[[RET:.*]] = cir.load %{{.*}} : !cir.ptr<!cir.bool>, !cir.bool
// CIR: %[[RET_INT:.*]] = cir.cast bool_to_int %[[RET]] : !cir.bool -> !u8i
// CIR: cir.return %[[RET_INT]] : !u8i
// LLVM: define {{.*}}i8 @boolean(i8 %{{.*}})

void call_boolean(int x) {
  _Atomic(_Bool) b = boolean(x);
}

// CIR: cir.func {{.*}}@call_boolean(
// CIR: %[[ARG:.*]] = cir.cast bool_to_int %{{.*}} : !cir.bool -> !u8i
// CIR: %[[RES:.*]] = cir.call @boolean(%[[ARG]]) : (!u8i {cir.atomic_align = 1 : i64}) -> (!u8i {cir.atomic_align = 1 : i64})
// CIR: cir.cast int_to_bool %[[RES]] : !u8i -> !cir.bool
// LLVM: define {{.*}}void @call_boolean(
// LLVM: call i8 @boolean(i8 %{{.*}})

// A plain bool is still a bool.
_Bool plain_boolean(_Bool b) { return b; }

// CIR: cir.func {{.*}}@plain_boolean(%{{.*}}: !cir.bool {{.*}}) -> !cir.bool
