// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

struct S { int a, b; };
volatile struct S g;

void assigned(struct S *p) { *p = g; }

// CIR-LABEL: cir.func{{.*}} @assigned
// CIR:         %[[G:.*]] = cir.get_global @g
// CIR:         cir.copy %[[G]] align(4) to %{{.*}} align(4) volatile

// LLVM-LABEL: define{{.*}} void @assigned
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.*}}, ptr align 4 @g, i64 8, i1 true)

struct S returned(void) { return g; }

// CIR-LABEL: cir.func{{.*}} @returned
// CIR:         %[[RET:.*]] = cir.alloca "" {{.*}}return_slot
// CIR:         %[[G:.*]] = cir.get_global @g
// CIR:         cir.copy %[[G]] align(4) to %[[RET]] align(4) volatile

// LLVM-LABEL: define{{.*}} @returned
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.*}}, ptr align 4 @g, i64 8, i1 true)

// The object is read even if the value is not used.
void discarded(void) { g; }

// CIR-LABEL: cir.func{{.*}} @discarded
// CIR:         %[[TMP:.*]] = cir.alloca "agg.tmp.ensured"
// CIR:         %[[G:.*]] = cir.get_global @g
// CIR:         cir.copy %[[G]] align(4) to %[[TMP]] align(4) volatile

// LLVM-LABEL: define{{.*}} void @discarded
// LLVM:         %[[TMP:.*]] = alloca %struct.S, align 4
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 4 %[[TMP]], ptr align 4 @g, i64 8, i1 true)

// Each arm of a conditional operator reads into its own temporary.
void discarded_conditional(int c, volatile struct S *p) { c ? *p : g; }

// CIR-LABEL: cir.func{{.*}} @discarded_conditional
// CIR:         cir.if %{{.*}} {
// CIR:           %[[TMP1:.*]] = cir.alloca "agg.tmp.ensured"
// CIR:           %[[P:.*]] = cir.load deref {{.*}} : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:           cir.copy %[[P]] align(4) to %[[TMP1]] align(4) volatile
// CIR:         } else {
// CIR:           %[[TMP2:.*]] = cir.alloca "agg.tmp.ensured"
// CIR:           %[[G:.*]] = cir.get_global @g
// CIR:           cir.copy %[[G]] align(4) to %[[TMP2]] align(4) volatile
// CIR:         }

// LLVM-LABEL: define{{.*}} void @discarded_conditional
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.*}}, ptr align 4 %{{.*}}, i64 8, i1 true)
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.*}}, ptr align 4 @g, i64 8, i1 true)

struct S make(void);

void discarded_conditional_call(int c) { c ? g : make(); }

// CIR-LABEL: cir.func{{.*}} @discarded_conditional_call
// CIR:         cir.if %{{.*}} {
// CIR:           %[[TMP:.*]] = cir.alloca "agg.tmp.ensured"
// CIR:           %[[G:.*]] = cir.get_global @g
// CIR:           cir.copy %[[G]] align(4) to %[[TMP]] align(4) volatile
// CIR:         } else {
// CIR:           cir.call @make()
// CIR:         }

// LLVM-LABEL: define{{.*}} void @discarded_conditional_call
// LLVM:         call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.*}}, ptr align 4 @g, i64 8, i1 true)
// LLVM:         call i64 @make()
