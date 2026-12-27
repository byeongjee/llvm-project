// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c17 -Wno-deprecated-non-prototype -ast-dump %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c17 -Wno-deprecated-non-prototype -fextend-arguments=64 -ast-dump %s | FileCheck --check-prefix=EXTEND %s

// The default argument promotions apply to the value of an atomic object like to
// the value of an object without the qualifier.

_Atomic(float) f;
_Atomic(__fp16) h;
_Atomic(double) d;
_Atomic(short) s;
_Atomic(_Bool) b;
_Atomic(int) i;

void variadic(int, ...);
void unprototyped();

void pass_float(void) { variadic(0, f); }
// CHECK-LABEL: FunctionDecl {{.*}} pass_float 'void (void)'
// CHECK:         ImplicitCastExpr {{.*}} 'double' <FloatingCast>
// CHECK-NEXT:      ImplicitCastExpr {{.*}} 'float' <AtomicToNonAtomic>
// CHECK-NEXT:        ImplicitCastExpr {{.*}} '_Atomic(float)' <LValueToRValue>

void pass_float_unprototyped(void) { unprototyped(f); }
// CHECK-LABEL: FunctionDecl {{.*}} pass_float_unprototyped 'void (void)'
// CHECK:         ImplicitCastExpr {{.*}} 'double' <FloatingCast>
// CHECK-NEXT:      ImplicitCastExpr {{.*}} 'float' <AtomicToNonAtomic>
// CHECK-NEXT:        ImplicitCastExpr {{.*}} '_Atomic(float)' <LValueToRValue>

void pass_half(void) { variadic(0, h); }
// CHECK-LABEL: FunctionDecl {{.*}} pass_half 'void (void)'
// CHECK:         ImplicitCastExpr {{.*}} 'double' <FloatingCast>
// CHECK-NEXT:      ImplicitCastExpr {{.*}} '__fp16' <AtomicToNonAtomic>
// CHECK-NEXT:        ImplicitCastExpr {{.*}} '_Atomic(__fp16)' <LValueToRValue>

void pass_double(void) { variadic(0, d); }
// CHECK-LABEL: FunctionDecl {{.*}} pass_double 'void (void)'
// CHECK:         IntegerLiteral
// CHECK-NEXT:    ImplicitCastExpr {{.*}} 'double' <AtomicToNonAtomic>

void pass_short(void) { variadic(0, s); }
// CHECK-LABEL: FunctionDecl {{.*}} pass_short 'void (void)'
// CHECK:         ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT:      ImplicitCastExpr {{.*}} 'short' <AtomicToNonAtomic>

void pass_bool(void) { variadic(0, b); }
// CHECK-LABEL: FunctionDecl {{.*}} pass_bool 'void (void)'
// CHECK:         ImplicitCastExpr {{.*}} 'int' <IntegralCast>
// CHECK-NEXT:      ImplicitCastExpr {{.*}} '_Bool' <AtomicToNonAtomic>

void pass_int(void) { variadic(0, i); }
// CHECK-LABEL: FunctionDecl {{.*}} pass_int 'void (void)'
// CHECK:         IntegerLiteral
// CHECK-NEXT:    ImplicitCastExpr {{.*}} 'int' <AtomicToNonAtomic>

// EXTEND-LABEL: FunctionDecl {{.*}} pass_int 'void (void)'
// EXTEND:         ImplicitCastExpr {{.*}} 'long long' <IntegralCast>
// EXTEND-NEXT:      ImplicitCastExpr {{.*}} 'int' <AtomicToNonAtomic>
