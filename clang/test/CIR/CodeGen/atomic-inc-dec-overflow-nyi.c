// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -ftrapv -fclangir -emit-cir -verify=trapv -o %t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsanitize=unsigned-integer-overflow -fclangir -emit-cir -verify=unsigned -o %t.cir %s

int inc_signed(_Atomic(int) *p) {
  return ++*p; // trapv-error {{ClangIR code gen Not Yet Implemented: inc/def overflow SOB_Trapping}}
}

unsigned inc_unsigned(_Atomic(unsigned) *p) {
  return ++*p; // unsigned-error {{ClangIR code gen Not Yet Implemented: atomic inc/dec: unsigned int overflow sanitizer}}
}
