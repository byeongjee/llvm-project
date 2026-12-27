// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -verify %s

// An indirect goto with an active destructor cleanup is not implemented.
struct Temporary {
  ~Temporary();
};
int consume(const Temporary &, int);

int f(void *p) {
  return consume(Temporary(), ({
                   // expected-error@+1 {{indirect goto with active cleanup}}
                   goto *p;
                   1;
                 }));
target:
  p = &&target;
  return 0;
}
