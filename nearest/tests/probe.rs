//! Temporary: which images the check stops at its limit.
#![allow(missing_docs)]

use nearest::{Near, Region, flat};

#[flat]
enum Expr {
  Lit(i64),
  Add(Near<Expr>, Near<Expr>),
}

/// `n` sums nested on the left, each with `right` as its right operand.
fn comb(n: usize, right: &Region<Expr>) -> Region<Expr> {
  let mut r = Region::new(Expr::Lit(0));
  for _ in 0..n {
    r = Region::new(Expr::add(&*r, &**right));
  }
  r
}

#[test]
fn probe() {
  let mut out = String::new();
  for m in [0, 1, 2, 3, 4, 8, 16, 32, 64, 65] {
    let right = comb(m, &Region::new(Expr::Lit(1)));
    for n in [1, 2, 8, 32, 63, 64, 65, 66, 128, 1000] {
      let r = comb(n, &right);
      let res = Region::<Expr>::from_bytes(r.as_bytes().unwrap()).err();
      out += &format!("m={m} n={n} {res:?}\n");
    }
  }
  panic!("PROBE\n{out}");
}
