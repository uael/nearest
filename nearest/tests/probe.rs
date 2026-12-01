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
  for m in [2, 3, 4, 64] {
    let right = comb(m, &Region::new(Expr::Lit(1)));
    let mut r = comb(59, &right);
    let first = (60..=1000).find(|_| {
      r = Region::new(Expr::add(&*r, &*right));
      Region::<Expr>::from_bytes(r.as_bytes().unwrap()).is_err()
    });
    out += &format!("m={m} first={first:?}\n");
  }
  panic!("PROBE\n{out}");
}
