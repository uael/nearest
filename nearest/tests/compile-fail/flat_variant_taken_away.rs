//! The tags that `#[flat]` writes are those of the type that the compiler has: here, without its
//! first variant, and with a constant of that name.
use nearest::{Region, flat};

#[flat]
#[derive(Clone, Copy, PartialEq, Eq)]
enum E { #[cfg_attr(all(), cfg(any()))] A, B(u8), C }

#[allow(non_upper_case_globals)]
impl E { const A: E = E::C; }

fn main() {
  let _ = Region::new(E::C);
}
