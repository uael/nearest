//! An enum without fields may become wider than its tag.
use nearest::{Region, flat};
use test_macros::becomes;

#[flat]
#[becomes(#[repr(u16)] enum Side { Left, Right })]
enum Side {
  Left,
  Right,
}

fn main() {
  let _ = Region::new(Side::Left);
  let _ = Region::new(Side::Right);
}
