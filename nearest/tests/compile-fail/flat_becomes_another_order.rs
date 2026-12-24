//! The variants may change their order, and with it their tags.
use nearest::{Region, flat};
use test_macros::becomes;

#[flat]
#[becomes(#[repr(u8)] enum Value { Byte(u8), Flag(bool) })]
enum Value {
  Flag(bool),
  Byte(u8),
}

fn main() {
  let _ = Region::new(Value::byte(3));
}
