//! The type may become a union, of which safe code writes a field that the generated code reads as
//! another: a `bool` of 3.
use nearest::{Region, flat};
use test_macros::becomes;

#[flat]
#[becomes(#[repr(C)] #[derive(Clone, Copy)] union Flag { on: bool, byte: u8 })]
struct Flag {
  on: bool,
}

fn main() {
  let mut r = Region::new(Flag { byte: 3 });
  let _: bool = *r.edit().on();
}
