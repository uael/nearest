//! The type of a field may change, here from plain data to a pointer, which a move must re-aim.
use core::num::NonZero;
use nearest::{Near, flat};
use test_macros::becomes;

#[flat]
#[becomes(#[repr(C)] struct Link { to: Near<u32> })]
struct Link {
  to: NonZero<u32>,
}

#[flat]
#[becomes(#[repr(u8)] enum Step { To(Near<u32>), End })]
enum Step {
  To(NonZero<u32>),
  End,
}

fn main() {}
