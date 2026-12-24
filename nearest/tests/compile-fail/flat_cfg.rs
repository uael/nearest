//! `#[flat]` sees a type as it is written, before `cfg` takes a part of it away.
use nearest::flat;

#[flat]
enum E { A, #[cfg(any())] B }

#[flat]
struct S { a: u8, #[cfg(any())] b: u8 }

fn main() {}
