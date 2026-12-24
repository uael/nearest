//! `rename` names one constructor, and an enum has one for each variant.
use nearest::flat;

#[flat(rename = "make")]
enum E { A(u8) }

fn main() {}
