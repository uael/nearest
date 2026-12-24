//! An array whose elements have builders is written as a tuple of them.
use nearest::{Near, Region, flat};

#[flat]
struct Jump { to: u32, args: Near<[u32]> }

#[flat]
struct Branch { jumps: [Jump; 2] }

fn main() {
  let _ = Region::new(Branch::new([Jump::new(1, [5]), Jump::new(2, [6])]));
}
