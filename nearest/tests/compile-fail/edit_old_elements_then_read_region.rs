//! The elements of a list that left its place keep the region borrowed.
use nearest::{Near, Region, flat};

#[flat]
struct List { items: Near<[Near<str>]> }

fn main() {
  let mut r = Region::new(List::new(["a", "b"]));
  let mut items = r.edit().items().replace(()).into_iter();
  assert!(r.items.is_empty());
  let _ = items.next();
}
