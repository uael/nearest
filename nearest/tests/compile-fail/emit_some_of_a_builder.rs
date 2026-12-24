//! The builder of an optional pointer is `Near::new`, and not a `Some` of one.
use nearest::{Near, Region, flat};

#[flat]
struct Node { next: Option<Near<Node>> }

fn main() {
  let _ = Region::new(Node::new(Some(Near::new(Node::new(None)))));
}
