//! The builder of an optional pointer is `option`, and not a `Some` of a builder.
use nearest::{Near, Region, flat};

#[flat]
struct Node { next: Option<Near<Node>> }

fn main() {
  let _ = Region::new(Node::new(Some(Node::new(None))));
}
