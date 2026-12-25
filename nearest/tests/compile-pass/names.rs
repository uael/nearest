//! In a pattern, the name of a static or of a constant means that one. So generated code binds names
//! that no program uses, and what a C header declares does not refuse the type.
#![expect(non_upper_case_globals, dead_code)]

use nearest::{Near, Region, flat, option};

macro_rules! statics {
  ($($name:ident)*) => { $(static $name: u8 = 0;)* };
}
statics!(
  a after at b base buf changed d e edit f f0 f1 i id memory merged n offset p place read s sample
  samples sink slot t tags this value values x
);

#[flat]
#[derive(Clone, Copy)]
struct Pair(u8, u32);

#[flat]
struct Node {
  pair: Pair,
  name: Near<str>,
  next: Option<Near<Node>>,
}

#[flat]
enum Shape<T> {
  Empty,
  Dot(T),
  Line(Near<[Pair]>, u32),
  Path { from: Pair, to: Near<Shape<T>> },
}

fn main() {
  let mut node = Region::new(Node::new(Pair::new(1, 2), "a", option(Some(NodeInit {
    pair: Pair(3, 4),
    name: "b",
    next: None,
  }))));
  let handle = node.edit();
  // The field of the value, and none of the handle.
  handle.pair().0 = 5;
  handle.next().take();
  assert_eq!((node.pair.0, &*node.name, node.next.is_none()), (5, "a", true));

  let mut shape = Region::new(Shape::<u16>::path(Pair(1, 2), Shape::line([Pair(3, 4)], 5)));
  if let ShapeMut::Path(path) = shape.edit().as_mut() {
    path.to().update(|_| Shape::dot(6));
  }
  let ShapePin::Path { from, .. } = shape.edit().pin().project() else { unreachable!() };
  from.get_mut().1 = 7;
  assert!(matches!(&*shape, Shape::Path { from: Pair(1, 7), to } if matches!(**to, Shape::Dot(6))));
}
