//! The valid counterparts of the programs in `compile-fail/`.
#![allow(non_camel_case_types)]
use nearest::{Edit, Near, Region, flat, option};

#[flat]
enum Expr { Lit(i64), Neg(Near<Expr>), Add(Near<Expr>, Near<Expr>) }
#[flat]
struct Block { id: u32, insts: Near<[Inst]>, next: Option<Near<Block>> }
#[flat]
struct Inst { op: u8, args: Near<[u32]> }
#[flat]
#[repr(C, align(8))]
struct A { x: u64 }
#[flat]
struct S { maybe: Option<Near<u32>> }
/// Variants with the names of the associated types of `Flat`.
#[flat]
enum Named { Edit(u32), Value(Near<Named>), Ref { at: u32, sink: u32 } }
/// Raw names, and each way to write a variant without fields.
#[flat]
enum Forms { r#Raw(u32), r#Pair(u32, u32), Parentheses(), Braces {}, Unit }
/// Names of several words.
#[flat]
enum Words { HTTPServer(u8), X1Y(u8), VecN(u8), Foo_Bar(u8) }
#[flat]
struct r#Raw { r#set: u32 }

/// The pinned view has the shape of its type.
fn shape(pin: FormsPin<'_>) -> u8 {
  match pin {
    FormsPin::Raw(_) => 0,
    FormsPin::Pair(..) => 1,
    FormsPin::Parentheses() => 2,
    FormsPin::Braces {} => 3,
    FormsPin::Unit => 4,
  }
}

/// A region is covariant in its storage: one over a longer borrow passes for one over a shorter.
fn shorter<'a: 'b, 'b>(
  r: Region<Block, &'a mut [core::mem::MaybeUninit<nearest::Word>]>,
) -> Region<Block, &'b mut [core::mem::MaybeUninit<nearest::Word>]> {
  r
}

fn take(_: &mut Edit<Expr>) {}
fn first<'a, 'e>(e: &'a mut Edit<'e, Expr>) -> &'a mut Edit<'e, Expr> {
  e
}

/// The hidden functions of a handle hide no method of what the handle reads as.
mod hidden_functions {
  use nearest::{Edit, Handle, Near};

  trait Text {
    fn field(&self) -> usize;
    fn place(&self) -> usize;
  }

  impl Text for str {
    fn field(&self) -> usize { 1 }
    fn place(&self) -> usize { 2 }
  }

  pub fn read(h: &mut Edit<Near<str>>) -> (usize, usize) {
    Handle::set(h, "written");
    (h.field(), h.place())
  }
}

fn main() {
  let mut r = Region::new(Expr::neg(Expr::Lit(1)));
  let e = r.edit();
  if let ExprMut::Neg(x) = e.as_mut() {
    if let ExprMut::Lit(mut n) = x.as_mut() {
      *n = 3;
    }
    x.set(Expr::Lit(2));
  }
  let old = e.replace(Expr::Lit(0));
  e.set(Expr::add(old, Expr::Lit(1)));
  take(first(e));
  let v: &Expr = &**e;
  let _ = matches!(v, Expr::Add(..));
  let old = r.edit().replace(Expr::Lit(1));
  let copy = Region::new(old);
  r.edit().set(&*copy);
  let (mut s, mut t) = (Region::new(Expr::Lit(1)), Region::new(Expr::Lit(2)));
  let old = s.edit().replace(Expr::Lit(0));
  t.edit().set(Expr::neg(old));

  let mut b = Region::new(Block::new(0, [Inst::new(1, [1, 2])], None));
  let insts = b.edit().insts();
  let first = Region::new(&insts[0]);
  insts.push(&*first);
  insts.push(Inst::new(2, ())).args().push(1);
  *insts.at(0).op() = 3;
  let args = insts.at(0).args();
  args[0] = 1;
  args.push(3);
  b.edit().next().insert(Block::new(1, (), None)).insts().push(Inst::new(4, ()));
  b.edit().next().set(None);
  *b.edit().id() = 1;
  b.edit().insts().push(Inst::new(5, ()));
  let _ = Region::new(A::new(1));
  let _ = Region::new(S::new(option(Some(1))));
  let mut n = Region::new(Named::value(Named::r#ref(1, 2)));
  if let NamedMut::Value(v) = n.edit().as_mut() {
    v.set(Named::edit(3));
  }
  let mut forms: Region<Near<[Forms]>> =
    Region::new((Forms::raw(1), Forms::pair(2, 3), Forms::Parentheses(), Forms::Braces {}, Forms::Unit));
  let shapes = (0..5).map(|i| shape(forms.edit().at(i).pin().project()));
  assert!(shapes.eq(0..5));
  *Region::new(Raw::new(1)).edit().set_() = 2;
  let _: Region<Near<[Words]>> =
    Region::new((Words::http_server(1), Words::x1_y(2), Words::vec_n(3), Words::foo_bar(4)));

  let mut bytes = [core::mem::MaybeUninit::<nearest::Word>::uninit(); 32];
  let mut fixed = Region::new_in(Block::new(0, (), None), &mut bytes[..]);
  fixed.edit().insts().push(Inst::new(1, ()));
  let moved = shorter(fixed);
  let _ = moved.insts.len();
}
