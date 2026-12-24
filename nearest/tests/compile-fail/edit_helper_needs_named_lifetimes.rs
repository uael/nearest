//! A function that returns a handle names its lifetimes.
use nearest::{Edit, Near, Region, flat, option};

#[flat]
enum Expr { Lit(i64), Neg(Near<Expr>), Add(Near<Expr>, Near<Expr>) }
#[flat]
struct Block { id: u32, insts: Near<[Inst]>, next: Option<Near<Block>> }
#[flat]
struct Inst { op: u8, args: Near<[u32]> }

fn tree() -> Region<Expr> { Region::new(Expr::add(Expr::neg(Expr::Lit(1)), Expr::Lit(2))) }
fn blocks() -> Region<Block> { Region::new(Block::new(0, [Inst::new(1, [10])], option(Some(Block::new(1, (), None))))) }

fn first(e: &mut Edit<Expr>) -> &mut Edit<Expr> {
  e
}

fn main() {
  let _ = (tree(), blocks());
}
