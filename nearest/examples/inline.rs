//! Inlining on a control-flow graph: the body of a function takes the place of a call to it.
//!
//! A module holds functions, a function its blocks, and a block its instructions. A value and a
//! block are named by their number in the function, so an edge of the graph holds a number, and the
//! graph can have cycles. A block has parameters, and each edge to it gives their values: this is
//! SSA form without phi nodes.
//!
//! [`inline`] edits the module in place. The instructions after the call, the arguments of the call
//! and the end of its block move to where they belong now. Only the body of the callee is copied,
//! through a region of its own.
//!
//! An interpreter checks that the module still computes the same, with fewer calls.

use nearest::{Edit, Near, Region, flat};

#[flat]
struct Module {
  funcs: Near<[Func]>,
}

/// It starts at its first block, whose parameters are its own.
#[flat]
struct Func {
  name: Near<str>,
  /// How many values it has: the next one gets this number.
  values: u32,
  blocks: Near<[Block]>,
}

#[flat]
struct Block {
  params: Near<[u32]>,
  insts: Near<[Inst]>,
  end: End,
}

#[flat]
enum Inst {
  Const { dst: u32, value: i64 },
  Bin { dst: u32, op: Op, lhs: u32, rhs: u32 },
  Call { dst: u32, func: u32, args: Near<[u32]> },
}

#[flat]
#[derive(Clone, Copy)]
enum Op {
  Add,
  Sub,
  Mul,
  Less,
}

#[flat]
enum End {
  Jump(Edge),
  /// The first edge if the value is not 0, else the second.
  Branch {
    cond: u32,
    then: Edge,
    other: Edge,
  },
  Return(u32),
}

/// The block that comes next, and the values of its parameters.
#[flat]
struct Edge {
  block: u32,
  args: Near<[u32]>,
}

/// Puts the body of the callee in place of the call `inst` in a block of a function.
fn inline(module: &mut Region<Module>, func: usize, block: usize, inst: usize) {
  let Inst::Call { dst, func: other, .. } = module.funcs[func].blocks[block].insts[inst] else {
    panic!("not a call");
  };
  // An edit can move the bytes of the module, so it cannot keep a `&Func` into them. The copy is
  // also what lets a function be inlined into itself.
  let body = Region::new(&module.funcs[other as usize]);

  let caller = module.edit().funcs().at(func);
  let values = caller.values;
  let first = number(caller.blocks.len());
  let after = first + number(body.blocks.len());
  *caller.values() += body.values;

  // The block ends at the call, with a jump into the body that takes the arguments along.
  let cut = caller.blocks().at(block);
  let insts = cut.insts();
  let rest: Vec<_> = (inst + 1..insts.len()).rev().map(|i| insts.remove(i)).collect();
  let InstMut::Call(call) = insts.at(inst).as_mut() else { unreachable!() };
  let args = call.args().replace(());
  insts.truncate(inst);
  let end = cut.end().replace(End::jump(Edge::new(first, args)));

  // The body follows, then the rest of the block, whose parameter is the result of the call.
  let blocks = caller.blocks();
  for block in &body.blocks {
    renumber(blocks.push(block), values, first, after);
  }
  blocks.push(Block::new([dst], Near::from_iter(rest.into_iter().rev()), end));
}

/// Moves the numbers of a copied block past the first `values` values and `blocks` blocks, which are
/// those of the caller, and makes it jump to the block `after` where it returned.
fn renumber(block: &mut Edit<Block>, values: u32, blocks: u32, after: u32) {
  let shift = |list: &mut [u32]| list.iter_mut().for_each(|v| *v += values);
  let shift_edge = |edge: &mut Edit<Edge>| {
    *edge.block() += blocks;
    shift(edge.args());
  };
  shift(block.params());
  for inst in block.insts().pin().iter_pin_mut() {
    match inst.project() {
      InstPin::Const { mut dst, .. } => *dst += values,
      InstPin::Bin { mut dst, mut lhs, mut rhs, .. } => {
        *dst += values;
        *lhs += values;
        *rhs += values;
      }
      InstPin::Call { mut dst, args, .. } => {
        *dst += values;
        args.iter_pin_mut().for_each(|mut v| *v += values);
      }
    }
  }
  match block.end().as_mut() {
    EndMut::Jump(edge) => shift_edge(edge),
    EndMut::Branch(branch) => {
      *branch.cond() += values;
      shift_edge(branch.then());
      shift_edge(branch.other());
    }
    EndMut::Return(value) => {
      let value = *value + values;
      block.end().set(End::jump(Edge::new(after, [value])));
    }
  }
}

fn number(n: usize) -> u32 {
  u32::try_from(n).expect("fewer than 2^32 blocks")
}

/// The first call of a function, as its block and its place there.
fn first_call(f: &Func) -> Option<(usize, usize)> {
  f.blocks.iter().enumerate().find_map(|(b, block)| {
    let i = block.insts.iter().position(|inst| matches!(inst, Inst::Call { .. }))?;
    Some((b, i))
  })
}

/// What a function returns, and how many calls that took.
fn run(m: &Module, func: usize, args: &[i64]) -> (i64, usize) {
  let f = &m.funcs[func];
  let mut values = vec![0; f.values as usize];
  let mut args = args.to_vec();
  let (mut block, mut calls) = (&f.blocks[0], 0);
  loop {
    for (&param, &arg) in block.params.iter().zip(&args) {
      values[param as usize] = arg;
    }
    let get = |values: &[i64], v: &u32| values[*v as usize];
    for inst in &block.insts {
      let (dst, value) = match inst {
        Inst::Const { dst, value } => (dst, *value),
        Inst::Bin { dst, op, lhs, rhs } => {
          let (x, y) = (get(&values, lhs), get(&values, rhs));
          let value = match op {
            Op::Add => x + y,
            Op::Sub => x - y,
            Op::Mul => x * y,
            Op::Less => i64::from(x < y),
          };
          (dst, value)
        }
        Inst::Call { dst, func, args } => {
          let args: Vec<_> = args.iter().map(|v| get(&values, v)).collect();
          let (value, inner) = run(m, *func as usize, &args);
          calls += 1 + inner;
          (dst, value)
        }
      };
      values[*dst as usize] = value;
    }
    let edge = match &block.end {
      End::Jump(edge) => edge,
      End::Branch { cond, then, other } => {
        if get(&values, cond) != 0 {
          then
        } else {
          other
        }
      }
      End::Return(v) => return (get(&values, v), calls),
    };
    args = edge.args.iter().map(|v| get(&values, v)).collect();
    block = &f.blocks[edge.block as usize];
  }
}

const SUM: usize = 0;
const MAX: u32 = 1;
const FACTORIAL: u32 = 2;

/// ```text
/// sum(n):          the sum of max(i * i, 10) for each i below n
/// max(x, y):       if x < y { y } else { x }
/// factorial(n):    if n < 1 { 1 } else { n * factorial(n - 1) }
/// ```
fn module() -> Region<Module> {
  let int = |dst, value| Inst::Const { dst, value };
  let bin = |dst, op, lhs, rhs| Inst::Bin { dst, op, lhs, rhs };
  let sum = Func::new(
    "sum",
    11,
    (
      Block::new([0], [int(1, 0)], End::jump(Edge::new(1, [1, 1]))),
      Block::new(
        [2, 3],
        [bin(4, Op::Less, 2, 0)],
        End::branch(4, Edge::new(2, ()), Edge::new(3, ())),
      ),
      Block::new(
        (),
        (
          bin(5, Op::Mul, 2, 2),
          int(6, 10),
          Inst::call(7, MAX, [5, 6]),
          bin(8, Op::Add, 3, 7),
          int(9, 1),
          bin(10, Op::Add, 2, 9),
        ),
        End::jump(Edge::new(1, [10, 8])),
      ),
      Block::new((), (), End::Return(3)),
    ),
  );
  let max = Func::new(
    "max",
    3,
    (
      Block::new(
        [0, 1],
        [bin(2, Op::Less, 0, 1)],
        End::branch(2, Edge::new(1, ()), Edge::new(2, ())),
      ),
      Block::new((), (), End::Return(1)),
      Block::new((), (), End::Return(0)),
    ),
  );
  let factorial = Func::new(
    "factorial",
    6,
    (
      Block::new(
        [0],
        [int(1, 1), bin(2, Op::Less, 0, 1)],
        End::branch(2, Edge::new(1, ()), Edge::new(2, ())),
      ),
      Block::new((), (), End::Return(1)),
      Block::new(
        (),
        (bin(3, Op::Sub, 0, 1), Inst::call(4, FACTORIAL, [3]), bin(5, Op::Mul, 0, 4)),
        End::Return(5),
      ),
    ),
  );
  Region::new(Module::new((sum, max, factorial)))
}

fn main() {
  let mut m = module();
  assert_eq!(run(&m, SUM, &[6]), (10 * 4 + 16 + 25, 6));
  assert_eq!(run(&m, FACTORIAL as usize, &[5]), (120, 5));

  while let Some((block, inst)) = first_call(&m.funcs[SUM]) {
    inline(&mut m, SUM, block, inst);
  }
  assert_eq!(m.funcs[SUM].blocks.len(), 4 + 3 + 1);
  assert_eq!(run(&m, SUM, &[6]), (10 * 4 + 16 + 25, 0));

  // The copied body holds a call too, of the function as it is now. So one call computes two levels.
  let factorial = FACTORIAL as usize;
  let (block, inst) = first_call(&m.funcs[factorial]).unwrap();
  inline(&mut m, factorial, block, inst);
  assert_eq!(run(&m, factorial, &[5]), (120, 2));

  let compact = Region::new(&*m);
  assert_eq!(run(&compact, SUM, &[6]), (81, 0));
  assert!(compact.byte_len() < m.byte_len());
  for f in &compact.funcs {
    println!("{}: {} blocks, {} values", &*f.name, f.blocks.len(), f.values);
  }
  println!("{} bytes, {} after compaction", m.byte_len(), compact.byte_len());
}
