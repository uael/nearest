//! The benchmarks of `benches/region.rs`, one per run, `count <name> <iterations>`, each iteration
//! inside `measured`, for `valgrind --tool=callgrind --toggle-collect='*measured*'`. Setups and the
//! drops of `iter_batched_ref` are outside it, as in criterion.

use std::hint::black_box;

use nearest::{Near, Region, flat};

#[flat]
struct Func {
  name: Near<str>,
  blocks: Near<[Block]>,
}

#[flat]
struct Block {
  id: u32,
  insts: Near<[Inst]>,
}

#[flat]
struct Inst {
  op: u8,
  args: Near<[u32]>,
}

#[flat]
enum Expr {
  Lit(i64),
  Add(Near<Expr>, Near<Expr>),
}

#[flat]
struct Table {
  numbers: Near<[u32]>,
  rows: Near<[Row]>,
}

#[flat]
struct Row {
  public: bool,
  name: Near<str>,
}

fn tree(depth: u32) -> Region<Expr> {
  if depth == 0 {
    return Region::new(Expr::Lit(1));
  }
  let (a, b) = (tree(depth - 1), tree(depth - 1));
  Region::new(Expr::add(&*a, &*b))
}

fn func(blocks: u32, insts: u32) -> Region<Func> {
  Region::new(Func::new(
    "bench",
    Near::from_iter((0..blocks).map(|b| {
      Block::new(b, Near::from_iter((0..insts).map(|i| Inst::new(i as u8, [i, i + 1, i + 2]))))
    })),
  ))
}

fn expr(depth: u32) -> Region<Expr> {
  let mut r = Region::new(Expr::Lit(1));
  for i in 0..depth {
    let e = r.edit();
    let old = e.replace(Expr::Lit(0));
    e.set(Expr::add(old, Expr::Lit(i64::from(i))));
  }
  Region::new(&*r)
}

fn reverse(f: &mut Region<Func>) {
  let blocks = f.edit().blocks();
  let n = blocks.len();
  for i in 0..n / 2 {
    blocks.swap(i, n - 1 - i);
  }
}

fn eval(e: &Expr) -> i64 {
  match e {
    Expr::Lit(n) => *n,
    Expr::Add(a, b) => eval(a) + eval(b),
  }
}

#[inline(never)]
fn measured<R>(f: impl FnOnce() -> R) -> R {
  f()
}

fn iter<R>(n: u32, mut f: impl FnMut() -> R) {
  for _ in 0..n {
    measured(|| drop(black_box(f())));
  }
}

fn batched<I>(n: u32, mut setup: impl FnMut() -> I, mut f: impl FnMut(&mut I)) {
  for _ in 0..n {
    let mut input = setup();
    if std::env::var_os("COUNT_SETUP_ONLY").is_none() {
      measured(|| f(black_box(&mut input)));
    }
    drop(black_box(input));
  }
}

fn main() {
  let mut args = std::env::args().skip(1);
  let name = args.next().expect("a name");
  let n: u32 = args.next().expect("a count").parse().expect("a number");
  match name.as_str() {
    "build_list" => iter(n, || Region::new(Inst::new(0, Near::from_iter(0..black_box(100_000u32))))),
    "build_func" => iter(n, || func(black_box(100), 100)),
    "build_small" => iter(n, || {
      Region::new(Func::new("", Near::from_iter((0..black_box(10_000u32)).map(|i| Block::new(i, ())))))
    }),
    "read_sum" => {
      let f = func(100, 100);
      iter(n, || {
        black_box(&f)
          .blocks
          .iter()
          .flat_map(|b| b.insts.iter())
          .map(|i| i.args.iter().map(|&a| u64::from(a)).sum::<u64>())
          .sum::<u64>()
      });
    }
    "read_eval" => {
      let e = expr(1000);
      iter(n, || eval(black_box(&e)));
    }
    "copy_clone" => {
      let f = func(100, 100);
      iter(n, || black_box(&f).clone());
    }
    "copy_compact" => {
      let f = func(100, 100);
      iter(n, || Region::new(&**black_box(&f)));
    }
    "copy_compact_edited" => {
      let mut f = func(100, 100);
      reverse(&mut f);
      iter(n, || Region::new(&**black_box(&f)));
    }
    "edit_bump" => {
      let mut f = func(100, 100);
      iter(n, || {
        let blocks = f.edit().blocks();
        for i in 0..blocks.len() {
          let insts = blocks.at(i).insts();
          for j in 0..insts.len() {
            let mut op = insts.at(j).op();
            *op = op.wrapping_add(1);
          }
        }
      });
    }
    "edit_reverse" => batched(n, || func(100, 100), reverse),
    "edit_retain" => batched(
      n,
      || func(100, 100),
      |f| {
        let blocks = f.edit().blocks();
        for i in 0..blocks.len() {
          blocks.at(i).insts().retain(|inst| inst.op % 2 == 0);
        }
      },
    ),
    "edit_move" => batched(
      n,
      || func(2, 100),
      |f| {
        let blocks = f.edit().blocks();
        for _ in 0..100 {
          let inst = blocks.at(0).insts().remove(0);
          blocks.at(1).insts().push(inst);
        }
      },
    ),
    "edit_push" => batched(
      n,
      || Region::new(Inst::new(0, ())),
      |r| {
        for i in 0..100u32 {
          r.edit().args().push(i);
        }
      },
    ),
    "edit_wrap" => batched(
      n,
      || Region::new(Expr::Lit(0)),
      |r| {
        let e = r.edit();
        for i in 0..100 {
          let old = e.replace(Expr::Lit(0));
          e.set(Expr::add(old, Expr::Lit(i)));
        }
      },
    ),
    "bytes_from" => {
      let f = func(100, 100);
      let image = f.as_bytes().unwrap().to_vec();
      iter(n, || Region::<Func>::from_bytes(black_box(&image)).unwrap());
    }
    "bytes_view_func" => {
      let f = func(100, 100);
      let aligned = f.as_bytes().unwrap();
      iter(n, || nearest::view::<Func>(black_box(aligned)).unwrap().blocks.len());
    }
    "bytes_view_tree" => {
      let t = tree(16);
      let aligned = t.as_bytes().unwrap();
      iter(n, || matches!(nearest::view::<Expr>(black_box(aligned)).unwrap(), Expr::Add(..)));
    }
    "bytes_view_table" => {
      let names: Vec<String> = (0..10_000).map(|i| format!("row {i}")).collect();
      let table = Region::new(Table::new(
        Near::from_iter(0..1_000_000u32),
        Near::from_iter(names.iter().enumerate().map(|(i, n)| Row::new(i % 2 == 0, n.as_str()))),
      ));
      let aligned = table.as_bytes().unwrap();
      iter(n, || nearest::view::<Table>(black_box(aligned)).unwrap().rows.len());
    }
    _ => panic!("no benchmark {name}"),
  }
}
