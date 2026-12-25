#![expect(missing_docs, reason = "criterion generates undocumented items")]

use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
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

/// A table: numbers, and names behind a flag.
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

/// A balanced tree of `2^depth` leaves.
fn tree(depth: u32) -> Region<Expr> {
  fn build(depth: u32) -> Region<Expr> {
    if depth == 0 {
      return Region::new(Expr::Lit(1));
    }
    let (a, b) = (build(depth - 1), build(depth - 1));
    Region::new(Expr::add(&*a, &*b))
  }
  build(depth)
}

/// `blocks` blocks of `insts` instructions with 3 arguments each.
fn func(blocks: u32, insts: u32) -> Region<Func> {
  Region::new(Func::new(
    "bench",
    Near::from_iter((0..blocks).map(|b| {
      Block::new(b, Near::from_iter((0..insts).map(|i| Inst::new(i as u8, [i, i + 1, i + 2]))))
    })),
  ))
}

/// The function that `func` makes, in `Vec`s.
mod vecs {
  #[derive(Clone)]
  pub struct Func {
    pub name: String,
    pub blocks: Vec<Block>,
  }

  #[derive(Clone)]
  pub struct Block {
    pub id: u32,
    pub insts: Vec<Inst>,
  }

  #[derive(Clone)]
  pub struct Inst {
    pub op: u8,
    pub args: Vec<u32>,
  }

  pub fn func(blocks: u32, insts: u32) -> Func {
    let inst = |i| Inst { op: i as u8, args: vec![i, i + 1, i + 2] };
    let block = |id| Block { id, insts: (0..insts).map(inst).collect() };
    Func { name: "bench".into(), blocks: (0..blocks).map(block).collect() }
  }

  /// What `inline` does.
  pub fn inline(func: &mut Func, body: &Block) {
    for i in 0..func.blocks.len() {
      let insts = func.blocks[i].insts.split_off(50);
      func.blocks.push(body.clone());
      func.blocks.push(Block { id: 0, insts });
    }
  }
}

/// Splits each block after 50 instructions and adds a copy of `body`, as to inline a call there.
fn inline(func: &mut Region<Func>, body: &Block) {
  let blocks = func.edit().blocks();
  for i in 0..blocks.len() {
    let mut insts = blocks.at(i).insts().replace(()).into_iter();
    blocks.at(i).insts().set(Near::from_iter(insts.by_ref().take(50)));
    blocks.push(body);
    blocks.push(Block::new(0, Near::from_iter(insts)));
  }
}

/// A left-leaning sum of `depth` additions, built by wrapping the root.
fn expr(depth: u32) -> Region<Expr> {
  let mut r = Region::new(Expr::Lit(1));
  for i in 0..depth {
    let e = r.edit();
    let old = e.replace(Expr::Lit(0));
    e.set(Expr::add(old, Expr::Lit(i64::from(i))));
  }
  Region::new(&*r)
}

/// What one costs beside the other, for a function of 10,000 instructions with three arguments each.
/// The README has a table of it.
fn beside_vecs(c: &mut Criterion) {
  let mut near = func(100, 100);
  let mut vecs = vecs::func(100, 100);
  assert_eq!((&*near.name, near.blocks[1].id), (&*vecs.name, vecs.blocks[1].id));
  let image = near.as_bytes().unwrap().to_vec();
  let mut g = c.benchmark_group("beside vecs");
  g.bench_function("build", |b| b.iter(|| func(black_box(100), 100)));
  g.bench_function("build, vecs", |b| b.iter(|| vecs::func(black_box(100), 100)));
  g.bench_function("clone", |b| b.iter(|| black_box(&near).clone()));
  g.bench_function("clone, vecs", |b| b.iter(|| black_box(&vecs).clone()));
  g.bench_function("read", |b| {
    b.iter(|| {
      let insts = black_box(&near).blocks.iter().flat_map(|b| b.insts.iter());
      insts.map(|i| i.args.iter().map(|&a| u64::from(a)).sum::<u64>()).sum::<u64>()
    });
  });
  g.bench_function("read, vecs", |b| {
    b.iter(|| {
      let insts = black_box(&vecs).blocks.iter().flat_map(|b| b.insts.iter());
      insts.map(|i| i.args.iter().map(|&a| u64::from(a)).sum::<u64>()).sum::<u64>()
    });
  });
  g.bench_function("change", |b| {
    b.iter(|| {
      for block in black_box(&mut near).edit().blocks().pin().iter_pin_mut() {
        for inst in block.project().insts.iter_pin_mut() {
          let mut op = inst.project().op;
          *op = op.wrapping_add(1);
        }
      }
    });
  });
  g.bench_function("change, vecs", |b| {
    b.iter(|| {
      for inst in black_box(&mut vecs).blocks.iter_mut().flat_map(|b| &mut b.insts) {
        inst.op = inst.op.wrapping_add(1);
      }
    });
  });
  let body = func(1, 10);
  g.bench_function("inline", |b| {
    b.iter_batched_ref(|| near.clone(), |f| inline(f, &body.blocks[0]), BatchSize::LargeInput);
  });
  let body = vecs::func(1, 10);
  g.bench_function("inline, vecs", |b| {
    let run = |f: &mut vecs::Func| vecs::inline(f, &body.blocks[0]);
    b.iter_batched_ref(|| vecs.clone(), run, BatchSize::LargeInput);
  });
  g.bench_function("compact", |b| b.iter(|| Region::new(&**black_box(&near))));
  g.bench_function("load", |b| {
    b.iter(|| Region::<Func>::from_bytes(black_box(&image)).unwrap());
  });
  g.finish();
}

fn build(c: &mut Criterion) {
  let mut g = c.benchmark_group("build");
  g.bench_function("list 100k u32", |b| {
    b.iter(|| Region::new(Inst::new(0, Near::from_iter(0..black_box(100_000u32)))));
  });
  g.bench_function("10k small blocks", |b| {
    b.iter(|| {
      Region::new(Func::new(
        "",
        Near::from_iter((0..black_box(10_000u32)).map(|i| Block::new(i, ()))),
      ))
    });
  });
  g.finish();
}

fn read(c: &mut Criterion) {
  let e = expr(1000);
  let mut g = c.benchmark_group("read");
  g.bench_function("eval expr depth 1000", |b| {
    fn eval(e: &Expr) -> i64 {
      match e {
        Expr::Lit(n) => *n,
        Expr::Add(a, b) => eval(a) + eval(b),
      }
    }
    b.iter(|| eval(black_box(&e)));
  });
  g.finish();
}

fn compact(c: &mut Criterion) {
  let mut f = func(100, 100);
  let mut g = c.benchmark_group("copy");
  reverse(&mut f);
  g.bench_function("compact after edit", |b| b.iter(|| Region::new(&**black_box(&f))));
  g.finish();
}

/// Reverses the blocks, moving each one.
fn reverse(f: &mut Region<Func>) {
  let blocks = f.edit().blocks();
  let n = blocks.len();
  for i in 0..n / 2 {
    blocks.swap(i, n - 1 - i);
  }
}

fn edit(c: &mut Criterion) {
  let mut g = c.benchmark_group("edit");
  let mut f = func(100, 100);
  g.bench_function("in place: bump every op", |b| {
    b.iter(|| {
      let blocks = f.edit().blocks();
      for i in 0..blocks.len() {
        let insts = blocks.at(i).insts();
        for j in 0..insts.len() {
          let mut op = insts.at(j).op();
          *op = op.wrapping_add(1);
        }
      }
    });
  });
  g.bench_function("structural: reverse blocks (moves)", |b| {
    b.iter_batched_ref(|| func(100, 100), reverse, criterion::BatchSize::LargeInput);
  });
  g.bench_function("structural: retain insts in every block", |b| {
    b.iter_batched_ref(
      || func(100, 100),
      |f| {
        let blocks = f.edit().blocks();
        for i in 0..blocks.len() {
          blocks.at(i).insts().retain(|inst| inst.op % 2 == 0);
        }
      },
      criterion::BatchSize::LargeInput,
    );
  });
  g.bench_function("structural: move 100 elements between two lists", |b| {
    b.iter_batched_ref(
      || func(2, 100),
      |f| {
        let blocks = f.edit().blocks();
        for _ in 0..100 {
          let inst = blocks.at(0).insts().remove(0);
          blocks.at(1).insts().push(inst);
        }
      },
      criterion::BatchSize::SmallInput,
    );
  });
  g.bench_function("structural: 100 pushes", |b| {
    b.iter_batched_ref(
      || Region::new(Inst::new(0, ())),
      |r| {
        for i in 0..100u32 {
          r.edit().args().push(i);
        }
      },
      criterion::BatchSize::SmallInput,
    );
  });
  g.bench_function("structural: wrap the root 100 times", |b| {
    b.iter_batched_ref(
      || Region::new(Expr::Lit(0)),
      |r| {
        let e = r.edit();
        for i in 0..100 {
          let old = e.replace(Expr::Lit(0));
          e.set(Expr::add(old, Expr::Lit(i)));
        }
      },
      criterion::BatchSize::SmallInput,
    );
  });
  g.finish();
}

fn bytes(c: &mut Criterion) {
  let f = func(100, 100);
  let mut g = c.benchmark_group("bytes");
  // The region's own buffer is 8-aligned.
  let aligned = f.as_bytes().unwrap();
  g.bench_function("view 100 blocks x 100 insts", |b| {
    b.iter(|| nearest::view::<Func>(black_box(aligned)).unwrap().blocks.len());
  });
  // Enums and pointers, nothing else: what the check of a value costs.
  let t = tree(16);
  let aligned = t.as_bytes().unwrap();
  g.bench_function("view tree of 2^16 leaves", |b| {
    b.iter(|| matches!(nearest::view::<Expr>(black_box(aligned)).unwrap(), Expr::Add(..)));
  });
  // Numbers, which are not looked at, and rows that are.
  let names: Vec<String> = (0..10_000).map(|i| format!("row {i}")).collect();
  let table = Region::new(Table::new(
    Near::from_iter(0..1_000_000u32),
    Near::from_iter(names.iter().enumerate().map(|(i, n)| Row::new(i % 2 == 0, n.as_str()))),
  ));
  let aligned = table.as_bytes().unwrap();
  g.bench_function("view table of 1M numbers, 10k rows", |b| {
    b.iter(|| nearest::view::<Table>(black_box(aligned)).unwrap().rows.len());
  });
  g.finish();
}

criterion_group!(benches, beside_vecs, build, read, compact, edit, bytes);
criterion_main!(benches);
