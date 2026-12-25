//! What a region takes of the heap, beside the same value in `Vec`s: the numbers of the README.

use std::{
  alloc::{GlobalAlloc, Layout, System},
  cell::Cell,
};

use nearest::{Near, Region, flat};

thread_local! {
  /// The bytes and the blocks that this thread took and did not give back.
  static TAKEN: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// The allocator of the system, which counts what each thread takes.
struct Counted;

#[global_allocator]
static HEAP: Counted = Counted;

/// What glibc takes of the heap for a block on a 64-bit target: a word of its own beside it, in
/// steps of 16 bytes, and at least 32.
fn taken(layout: Layout) -> usize {
  (layout.size() + 8).next_multiple_of(16).max(32)
}

// SAFETY: each call goes to `System` as it came.
unsafe impl GlobalAlloc for Counted {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    let (bytes, blocks) = TAKEN.get();
    TAKEN.set((bytes.wrapping_add(taken(layout)), blocks.wrapping_add(1)));
    // SAFETY: per the caller.
    unsafe { System.alloc(layout) }
  }

  unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
    let (bytes, blocks) = TAKEN.get();
    TAKEN.set((bytes.wrapping_sub(taken(layout)), blocks.wrapping_sub(1)));
    // SAFETY: per the caller.
    unsafe { System.dealloc(block, layout) }
  }
}

/// The bytes and the blocks that a value holds.
fn held<T>(make: impl FnOnce() -> T) -> (usize, usize) {
  let before = TAKEN.get();
  let value = make();
  let now = TAKEN.get();
  drop(value);
  (now.0 - before.0, now.1 - before.1)
}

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

mod vecs {
  #[derive(Clone)]
  #[expect(dead_code, reason = "only its size counts")]
  pub struct Func {
    pub name: String,
    pub blocks: Vec<Block>,
  }

  #[derive(Clone)]
  #[expect(dead_code, reason = "only its size counts")]
  pub struct Block {
    pub id: u32,
    pub insts: Vec<Inst>,
  }

  #[derive(Clone)]
  #[expect(dead_code, reason = "only its size counts")]
  pub struct Inst {
    pub op: u8,
    pub args: Vec<u32>,
  }
}

/// The function of 10,000 instructions that `benches/region.rs` times. The block of a region that
/// was built has room left, as that of a `Vec` that grew, and a clone takes what is in use.
#[test]
#[cfg(target_pointer_width = "64")]
fn a_region_takes_less_memory_than_vecs() {
  let inst = |i: u32| Inst::new(i as u8, [i, i + 1, i + 2]);
  let block = move |id| Block::new(id, Near::from_iter((0..100).map(inst)));
  let build = || Region::new(Func::new("bench", Near::from_iter((0..100).map(block))));
  let region = build();

  let inst = |i: u32| vecs::Inst { op: i as u8, args: vec![i, i + 1, i + 2] };
  let block = |id| vecs::Block { id, insts: (0..100).map(inst).collect() };
  let vecs = vecs::Func { name: "bench".into(), blocks: (0..100).map(block).collect() };

  let held = [held(build), held(|| region.clone()), held(|| vecs.clone())];
  assert_eq!(held, [(423_952, 1), (285_712, 1), (644_848, 10_102)]);
}
