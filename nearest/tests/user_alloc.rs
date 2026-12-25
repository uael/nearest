//! The integration tests again, with every region in a `Buf` of an allocator written here, and
//! regions in arrays and slices: what `Allocator` asks of an implementation is all a region needs,
//! and a region moves with bytes of its own.
#![expect(clippy::many_single_char_names, reason = "short names for regions and models")]

use std::{
  alloc::{AllocError, Allocator, Global, Layout},
  mem::MaybeUninit,
  ptr::NonNull,
};

use nearest::{Error, Old};

/// The global allocator, but a block that grows always moves to a new one (as the provided
/// `grow` of `Allocator` does), and new bytes hold `0xa5`, not zeros: the region zeroes what its
/// storage gives.
#[derive(Clone, Copy, Default)]
struct Moving;

// SAFETY: every block is a block of `Global`; the provided `grow` copies the bytes of a block to
// a new one, and frees the old one only once the new one was given.
unsafe impl Allocator for Moving {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    let block = Global.allocate(layout)?;
    // SAFETY: the block is the caller's, of `block.len()` bytes.
    unsafe { block.cast::<u8>().write_bytes(0xa5, block.len()) };
    Ok(block)
  }
  unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
    // SAFETY: a block of `Global`, which fits `layout`.
    unsafe { Global.deallocate(block, layout) }
  }
}

/// The storage of every region: a block of `Moving`.
type Store = nearest::Buf<Moving>;

include!("common/integration.rs");

// ---------------------------------------------------------------------------------------------
// Arrays and slices

/// The address of the root of a region.
fn root<T>(r: &T) -> usize {
  std::ptr::from_ref(r).addr()
}

/// A region in an array: its bytes are in the region, and move with it. It is read and edited
/// after each move, to another place on the stack, into a box, and to another thread, and its
/// clone is an array of its own.
#[test]
fn a_region_in_an_array_moves_with_its_bytes() {
  let mut r = nearest::Region::new_in(
    Block::new(0, [Inst::new(1, [10])], None),
    [MaybeUninit::<nearest::Word>::uninit(); 32],
  );
  r.edit().insts().push(Inst::new(2, [20]));
  let at = root(&*r);
  let mut moved = Box::new(r);
  assert_ne!(root(&**moved), at);
  assert_eq!((ops(&moved), args(&moved)), (vec![1, 2], vec![vec![10], vec![20]]));
  moved.edit().insts().at(0).args().push(11);
  let mut moved = std::thread::scope(|s| {
    s.spawn(move || {
      let mut r = *moved;
      r.edit().insts().at(1).args().push(21);
      r
    })
    .join()
    .unwrap()
  });
  assert_eq!((ops(&moved), args(&moved)), (vec![1, 2], vec![vec![10, 11], vec![20, 21]]));
  let copy = moved.clone();
  moved.edit().insts().remove(0);
  assert_eq!((ops(&moved), ops(&copy)), (vec![2], vec![1, 2]));
  assert_eq!(copy.as_bytes().map(<[u8]>::len), Some(copy.byte_len()));
  let len = moved.byte_len();
  fails(|| {
    for i in 0..u32::MAX {
      moved.edit().insts().at(0).args().push(i);
    }
  });
  assert!(moved.byte_len() >= len && moved.byte_len() <= 256);
  assert_eq!(ops(&moved), [2]);
}

/// A region in a borrowed slice: it moves without its bytes, which stay in the slice, and uses
/// the whole slice; past it, an edit panics and the region is left as it was.
#[test]
fn a_region_in_a_slice() {
  let mut bytes = vec![MaybeUninit::<nearest::Word>::uninit(); 32];
  let r = nearest::Region::new_in(Block::new(0, [Inst::new(1, [10])], None), &mut bytes[..]);
  let mut moved = Box::new(r);
  moved.edit().insts().push(Inst::new(2, [20]));
  let mut moved = std::thread::scope(|s| {
    s.spawn(move || {
      moved.edit().insts().at(0).args().push(11);
      moved
    })
    .join()
    .unwrap()
  });
  assert_eq!((ops(&moved), args(&moved)), (vec![1, 2], vec![vec![10, 11], vec![20]]));
  let len = moved.byte_len();
  fails(|| {
    for i in 0..u32::MAX {
      moved.edit().insts().at(0).args().push(i);
    }
  });
  assert!(moved.byte_len() >= len && moved.byte_len() <= 256);
  assert_eq!(ops(&moved), [1, 2]);
  // Copied to the heap, and back into the slice once the region left it.
  let copy = nearest::Region::new(&**moved);
  assert_eq!(*copy, **moved);
  drop(moved);
  let image = copy.as_bytes().unwrap();
  let loaded = nearest::Region::<Block, _>::from_bytes_in(image, &mut bytes[..]).unwrap();
  assert_eq!(loaded.as_bytes(), Some(image));
}

/// A storage shorter than the first growth of a region, 64 bytes, holds what it needs.
#[test]
fn a_storage_shorter_than_a_growth() {
  let r =
    nearest::Region::new_in(Lst::<u8>::new([1, 2]), [MaybeUninit::<nearest::Word>::uninit(); 2]);
  assert_eq!(r.items[..], [1, 2]);
}

/// A list that grows takes room for its next elements, but leaves some of a storage that does not
/// grow to what they point to.
#[test]
fn a_list_that_grows_in_a_slice() {
  let mut words = vec![MaybeUninit::<nearest::Word>::uninit(); 1 << 10];
  for n in lengths().filter(|n| *n < 1000) {
    let build = |known| Lst::<Inst>::new(list(known, (0..n).map(|i| Inst::new(1, [i, i, i]))));
    let known = region(build(true));
    let room = known.byte_len() / 8 + 4 * size_of::<Inst>() + 8;
    let words = &mut words[..(known.byte_len() + room) / size_of::<nearest::Word>()];
    assert_eq!(nearest::Region::new_in(build(false), words).as_bytes(), known.as_bytes(), "{n}");
  }
}

/// A storage can hold any number of bytes: a list that grows uses the last ones too.
#[test]
fn a_list_that_grows_uses_every_byte() {
  /// The first bytes of an array.
  struct First([MaybeUninit<nearest::Word>; 8], usize);
  // SAFETY: the bytes are those of an array, which is a storage, but for some at its end.
  unsafe impl nearest::Storage for First {
    unsafe fn bytes(this: *const Self) -> NonNull<[u8]> {
      // SAFETY: per the caller.
      let (all, len) = unsafe { (nearest::Storage::bytes(&raw const (*this).0), (*this).1) };
      NonNull::slice_from_raw_parts(all.cast(), len)
    }
  }
  for n in 1..12_u32 {
    let len = size_of::<Near<[u32]>>() + 2 * size_of::<i32>() + n as usize * size_of::<u32>();
    let storage = First([MaybeUninit::uninit(); 8], len);
    let r = nearest::Region::<Near<[u32]>, _>::new_in(list(false, 0..n), storage);
    assert!(r.iter().copied().eq(0..n));
    assert_eq!(r.byte_len(), len);
  }
}

/// A storage too small for a value panics, and for an image is `Error::Alloc`.
#[test]
fn a_storage_too_small() {
  let big = nearest::Region::new(Lst::new(Near::from_iter(0..16u64)));
  let small = || [MaybeUninit::<nearest::Word>::uninit(); 8];
  fails(|| {
    let _ = nearest::Region::new_in(&*big, small());
  });
  let bytes = big.as_bytes().unwrap();
  assert_eq!(
    nearest::Region::<Lst<u64>, _>::from_bytes_in(bytes, small()).err(),
    Some(Error::Alloc)
  );
  fails(|| {
    // SAFETY: the bytes come from `as_bytes` of a region of the same type that was not edited.
    let _ = unsafe { nearest::Region::<Lst<u64>, _>::from_bytes_unchecked_in(bytes, small()) };
  });
}

/// Bytes used again, after a region edited them and was dropped, and bytes never written: the
/// region zeroes its storage, so its bytes are the same as on the heap, padding included.
#[test]
fn storage_of_any_content() {
  let heap = nearest::Region::new(Block::new(1, [Inst::new(2, [3])], None));
  let mut bytes = [MaybeUninit::<nearest::Word>::uninit(); 33];
  {
    let r = nearest::Region::new_in(&*heap, &mut bytes[1..]);
    assert_eq!(r.as_bytes(), heap.as_bytes());
  }
  {
    let mut r = nearest::Region::<[u32; 16], _>::new_in([0; 16], &mut bytes[1..]);
    **r.edit() = [u32::MAX; 16];
  }
  let r = nearest::Region::new_in(&*heap, &mut bytes[1..]);
  assert_eq!(r.as_bytes(), heap.as_bytes());
}

/// `Storage::grow` is safe: on a `Buf`, a length that it holds already changes nothing, and one
/// that no layout has is refused, before the allocator is asked; an array holds what it holds.
/// Under Miri, a smaller layout given to `Allocator::grow` would copy past the new block.
#[test]
fn a_storage_grows_only_to_more_bytes() {
  use nearest::{Buf, Storage};
  // SAFETY: a live `Buf`.
  let bytes = |b: &Buf<Moving>| unsafe { Buf::bytes(b) };
  let mut b = Buf::new(Moving);
  b.grow(64);
  let block = bytes(&b);
  assert_eq!(block.len(), 64);
  for len in [8, 64, usize::MAX, isize::MAX.cast_unsigned()] {
    b.grow(len);
    assert_eq!(bytes(&b), block);
  }
  b.grow(128);
  assert_eq!(bytes(&b).len(), 128);
  let mut words = [MaybeUninit::<nearest::Word>::uninit(); 2];
  words.grow(17);
  // SAFETY: a live array.
  assert_eq!(unsafe { Storage::bytes(&raw const words) }.len(), 16);
}

/// `Moving`, with the size of each block that it gave.
#[derive(Clone, Default)]
struct Asked(std::rc::Rc<Cell<Vec<usize>>>);

// SAFETY: every block is one of `Moving`.
unsafe impl Allocator for Asked {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    let mut sizes = self.0.take();
    sizes.push(layout.size());
    self.0.set(sizes);
    Moving.allocate(layout)
  }
  unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
    // SAFETY: a block of `Moving`, which fits `layout`.
    unsafe { Moving.deallocate(block, layout) }
  }
}

/// A region is built in one pass and one allocation, in a block made beforehand: twice the bytes of
/// the value are enough, also when none of its lists knows how many items it gets.
#[test]
fn a_region_is_built_in_one_block() {
  let inst = |i: u32| Inst::new(i as u8, list(false, 0..i % 5));
  let block = |b: u32| Block::new(b, list(false, (0..b % 9).map(inst)), None);
  let blocks = || Lst::<Block>::new(list(false, (0..20).map(block)));
  let len = region(blocks()).byte_len();
  let asked = Asked::default();
  let mut buf = nearest::Buf::new(asked.clone());
  nearest::Storage::grow(&mut buf, 2 * len);
  let r = nearest::Region::new_in(blocks(), buf);
  assert_eq!(asked.0.take(), [2 * len]);
  assert_eq!(r.as_bytes(), region(&*r).as_bytes());
}

/// A region zeroes its storage as it uses it, and little ahead, so that a large one stays untouched
/// after the bytes in use.
#[test]
fn a_region_leaves_the_storage_that_it_does_not_use() {
  let mut words = vec![MaybeUninit::<nearest::Word>::uninit(); 4096];
  // SAFETY: the words are of the vector, and of any bytes.
  unsafe { words.as_mut_ptr().write_bytes(0xff, words.len()) };
  let used = {
    let items = Near::from_iter((0..=255).cycle().take(10_000));
    let mut r = nearest::Region::new_in(Lst::<u8>::new(items), &mut words[..]);
    r.edit().items().push(1);
    r.byte_len().div_ceil(size_of::<nearest::Word>())
  };
  // SAFETY: each word has eight bytes, which were all written above.
  let untouched =
    |word: &MaybeUninit<nearest::Word>| unsafe { *word.as_ptr().cast::<u64>() } == u64::MAX;
  let left = words.iter().rev().take_while(|&word| untouched(word)).count();
  assert!(left + 512 >= words.len() - used, "{left} words left, {used} used");
}

/// A clone asks for one block, with the bytes that the region zeroed for its next edits and not the
/// room of `reserve`, and zeroes its own when an edit uses them, as the region does.
#[test]
fn a_clone_leaves_the_reserved_room() {
  let asked = Asked::default();
  let mut r = nearest::Region::new_in(Lst::<u8>::new([1, 2]), nearest::Buf::new(asked.clone()));
  r.reserve(4096);
  asked.0.take();
  let mut copy = r.clone();
  // The first growth of a region is 64 bytes.
  assert_eq!(asked.0.take(), [64]);
  r.edit().items().push(3);
  copy.edit().items().push(3);
  assert_eq!((copy.as_bytes(), asked.0.take()), (r.as_bytes(), vec![]));
  assert_eq!(copy.items[..], [1, 2, 3]);
}

/// A clone has bytes of its own, in every storage: an edit of the region does not reach it.
#[test]
fn a_clone_has_bytes_of_its_own() {
  fn own<S: nearest::Storage + Clone>(mut r: nearest::Region<Block, S>) {
    let copy = r.clone();
    assert_ne!(root(&*copy), root(&*r));
    r.edit().insts().at(0).args().push(11);
    assert_eq!((args(&r), args(&copy)), (vec![vec![10, 11]], vec![vec![10]]));
  }
  own(region(Block::new(0, [Inst::new(1, [10])], None)));
  own(nearest::Region::new_in(
    Block::new(0, [Inst::new(1, [10])], None),
    [MaybeUninit::<nearest::Word>::uninit(); 32],
  ));
}

/// Bytes that `reserve` made room for are used where they are: a storage that holds the bytes a
/// growth needs is not asked for more, so the block of `Moving`, which moves on every growth,
/// stays where it is until the region holds more.
#[test]
fn reserve_keeps_the_bytes_where_they_are() {
  let mut r = region(Lst::<u32>::new([0]));
  let reserved = r.byte_len() + 1000;
  r.reserve(1000);
  let at = root(&*r);
  loop {
    r.edit().items().push(1);
    if r.byte_len() > reserved {
      break;
    }
    assert_eq!(root(&*r), at);
  }
}

// ---------------------------------------------------------------------------------------------
// The code of a storage

/// An array that runs some code when it is asked for more bytes, which it does not give.
struct Hooked<'x> {
  words: [MaybeUninit<nearest::Word>; 16],
  run: &'x dyn Fn(),
}

impl<'x> Hooked<'x> {
  fn new(run: &'x dyn Fn()) -> Self {
    Self { words: [MaybeUninit::uninit(); 16], run }
  }
}

// SAFETY: the bytes are those of an array, which is a storage.
unsafe impl nearest::Storage for Hooked<'_> {
  unsafe fn bytes(this: *const Self) -> NonNull<[u8]> {
    // SAFETY: per the caller.
    unsafe { nearest::Storage::bytes(&raw const (*this).words) }
  }
  fn grow(&mut self, _: usize) {
    (self.run)();
  }
}

#[flat]
#[derive(Debug, PartialEq)]
struct Log {
  names: Near<[Near<str>]>,
  lines: Near<[u64]>,
}

/// The code of a storage may hold a handle of the region that a value is copied from. The copy
/// reads the bytes of that region, so an edit that would move them panics.
#[test]
fn a_region_does_not_grow_while_a_value_of_it_is_copied() {
  let long = "a".repeat(100);
  let mut r = region(Log::new([&*long, &*long], ()));
  let e = r.edit();
  let names = e.names().replace(());
  let lines = Cell::new(Some(e.lines()));
  let push = || {
    if let Some(lines) = lines.take() {
      for i in 0..1000 {
        lines.push(i);
      }
    }
  };
  fails(|| {
    let _ = nearest::Region::<Near<[Near<str>]>, _>::new_in(names, Hooked::new(&push));
  });
  let ran = lines.take().is_none();
  let len = r.lines.len() as u64;
  assert_eq!((ran, len < 1000, &*r), (true, true, &*region(Log::new((), Near::from_iter(0..len)))));
}

/// It may also hold a value that left the region whose storage it is. The storage is borrowed while
/// it grows, so what would read the value then panics: a copy, and a list that comes apart.
#[test]
fn a_value_is_not_read_while_its_region_grows() {
  type Insts<'e, 'x> = Old<'e, Near<[Inst]>, Hooked<'x>>;
  let copy: fn(Insts<'_, '_>) = |old| drop(nearest::Region::<Near<[Inst]>>::new(old));
  let take_apart: fn(Insts<'_, '_>) = |old| assert_eq!(old.into_iter().len(), 1);
  for read in [copy, take_apart] {
    let old: Cell<Option<Insts<'_, '_>>> = Cell::new(None);
    let done = Cell::new(false);
    let run = || {
      if let Some(old) = old.take() {
        read(old);
        done.set(true);
      }
    };
    let value = Block::new(0, [Inst::new(1, [10])], None);
    let mut r = nearest::Region::new_in(value, Hooked::new(&run));
    let e = r.edit();
    old.set(Some(e.insts().replace(())));
    fails(|| {
      for i in 0..100 {
        e.insts().push(Inst::new(i, ()));
      }
    });
    let ran = old.take().is_none();
    let len = e.insts.len();
    assert_eq!((ran, done.get(), ops(e)), (true, false, (0..100).take(len).collect()));
  }
}
