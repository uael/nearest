//! The integration tests again, with every region in a `Buf` of an allocator written here, and
//! regions in arrays and slices: what `Allocator` asks of an implementation is all a region needs,
//! and a region moves with bytes of its own.
#![expect(clippy::many_single_char_names, reason = "short names for regions and models")]

use std::{
  alloc::{AllocError, Allocator, Global, Layout},
  mem::MaybeUninit,
  ptr::NonNull,
};

use nearest::Error;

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
    [MaybeUninit::<Word>::uninit(); 32],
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
  let mut bytes = vec![MaybeUninit::<Word>::uninit(); 32];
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
  let r = nearest::Region::new_in(Lst::<u8>::new([1, 2]), [MaybeUninit::<Word>::uninit(); 2]);
  assert_eq!(r.items[..], [1, 2]);
}

/// A storage too small for a value panics, and for an image is `Error::Alloc`.
#[test]
fn a_storage_too_small() {
  let big = nearest::Region::new(Lst::new(Near::from_iter(0..16u64)));
  let small = || [MaybeUninit::<Word>::uninit(); 8];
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
  let mut bytes = [MaybeUninit::<Word>::uninit(); 33];
  {
    let r = nearest::Region::new_in(&*heap, &mut bytes[1..]);
    assert_eq!(r.as_bytes(), heap.as_bytes());
  }
  {
    let mut r = nearest::Region::<[u32; 16], _>::new_in([0; 16], &mut bytes[1..]);
    *r.edit() = [u32::MAX; 16];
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
  let bytes = |b: &mut Buf<Moving>| unsafe { Buf::bytes(b) };
  let mut b = Buf::new(Moving);
  assert!(b.grow(64));
  let block = bytes(&mut b);
  assert_eq!(block.len(), 64);
  assert!(b.grow(8) && b.grow(64));
  assert!(!b.grow(usize::MAX) && !b.grow(isize::MAX.cast_unsigned()));
  assert_eq!(bytes(&mut b), block);
  assert!(b.grow(128));
  assert_eq!(bytes(&mut b).len(), 128);
  let mut words = [MaybeUninit::<Word>::uninit(); 2];
  assert!(words.grow(8) && words.grow(16) && !words.grow(17));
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
    [MaybeUninit::<Word>::uninit(); 32],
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

/// An empty `Buf` gives no byte, at an address aligned to 8, as byte 0 of every storage is.
#[test]
fn an_empty_buf_is_aligned() {
  use nearest::{Buf, Storage};
  let b = Buf::new(Moving);
  // SAFETY: a live `Buf`.
  let bytes = unsafe { Buf::bytes(&raw const b) };
  assert!(bytes.is_empty() && bytes.cast::<u8>().addr().get().is_multiple_of(8));
  // SAFETY: no element, at an address aligned for `u64`.
  let words = unsafe { core::slice::from_raw_parts(bytes.cast::<u64>().as_ptr(), 0) };
  assert_eq!(words, [0u64; 0]);
}
