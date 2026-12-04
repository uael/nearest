use core::{
  alloc::{Allocator, Layout},
  mem::MaybeUninit,
  ptr::{self, NonNull},
};

use crate::flat::ALIGN;

/// The memory of a region: a run of bytes, which may grow.
///
/// [`Buf`] keeps them in a block of an allocator. An array or a borrowed slice of
/// `MaybeUninit<Word>` keeps them where it is: in the region for an array, which moves its bytes
/// with it, and in a buffer of your own for a slice, without a heap. A region holds a value whose
/// pointers are relative to their own address, so its bytes may move with the storage between two
/// uses of the region. Each length of an array is a type of its own, for which the code of a
/// region is compiled again; a slice is one type for every length.
///
/// A region zeroes the bytes of its storage as it uses them, so they may hold anything,
/// initialized or not.
///
/// ```
/// use core::mem::MaybeUninit;
///
/// use nearest::{Near, Region, Word, flat};
///
/// #[flat]
/// struct Msg { id: u8, body: Near<str> }
///
/// // 64 bytes in the region itself, which moves them with it.
/// let mut r = Region::new_in(Msg::new(1, "hi"), [MaybeUninit::<Word>::uninit(); 8]);
/// r.edit().body().set("hello");
/// let moved = Box::new(r);
/// assert_eq!(&*moved.body, "hello");
/// // Or in a buffer of your own.
/// let mut bytes = [MaybeUninit::<Word>::uninit(); 8];
/// let r = Region::new_in(Msg::new(2, "hey"), &mut bytes[..]);
/// assert_eq!(&*r.body, "hey");
/// ```
///
/// # Safety
///
/// [`bytes`](Self::bytes) only reads `*this`, which may come from a shared reference, and returns
/// the bytes of the storage there: at most `isize::MAX` of them, byte 0 aligned to 8 if there are
/// any, valid for reads, and for writes if `this` allows writes. They are this storage value's
/// alone: no other value, a clone or a copy of it included, reaches them while it holds them, and
/// nothing but a pointer from `bytes` reaches them. They keep their content, every byte of it,
/// while the storage lives, also when it grows or moves, and a clone holds a copy of them, as many
/// with the same content. They keep their address until the storage grows or moves.
///
/// [`grow`](Self::grow) returns whether the storage holds at least `len` bytes once it returns. It
/// changes nothing if the storage holds them already, if it returns `false`, or if it unwinds;
/// otherwise it may add bytes.
pub unsafe trait Storage {
  /// The bytes of the storage at `this`.
  ///
  /// # Safety
  /// `this` points to a live storage.
  unsafe fn bytes(this: *const Self) -> NonNull<[u8]>;

  /// Makes at least `len` bytes: whether the storage holds them. By default, a storage does not
  /// grow.
  fn grow(&mut self, len: usize) -> bool {
    // SAFETY: `self` is a live storage.
    unsafe { Self::bytes(self) }.len() >= len
  }
}

/// A [`Storage`] in a block of the allocator `A`, aligned to 8 bytes on every target: the
/// storage of a region by default, `Buf<Global>`, in the global allocator.
///
/// The block grows with [`Allocator::grow`], which may move it, and goes back to the allocator
/// when the storage is dropped. A block that the allocator does not give leaves the storage as it
/// was.
///
/// ```
/// use std::alloc::System;
///
/// use nearest::{Buf, Near, Region, flat};
///
/// #[flat]
/// struct Msg { id: u8, body: Near<str> }
///
/// let r = Region::new_in(Msg::new(1, "hi"), Buf::new(System));
/// assert_eq!(&*r.body, "hi");
/// ```
pub struct Buf<A: Allocator> {
  /// The block, empty if there is none.
  block: NonNull<[u8]>,
  alloc: A,
}

// SAFETY: the block is the storage's own; a `Buf` is `Send` or `Sync` as its allocator is.
unsafe impl<A: Allocator + Send> Send for Buf<A> {}
// SAFETY: as above; nothing is written through a shared `Buf`.
unsafe impl<A: Allocator + Sync> Sync for Buf<A> {}

/// The layout of the block of a `Buf`, of `size` bytes: aligned to [`ALIGN`].
///
/// # Safety
/// `size` is the size of a layout that `Layout::from_size_align(size, ALIGN)` made.
const unsafe fn layout(size: usize) -> Layout {
  // SAFETY: per the caller.
  unsafe { Layout::from_size_align_unchecked(size, ALIGN) }
}

impl<A: Allocator> Buf<A> {
  /// A storage with no block yet, which `alloc` gives when the region needs it.
  #[must_use]
  pub const fn new(alloc: A) -> Self {
    Self { block: NonNull::slice_from_raw_parts(NonNull::dangling(), 0), alloc }
  }
}

impl<A: Allocator + Default> Default for Buf<A> {
  fn default() -> Self {
    Self::new(A::default())
  }
}

// SAFETY: the block is of the size of a valid layout, so at most `isize::MAX` bytes, aligned to
// `ALIGN`, 8, and the storage's alone: a clone has a block of its own. `grow` asks for a larger
// block only, keeping its bytes, and moves it only when it returns `true`.
unsafe impl<A: Allocator> Storage for Buf<A> {
  unsafe fn bytes(this: *const Self) -> NonNull<[u8]> {
    // SAFETY: per the caller.
    unsafe { (*this).block }
  }

  fn grow(&mut self, len: usize) -> bool {
    if len <= self.block.len() {
      return true;
    }
    let Ok(new) = Layout::from_size_align(len, ALIGN) else { return false };
    let block = if self.block.is_empty() {
      self.alloc.allocate(new)
    } else {
      // SAFETY: the block is of this allocator, of the size of `layout(block.len())`, which is
      // valid and smaller than `new`.
      unsafe { self.alloc.grow(self.block.cast(), layout(self.block.len()), new) }
    };
    // A block larger than asked is used up to `len`, so that its layout stays the one asked.
    block.map(|block| self.block = NonNull::slice_from_raw_parts(block.cast(), len)).is_ok()
  }
}

impl<A: Allocator> Drop for Buf<A> {
  fn drop(&mut self) {
    if !self.block.is_empty() {
      // SAFETY: the block is of this allocator, of the size of a valid layout that fits it.
      unsafe { self.alloc.deallocate(self.block.cast(), layout(self.block.len())) };
    }
  }
}

/// A copy of the bytes, in a block of a clone of the allocator.
///
/// # Panics
/// If the allocator does not give the block.
impl<A: Allocator + Clone> Clone for Buf<A> {
  fn clone(&self) -> Self {
    let mut copy = Self::new(self.alloc.clone());
    if !self.block.is_empty() {
      // SAFETY: the size of the block is that of a valid layout.
      let block = copy.alloc.allocate(unsafe { layout(self.block.len()) });
      let block = block.expect("region exceeds what its allocator gives");
      // SAFETY: both blocks hold `self.block.len()` bytes, and are distinct; the bytes are
      // copied as they are, initialized or not.
      unsafe {
        let (from, to) = (self.block.cast::<u8>(), block.cast::<u8>());
        ptr::copy_nonoverlapping(from.as_ptr(), to.as_ptr(), self.block.len());
      }
      copy.block = NonNull::slice_from_raw_parts(block.cast(), self.block.len());
    }
    copy
  }
}

/// Eight bytes, aligned to 8 on every target, without padding: the element of an array or a
/// slice that holds the bytes of a region, `[MaybeUninit<Word>; N]` or `&mut [MaybeUninit<Word>]`.
///
/// A move or a copy of a `MaybeUninit<U>` keeps the bytes of `U` that are not padding, and only
/// those, so the element has none: every byte of the region moves with an array.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct Word {
  _bytes: [u8; 8],
}

const _: () = assert!(size_of::<Word>() == ALIGN && align_of::<Word>() == ALIGN);

// SAFETY: the array is its bytes, at most `isize::MAX` as any value, aligned to 8 since `Word`
// is. `MaybeUninit` holds any bytes, and keeps every one when the array moves or is copied, since
// `Word` has no padding. They are where the array is, and reached through `this`; a copy is
// another array. It does not grow.
unsafe impl<const N: usize> Storage for [MaybeUninit<Word>; N] {
  unsafe fn bytes(this: *const Self) -> NonNull<[u8]> {
    // SAFETY: per the caller, `this` is not null.
    let start = unsafe { NonNull::new_unchecked(this.cast_mut().cast()) };
    NonNull::slice_from_raw_parts(start, size_of::<Self>())
  }
}

// SAFETY: as for an array, for the slice that the reference borrows uniquely, whose bytes are
// reached through it; a move of the reference does not move them.
unsafe impl Storage for &mut [MaybeUninit<Word>] {
  unsafe fn bytes(this: *const Self) -> NonNull<[u8]> {
    // SAFETY: per the caller, `this` holds a reference, so not null; the slice is reached through
    // that reference, which borrows it mutably.
    unsafe {
      let slice = (&raw const **this).cast_mut();
      NonNull::slice_from_raw_parts(
        NonNull::new_unchecked(slice.cast()),
        slice.len() * size_of::<Word>(),
      )
    }
  }
}
