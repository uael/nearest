use core::{
  alloc::{Allocator, Layout},
  mem::MaybeUninit,
  ptr::NonNull,
};

use crate::flat::ALIGN;

/// The memory of a region.
///
/// [`Buf`], the default, is a block of an allocator, and grows. An array of `MaybeUninit<Word>`
/// keeps the bytes in the region itself, so they move with it, and a slice of them is a buffer of
/// your own. These two need no allocator, and do not grow: an edit that needs more bytes panics,
/// and [`Region::from_bytes_in`](crate::Region::from_bytes_in) returns
/// [`Error::Alloc`](crate::Error::Alloc).
///
/// The bytes of a storage may hold anything, because a region zeroes them as it uses them. Each
/// length of an array is a type of its own, for which the code of the region is compiled again. A
/// slice is one type for every length. The code of a storage, or of its allocator, can hold a
/// handle or an [`Old`](crate::Old) of the region that it belongs to. If it uses one while the
/// region waits for that code, to grow or to be read, the region panics.
///
/// The default feature `alloc` makes `Buf<Global>` the storage of a `Region<T>`, and gives it `new`
/// and `from_bytes`. Without the feature a region names its storage, and nothing needs an allocator
/// but a [`Buf`].
///
/// # Safety
///
/// [`bytes`](Self::bytes) only reads `*this`, which may come from a shared reference, and returns
/// the bytes of the storage there: at most `isize::MAX` of them, byte 0 aligned to 8 if there are
/// any, valid for reads, and for writes if `this` allows writes. They are this storage value's
/// alone: no other value, a clone or a copy of it included, reaches them while it holds them, and
/// nothing but a pointer from `bytes` reaches them. They keep their content, every byte of it,
/// while the storage lives, also when it grows or moves. They keep their address until the storage
/// grows or moves.
///
/// [`grow`](Self::grow) keeps the content of the bytes there were, whether it adds bytes or not,
/// and also when it unwinds. A region reads from `bytes` how many there are once it returns.
///
/// # Examples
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
pub unsafe trait Storage {
  /// Returns the bytes of the storage at `this`.
  ///
  /// # Safety
  ///
  /// `this` must point to a live storage.
  unsafe fn bytes(this: *const Self) -> NonNull<[u8]>;

  /// Makes the storage hold at least `len` bytes, if it can.
  ///
  /// By default it does nothing: the storage does not grow.
  fn grow(&mut self, _len: usize) {}
}

/// A [`Storage`] in a block of the allocator `A`.
///
/// `Buf<Global>`, in the global allocator, is the storage of a region that names none. The block is
/// aligned to 8 bytes on every target. It grows with [`Allocator::grow`], which may move it, and
/// goes back to the allocator when the storage is dropped. When the allocator does not give a
/// block, the storage stays as it was.
///
/// A region asks for a block of twice the size when it runs out of room. If you know about how many
/// bytes it takes, as a parser does from the length of its input, make the block first with
/// [`grow`](Storage::grow): then the region is built in one allocation.
///
/// # Examples
///
/// ```
/// use std::alloc::System;
///
/// use nearest::{Buf, Near, Region, Storage, flat};
///
/// #[flat]
/// struct Msg { id: u8, body: Near<str> }
///
/// let r = Region::new_in(Msg::new(1, "hi"), Buf::new(System));
/// assert_eq!(&*r.body, "hi");
///
/// // The words of a text, in one block. It has more bytes than the words can take, because their
/// // list takes room ahead while it grows.
/// let text = "a parser knows how long its input is";
/// let mut block = Buf::new(System);
/// block.grow(16 * text.len());
/// let words = Region::<Near<[Near<str>]>, _>::new_in(Near::from_iter(text.split(' ')), block);
/// assert_eq!(&*words[6], "input");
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
  /// Makes a storage without a block, which `alloc` gives when a region needs it.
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
// block only, and keeps its bytes: it changes the block only once the allocator gave one.
unsafe impl<A: Allocator> Storage for Buf<A> {
  unsafe fn bytes(this: *const Self) -> NonNull<[u8]> {
    // SAFETY: per the caller.
    unsafe { (*this).block }
  }

  fn grow(&mut self, len: usize) {
    if len <= self.block.len() {
      return;
    }
    let Ok(new) = Layout::from_size_align(len, ALIGN) else { return };
    let block = if self.block.is_empty() {
      self.alloc.allocate(new)
    } else {
      // SAFETY: the block is of this allocator, of the size of `layout(block.len())`, which is
      // valid and smaller than `new`.
      unsafe { self.alloc.grow(self.block.cast(), layout(self.block.len()), new) }
    };
    // A block larger than asked is used up to `len`, so that its layout stays the one asked.
    if let Ok(block) = block {
      self.block = NonNull::slice_from_raw_parts(block.cast(), len);
    }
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

/// Makes a storage without a block, in a clone of the allocator.
///
/// A clone of a region copies the bytes that it uses there.
impl<A: Allocator + Clone> Clone for Buf<A> {
  fn clone(&self) -> Self {
    Self::new(self.alloc.clone())
  }
}

/// Eight bytes aligned to 8: the element of a [`Storage`] that is an array or a slice.
///
/// Such a storage is a `[MaybeUninit<Word>; N]` or a `&mut [MaybeUninit<Word>]`. Moving a
/// `MaybeUninit<U>` keeps the bytes of `U` except its padding, so a `Word` has none, on any target:
/// every byte of a region moves with its array.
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
