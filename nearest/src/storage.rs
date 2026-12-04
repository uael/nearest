use core::{
  alloc::{Allocator, Layout},
  mem::MaybeUninit,
  ptr::{self, NonNull},
};

use crate::flat::ALIGN;

/// The memory of a region: a run of bytes, which may grow.
///
/// [`Buf`] keeps them in a block of an allocator. An array or a borrowed slice of
/// `MaybeUninit<U>`, for a `U` aligned to 8 bytes or more, keeps them where it is: in the region
/// for an array, which moves its bytes with it, and in a buffer of your own for a slice, without
/// a heap. A region holds a value whose pointers are relative to their own address, so its bytes
/// may move with the storage between two uses of the region.
///
/// A region zeroes every byte that its storage gives it, when it takes the storage and when the
/// storage grows, so the bytes may hold anything, initialized or not.
///
/// ```
/// use core::mem::MaybeUninit;
///
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Msg { id: u8, body: Near<str> }
///
/// #[repr(C, align(8))]
/// #[derive(Clone, Copy)]
/// struct Word([u8; 8]); // `u64` is aligned to 8 on 64-bit targets only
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
/// [`bytes`](Self::bytes) returns the bytes of the storage at `this`: at most `isize::MAX` of
/// them, byte 0 aligned to 8, valid for reads, and for writes where `this` is. They keep their
/// address and their content until the storage grows, moves or is dropped, and nothing but a
/// pointer from `bytes` reaches them meanwhile.
///
/// [`grow`](Self::grow) returns `false` and changes nothing, or `true` with at least `len` bytes,
/// those there were keeping their content.
pub unsafe trait Storage {
  /// The bytes of the storage at `this`.
  ///
  /// # Safety
  /// `this` points to a live storage.
  unsafe fn bytes(this: *mut Self) -> NonNull<[u8]>;

  /// Makes at least `len` bytes, more than there are: whether it could.
  fn grow(&mut self, len: usize) -> bool;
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

/// The layout of a block of `size` bytes: aligned to [`ALIGN`].
const fn layout(size: usize) -> Layout {
  // SAFETY: `ALIGN` is a power of two, and `size` is the size of a block that the allocator gave,
  // or that a region asks for, at most the limit of the region, at most `isize::MAX`.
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

// SAFETY: a block of an allocator is at most `isize::MAX` bytes, here aligned to `ALIGN`, 8, and
// the storage's alone; `grow` keeps its bytes, and moves it only when it returns `true`.
unsafe impl<A: Allocator> Storage for Buf<A> {
  unsafe fn bytes(this: *mut Self) -> NonNull<[u8]> {
    // SAFETY: per the caller.
    unsafe { (*this).block }
  }

  fn grow(&mut self, len: usize) -> bool {
    let block = if self.block.is_empty() {
      self.alloc.allocate(layout(len))
    } else {
      // SAFETY: the block is of this allocator, as long as it says, and shorter than `len`.
      unsafe { self.alloc.grow(self.block.cast(), layout(self.block.len()), layout(len)) }
    };
    block.map(|block| self.block = block).is_ok()
  }
}

impl<A: Allocator> Drop for Buf<A> {
  fn drop(&mut self) {
    if !self.block.is_empty() {
      // SAFETY: the block is of this allocator, and as long as it says.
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
      let block = copy.alloc.allocate(layout(self.block.len()));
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

/// Rejects, at compile time, an element of an array or a slice that is a storage but is aligned
/// to less than [`ALIGN`].
const fn aligned_element<U>() {
  const {
    assert!(align_of::<U>() >= ALIGN, "a storage of `MaybeUninit<U>` needs `U` aligned to 8");
  };
}

// SAFETY: the array is its bytes, at most `isize::MAX` as any value, aligned to 8 since `U` is;
// `MaybeUninit` holds any bytes. They are where the array is, and reached through `this`. It does
// not grow.
unsafe impl<U, const N: usize> Storage for [MaybeUninit<U>; N] {
  unsafe fn bytes(this: *mut Self) -> NonNull<[u8]> {
    aligned_element::<U>();
    // SAFETY: per the caller, `this` is not null.
    unsafe { NonNull::slice_from_raw_parts(NonNull::new_unchecked(this.cast()), size_of::<Self>()) }
  }

  fn grow(&mut self, _: usize) -> bool {
    false
  }
}

// SAFETY: as for an array, for the slice that the reference borrows, whose bytes are reached
// through it.
unsafe impl<U> Storage for &mut [MaybeUninit<U>] {
  unsafe fn bytes(this: *mut Self) -> NonNull<[u8]> {
    aligned_element::<U>();
    // SAFETY: per the caller, `this` holds a reference, so not null.
    unsafe {
      let slice = &raw mut **this;
      NonNull::slice_from_raw_parts(
        NonNull::new_unchecked(slice.cast()),
        slice.len() * size_of::<U>(),
      )
    }
  }

  fn grow(&mut self, _: usize) -> bool {
    false
  }
}
