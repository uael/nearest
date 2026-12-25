//! The bytes of a region: a [`Bump`] hands them out, and a [`Sink`] writes to them.

use core::{mem::offset_of, ptr};

use crate::{Offset, Storage, near::offset};

/// The alignment of a region, 8 on every target: of its block, so of byte 0 and of the bytes
/// that `as_bytes` returns, and the largest alignment of a position in it, that of a stored type
/// or of the elements of a list (at most the width of its offset, 8). Positions and addresses
/// then agree modulo 8, so a position aligned for a type is an address aligned for it, and a
/// check by address (`view`, `puns`) is a check by position. The limits of a region and of an
/// `Offset` are multiples of it, so that a position aligned up from below a limit stays below it.
pub const ALIGN: usize = 8;

/// `n`, or the next multiple of `align` after it.
pub const fn align_up(n: usize, align: usize) -> usize {
  (n + align - 1) & !(align - 1)
}

/// `to - from`; positions are at most `isize::MAX`, so it fits.
#[expect(clippy::cast_possible_wrap, reason = "positions are at most `isize::MAX`")]
pub const fn distance(from: usize, to: usize) -> isize {
  to.wrapping_sub(from) as isize
}

/// The most bytes that a region zeroes before it needs them. So few are still in the cache when
/// they are written, and a storage much larger than the region stays untouched.
const STEP: usize = 4096;

/// The bytes of a region and what the region knows of them, without the type of its root: what
/// handles, builders and moved values reach.
///
/// The region zeroes the bytes of its storage itself, as it uses them, so a storage may hold
/// anything: `cap` is the zeroed end, which `alloc` hands out without a call.
///
/// Invariants, also while unwinding: `len <= cap <= max`, and `cap` is at most the bytes of the
/// storage, so every distance fits every pointer of the region; the bytes in `[len, cap)` are
/// zero, and those past `cap` anything.
// In the order written, so that a storage that holds a region holds its `Bump` at another address
// than its own: the address of a `Bump` says which region it is (`Old::emit`).
#[repr(C)]
pub struct Bump<S> {
  /// The address of this `Bump`, written by `Bump::bind` where the region is, before every
  /// edit. Every access of an edit goes through it, so that all of them have the provenance of the
  /// borrow of the region; a handle, whose address is the `Bump`, reads it first.
  pub(crate) me: *const Bump<S>,
  /// Bytes in use.
  len: usize,
  /// Bytes in use or zero.
  cap: usize,
  /// The limit of the region (see [`limit`](crate::flat::limit)).
  max: usize,
  /// The end of the image that the region was loaded from, 0 if it was built: the capacity of
  /// a list whose block starts before it is not trusted (see `List::read`).
  pub(crate) loaded: usize,
  /// Every byte in use is initialized, which `as_bytes` needs. The region writes only
  /// initialized bytes, and keeps the bytes of padding, but an assignment through a `&mut` writes
  /// the padding of its value as uninitialized: handing out a `&mut` that reaches a type with
  /// padding clears it (`Place::handed`).
  pub(crate) init: bool,
  /// The storage grows, or a value of the region is copied into another one (see [`Bump::hold`]).
  busy: bool,
  storage: S,
}

/// The one use of a storage that [`Bump::hold`] allows, until it drops.
pub struct Held<S>(*mut Bump<S>);

impl<S> Drop for Held<S> {
  fn drop(&mut self) {
    // SAFETY: the `Bump` lives as long as this, per `hold`.
    unsafe { (*self.0).busy = false }
  }
}

// SAFETY: `me` is the address of the `Bump` itself, used while the region is borrowed mutably; a
// `Bump` is `Send` or `Sync` as its storage is.
unsafe impl<S: Send> Send for Bump<S> {}
// SAFETY: as above; nothing is written through a shared `Bump`.
unsafe impl<S: Sync> Sync for Bump<S> {}

impl<S: Storage> Bump<S> {
  /// No bytes in use in `storage`, for a region of at most `max` bytes, a multiple of [`ALIGN`]
  /// that every distance fits.
  #[inline]
  pub(crate) const fn new(storage: S, max: usize) -> Self {
    const { assert!(offset_of!(Self, storage) != 0, "a `Bump` in the storage has its address") };
    Self { me: ptr::null(), len: 0, cap: 0, max, loaded: 0, init: true, busy: false, storage }
  }

  /// A region of at most `max` bytes in `storage` holding a copy of the `len` bytes at `src`, its
  /// image, or `None` if the storage does not give that many.
  ///
  /// # Safety
  /// `src` is valid for reading `len` bytes, outside `storage`, and `len <= max`.
  pub(crate) unsafe fn copy_of(storage: S, max: usize, src: *const u8, len: usize) -> Option<Self> {
    let mut bump = Self::new(storage, max);
    // SAFETY: `bump` lives, and nothing borrows it.
    if !unsafe { Self::have(&raw mut bump, len, len) } {
      return None;
    }
    // SAFETY: the storage holds at least `len` bytes, and `src` is not in it.
    unsafe { ptr::copy_nonoverlapping(src, Self::ptr(&raw mut bump), len) };
    (bump.len, bump.cap, bump.loaded) = (len, len, len);
    Some(bump)
  }

  /// Writes `me` where the `Bump` is now, and returns it.
  #[inline]
  pub(crate) const fn bind(&mut self) -> *mut Self {
    let me = &raw mut *self;
    self.me = me;
    me
  }

  /// Bytes in use.
  #[inline]
  pub(crate) const fn len(&self) -> usize {
    self.len
  }

  /// Byte 0, for writing through `this`.
  ///
  /// # Safety
  /// `this` points to a live `Bump`.
  #[inline]
  pub(crate) unsafe fn ptr(this: *mut Self) -> *mut u8 {
    // SAFETY: per the caller.
    unsafe { S::bytes(&raw const (*this).storage).cast().as_ptr() }
  }

  /// Byte 0, for reading.
  pub(crate) fn base(&self) -> *const u8 {
    // SAFETY: the storage is live; the bytes are only read.
    unsafe { S::bytes(&raw const self.storage).cast().as_ptr() }
  }

  /// `size` zeroed bytes (bytes past `len` are never written) whose byte `inset` is aligned to
  /// `align`; returns their position.
  ///
  /// This and what it calls take a pointer, not a `&mut self`: the code of a storage runs while it
  /// grows, and an [`Old`](crate::Old) that it holds reads the `Bump` then.
  ///
  /// # Safety
  /// `this` points to a live `Bump`, which nothing borrows.
  #[inline]
  pub(crate) unsafe fn alloc(this: *mut Self, size: usize, align: usize, inset: usize) -> usize {
    // SAFETY: per the caller; each access ends with its statement.
    unsafe {
      let at = align_up((*this).len + inset, align) - inset;
      let end = at.saturating_add(size);
      if end > (*this).cap {
        Self::extend(this, end);
      }
      (*this).len = end;
      at
    }
  }

  /// Gives back the bytes in use from `end` on.
  ///
  /// # Safety
  /// `this` points to a live `Bump`, whose bytes from `end` to its length are zero, and
  /// hold no value.
  pub(crate) const unsafe fn truncate(this: *mut Self, end: usize) {
    // SAFETY: per the caller.
    unsafe { (*this).len = end }
  }

  /// Keeps the storage for one use, until the guard drops: to grow, or to be read while a value of
  /// the region is copied into another one. Both run the code of a storage or of an allocator,
  /// and safe code there may hold a handle or an [`Old`](crate::Old) of this very region: the
  /// growth would move the bytes under the copy, and the copy would read a storage that is
  /// borrowed.
  ///
  /// # Panics
  /// If the storage is in use.
  ///
  /// # Safety
  /// `this` points to a `Bump` that lives as long as the guard.
  pub(crate) unsafe fn hold(this: *mut Self) -> Held<S> {
    // SAFETY: per the caller.
    unsafe {
      assert!(!(*this).busy, "a storage or an allocator used a region that waits for it");
      (*this).busy = true;
    }
    Held(this)
  }

  /// Makes `end` bytes available.
  ///
  /// # Panics
  /// As for [`grow`](Self::grow).
  ///
  /// # Safety
  /// As for [`alloc`](Self::alloc).
  #[cold]
  unsafe fn extend(this: *mut Self, end: usize) {
    // SAFETY: per the caller.
    unsafe {
      if !Self::fill(this, end) {
        Self::refuse(this, end);
      }
    }
  }

  /// Makes `end` bytes available, if the storage gives them: zeroes the bytes past `cap`, as many
  /// again as there are, but from 64 to [`STEP`] unless `end` needs more, asking the storage for
  /// more first if it holds fewer than `end`. Returns whether they are, and otherwise zeroes what
  /// the storage holds.
  ///
  /// # Safety
  /// As for [`alloc`](Self::alloc).
  unsafe fn fill(this: *mut Self, end: usize) -> bool {
    // SAFETY: per the caller; the bytes from `cap` to `to` are those of the storage.
    unsafe {
      let (cap, max) = ((*this).cap, (*this).max);
      if end > max {
        return false;
      }
      Self::ask(this, end);
      let to = end.max(cap + cap.clamp(64, STEP)).min(max).min(Self::room(this));
      if to > cap {
        Self::ptr(this).add(cap).write_bytes(0, to - cap);
        (*this).cap = to;
      }
      to >= end
    }
  }

  /// How many bytes the region can take without a growth of its storage: `more` or above, if the
  /// storage gives them, and otherwise a half of `more`, a quarter, and so on, for an allocator
  /// that is near its limit. It counts at most as many as are in use, or 64, so that a list which
  /// begins in a large storage does not grow as if all of it were its own.
  ///
  /// # Safety
  /// As for [`alloc`](Self::alloc).
  pub(crate) unsafe fn ahead(this: *mut Self, mut more: usize) -> usize {
    // SAFETY: per the caller.
    unsafe {
      loop {
        let end = (*this).len.saturating_add(more).min((*this).max);
        if Self::ask(this, end) {
          let (len, max) = ((*this).len, (*this).max);
          return (Self::room(this).min(max) - len).min(len.max(64));
        }
        more /= 2;
      }
    }
  }

  /// [`have`](Self::have) for an edit, which wants twice the bytes that the storage holds, and at
  /// least 64.
  ///
  /// # Safety
  /// As for [`alloc`](Self::alloc).
  unsafe fn ask(this: *mut Self, end: usize) -> bool {
    // SAFETY: per the caller.
    unsafe { Self::have(this, end, end.max(Self::room(this).saturating_mul(2)).max(64)) }
  }

  /// Makes the storage hold at least `end` bytes, asking it for `want`, at most the limit, or for
  /// `end` if it does not give `want`: a storage of a fixed size may hold what is needed, not what
  /// a growth would like.
  ///
  /// # Panics
  /// If `end` is past the limit, or the storage does not give the bytes.
  ///
  /// # Safety
  /// As for [`alloc`](Self::alloc).
  pub(crate) unsafe fn grow(this: *mut Self, end: usize, want: usize) {
    // SAFETY: per the caller.
    unsafe {
      if end > (*this).max || !Self::have(this, end, want) {
        Self::refuse(this, end);
      }
    }
  }

  /// Panics, since the region cannot have `end` bytes. The value is as it was.
  ///
  /// # Safety
  /// `this` points to a live `Bump`.
  #[cold]
  unsafe fn refuse(this: *const Self, end: usize) -> ! {
    // SAFETY: per the caller.
    let max = unsafe { (*this).max };
    assert!(end <= max, "region exceeds what its pointers reach");
    panic!("region exceeds what its storage gives");
  }

  /// [`grow`](Self::grow) without the panics: whether the storage holds the bytes, as its
  /// `bytes` says. A storage that holds `end` bytes is not asked for more: `reserve` made them
  /// room.
  ///
  /// # Safety
  /// As for [`alloc`](Self::alloc).
  unsafe fn have(this: *mut Self, end: usize, want: usize) -> bool {
    // SAFETY: per the caller; only the storage is borrowed while it grows.
    unsafe {
      if Self::room(this) < end {
        let _held = Self::hold(this);
        // Not `clamp`: a limit below 64 (an `Offset` of the user's) is not a reason to panic.
        let want = want.min((*this).max);
        (*this).storage.grow(want);
        if Self::room(this) < end && end < want {
          (*this).storage.grow(end);
        }
      }
      Self::room(this) >= end
    }
  }

  /// The bytes that the storage holds.
  ///
  /// # Safety
  /// `this` points to a live `Bump`.
  unsafe fn room(this: *const Self) -> usize {
    // SAFETY: per the caller.
    unsafe { S::bytes(&raw const (*this).storage).len() }
  }
}

/// The bytes in use, in a clone of the storage, which is asked for as many bytes as the region
/// zeroed, so that the copy has room for a small edit too: `extend` zeroes it when one needs it.
impl<S: Storage + Clone> Clone for Bump<S> {
  fn clone(&self) -> Self {
    let mut copy = Self::new(self.storage.clone(), self.max);
    // SAFETY: `copy` lives, and nothing borrows it; its storage holds at least `self.len` bytes
    // once `grow` returns, which are its own, so not those of `self`. They are copied as they are,
    // initialized or not.
    unsafe {
      Self::grow(&raw mut copy, self.len, self.cap);
      ptr::copy_nonoverlapping(self.base(), Self::ptr(&raw mut copy), self.len);
    }
    (copy.len, copy.cap) = (self.len, self.len);
    (copy.loaded, copy.init) = (self.loaded, self.init);
    copy
  }
}

/// Where values are written: a region's buffer, reached through a raw pointer so that no
/// reference to it outlives a statement.
pub struct Sink<S> {
  buf: *mut Bump<S>,
  /// How many values with pointers came from another place of the region. What they point to stayed
  /// where it was, so it does not stand after them (see
  /// [`List::extend`](crate::list::List::extend)).
  pub(crate) moved: usize,
  /// The alignments of what was allocated, one bit each, but for those that a list that
  /// grows set aside.
  pub(crate) aligned: usize,
}

impl<S: Storage> Sink<S> {
  /// # Safety
  /// `buf` points to a live `Bump` while the sink is used, and every access to that `Bump`
  /// meanwhile goes through `buf` (its `me` during an edit).
  #[inline]
  pub(crate) const unsafe fn new(buf: *mut Bump<S>) -> Self {
    Self { buf, moved: 0, aligned: 0 }
  }

  #[inline]
  pub(crate) const fn buf(&self) -> *mut Bump<S> {
    self.buf
  }

  /// `size` bytes whose byte `inset` is aligned to `align`; returns their position.
  #[inline]
  pub(crate) fn alloc(&mut self, size: usize, align: usize, inset: usize) -> usize {
    self.aligned |= align;
    // SAFETY: `buf` is live per `new`, and this reborrow ends with the statement.
    unsafe { Bump::alloc(self.buf, size, align, inset) }
  }

  /// The largest alignment that was allocated, since [`List::extend`](crate::list::List::extend)
  /// last began a tail: what moves by a multiple of it stays aligned.
  #[inline]
  pub(crate) const fn unit(&self) -> usize {
    1 << (self.aligned | 1).ilog2()
  }

  /// # Safety
  /// `at + size_of::<P>()` is within the allocated bytes.
  #[inline]
  pub(crate) unsafe fn write<P: Copy>(&mut self, at: usize, v: P) {
    // SAFETY: in bounds per the caller.
    unsafe { Bump::ptr(self.buf).add(at).cast::<P>().write_unaligned(v) }
  }

  /// Points the pointer of `O` at `at` to `pointee`.
  ///
  /// # Safety
  /// `at` holds a pointer field of `O`.
  #[inline]
  pub(crate) unsafe fn link<O: Offset>(&mut self, at: usize, pointee: usize) {
    offset::<O>();
    // SAFETY: forwarded; the distance fits `O` because the region is within its limit.
    unsafe { self.write(at, O::from_isize(distance(at, pointee))) }
  }

  /// Writes the length of a list or a string, an `O`, at `at`.
  ///
  /// # Safety
  /// `at + size_of::<O>()` is within the allocated bytes.
  #[inline]
  pub(crate) unsafe fn write_len<O: Offset>(&mut self, at: usize, len: usize) {
    offset::<O>();
    // SAFETY: forwarded; a length within the region fits `O`.
    unsafe { self.write(at, O::from_isize(len.cast_signed())) }
  }
}

/// The position a pointer of `O` at `at` points to.
///
/// # Safety
/// `at` holds a non-null pointer of `O` in `buf`.
pub unsafe fn aim<O: Offset, S: Storage>(buf: *mut Bump<S>, at: usize) -> usize {
  offset::<O>();
  // SAFETY: per the caller.
  let off = unsafe { Bump::ptr(buf).add(at).cast::<O>().read_unaligned() };
  at.wrapping_add_signed(off.to_isize())
}

/// The length of a list or a string, an `O` at `at`.
///
/// # Safety
/// `at` holds that length in `buf`.
pub unsafe fn read_len<O: Offset, S: Storage>(buf: *mut Bump<S>, at: usize) -> usize {
  offset::<O>();
  // SAFETY: per the caller.
  unsafe { Bump::ptr(buf).add(at).cast::<O>().read_unaligned().to_isize().cast_unsigned() }
}
