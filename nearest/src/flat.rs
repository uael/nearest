use core::{
  convert::Infallible,
  marker::PhantomData,
  mem::{self, MaybeUninit, needs_drop, offset_of},
  num::NonZero,
  ptr, slice,
};

use puns::{
  Pun,
  num::{
    f32be, f32le, f64be, f64le, i16be, i16le, i32be, i32le, i64be, i64le, i128be, i128le, u8c,
    u8in, u16be, u16bec, u16le, u16lec, u24be, u24bec, u24le, u24lec, u32be, u32bec, u32le, u32lec,
    u48be, u48bec, u48le, u48lec, u64be, u64bec, u64le, u64lec, u128be, u128bec, u128le, u128lec,
  },
};

use crate::{
  Near, Offset, Storage,
  edit::{Handle, Place, Plain},
  near::offset,
};

/// The alignment of a region, 8 on every target: of its block, so of byte 0 and of the bytes
/// that `as_bytes` returns, and the largest alignment of a position in it, that of a stored type
/// or of the elements of a list (at most the width of its offset, 8). Positions and addresses
/// then agree modulo 8, so a position aligned for a type is an address aligned for it, and a
/// check by address (`view`, `puns`) is a check by position. The limits of a region and of an
/// `Offset` are multiples of it, so that a position aligned up from below a limit stays below it.
pub const ALIGN: usize = 8;

/// The largest region with a `T` at its root, a multiple of [`ALIGN`]: what the pointers of the
/// root reach, and at most `isize::MAX` bytes, like any allocation. Every pointer below the root
/// is at least as wide (see [`fits_behind`]), so every distance inside the region fits its
/// pointer.
#[expect(clippy::cast_possible_truncation, reason = "at most `isize::MAX`")]
pub const fn limit<T: Flat>() -> usize {
  let most = isize::MAX as u64 & !(ALIGN as u64 - 1);
  (if T::REACH < most { T::REACH } else { most }) as usize
}

const fn align_up(n: usize, align: usize) -> usize {
  (n + align - 1) & !(align - 1)
}

/// `to - from`; positions are at most `isize::MAX`, so it fits.
#[expect(clippy::cast_possible_wrap, reason = "positions are at most `isize::MAX`")]
pub const fn distance(from: usize, to: usize) -> isize {
  to.wrapping_sub(from) as isize
}

/// Whether a region can hold a `T` at an address aligned for it: `T` is not more aligned than the
/// block, [`ALIGN`].
pub const fn aligned<T>() -> bool {
  align_of::<T>() <= ALIGN
}

/// Rejects, at compile time, types a region cannot hold.
pub const fn fits<T>() {
  const {
    assert!(aligned::<T>(), "a region holds only types aligned to at most 8 bytes");
    assert!(size_of::<T>() != 0, "a region holds only types of non-zero size");
    assert!(!needs_drop::<T>(), "a region holds only types without drop glue");
  };
}

/// Rejects, at compile time, a `T` that a pointer of `O` cannot lead to: one that a region cannot
/// hold, or that holds a pointer that reaches less. The pointers of the root bound the region, so
/// what they reach may only grow going down.
pub const fn fits_behind<T: Flat, O: Offset>() {
  fits::<T>();
  offset::<O>();
  const {
    assert!(T::REACH >= O::LIMIT, "a `Near` cannot lead to a type holding a narrower `Near`");
  };
}

/// The [`REACH`](Flat::REACH) of a type whose fields have those of `fields`: the least one.
#[must_use]
pub const fn reach(fields: &[u64]) -> u64 {
  let (mut least, mut i) = (u64::MAX, 0);
  while i < fields.len() {
    if fields[i] < least {
      least = fields[i];
    }
    i += 1;
  }
  least
}

/// The offset of a field of a variant of the enum `T`, in the type that the compiler has.
#[must_use]
pub const fn variant_offset<T: Pun>(variant: usize, field: usize) -> usize {
  T::LAYOUT.variant_field(variant, field).offset()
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
  /// The limit of the region (see [`limit`]).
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
  pub(crate) const fn bind(&mut self) -> *mut Self {
    let me = &raw mut *self;
    self.me = me;
    me
  }

  /// Bytes in use.
  pub(crate) const fn len(&self) -> usize {
    self.len
  }

  /// Byte 0, for writing through `this`.
  ///
  /// # Safety
  /// `this` points to a live `Bump`.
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
  unsafe fn ahead(this: *mut Self, mut more: usize) -> usize {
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
  /// where it was, so it does not stand after them (see [`List::extend`]).
  pub(crate) moved: usize,
  /// The alignments of what was allocated, one bit each, but for those that a [`Tail`] set aside.
  aligned: usize,
}

impl<S: Storage> Sink<S> {
  /// # Safety
  /// `buf` points to a live `Bump` while the sink is used, and every access to that `Bump`
  /// meanwhile goes through `buf` (its `me` during an edit).
  pub(crate) const unsafe fn new(buf: *mut Bump<S>) -> Self {
    Self { buf, moved: 0, aligned: 0 }
  }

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

  /// The largest alignment that was allocated, since [`List::extend`] last began a tail: what moves
  /// by a multiple of it stays aligned.
  const fn unit(&self) -> usize {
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
unsafe fn read_len<O: Offset, S: Storage>(buf: *mut Bump<S>, at: usize) -> usize {
  offset::<O>();
  // SAFETY: per the caller.
  unsafe { Bump::ptr(buf).add(at).cast::<O>().read_unaligned().to_isize().cast_unsigned() }
}

/// Makes the enum at `at` its `V`th variant: writes its tag, and no other byte. An enum whose tag
/// is in a niche of a field, such as an `Option` of a pointer, has it there.
///
/// # Safety
/// `at` is allocated in the sink for a `T`, and the fields of that variant are written there,
/// before or after.
pub unsafe fn write_tag<T: Pun, const V: usize, S: Storage>(sink: &mut Sink<S>, at: usize) {
  // SAFETY: per the caller.
  unsafe { puns::set_variant::<T, V>(Bump::ptr(sink.buf).add(at).cast()) }
}

/// Copies `src`, an enum without fields, to `at`: its tag, one byte.
///
/// # Safety
/// `at` is allocated in the sink for a `T`.
pub unsafe fn copy_tag<T, S: Storage>(src: &T, sink: &mut Sink<S>, at: usize) {
  const {
    assert!(
      size_of::<T>() == 1,
      "a `#[flat]` enum without fields is one byte, and another attribute changed its `repr`"
    );
  };
  // SAFETY: the byte of `src` is its tag, which is initialized; the rest per the caller.
  unsafe { sink.write(at, ptr::from_ref(src).cast::<u8>().read()) }
}

/// What a region can store: plain data, [`Near`] pointers, and [`#[flat]`](crate::flat) types.
///
/// Implement it with `#[flat]`, and not by hand.
///
/// | Type | Its handle, [`Edit`](Flat::Edit) |
/// |---|---|
/// | `u8` to `u64`, `i8` to `i64`, `NonZero` of these, `f32`, `f64`, `bool`, `char` | [`Place<'e, Self, S>`] |
/// | the numbers of [`puns::num`], but not its `NonZero` | [`Place<'e, Self, S>`] |
/// | `[T; N]` of a `T: Flat` | [`Place<'e, Self, S>`] |
/// | `Near<[T], O>`, `Near<str, O>`, `Option<T>` of a `T: Flat` | [`Place<'e, Self, S>`] |
/// | [`Infallible`], as a field of a variant that is never made | [`Place<'e, Self, S>`] |
/// | `Near<T, O>` | that of the `T` |
/// | a `#[flat]` type | generated |
///
/// A stored type is `'static`: it borrows nothing.
///
/// # Compile-time errors
///
/// Building, editing or loading a region does not compile for a type that
///
/// - is aligned to more than 8 bytes, has no bytes, or has something to drop, as a `String` has;
/// - holds a pointer to a type whose own pointers reach less (see [`Offset`](Offset#width)).
///
/// Neither loading, nor reading behind a pointer, compiles for a type with an `Option` whose layout
/// `puns` cannot tell, such as that of a [`puns::num::u8in`].
///
/// # Safety
///
/// `Self` has no drop glue and no pointers other than [`Near`]; its layout as a [`Pun`] type is its
/// own, whose eager aims are the pointers of this crate. Whether a value is copied as bytes
/// (`PLAIN`) is read from it. `store` writes every field of `self` at `at`, with a copy of what
/// each pointer aims at, depth first in the order of the fields, each pointee at the next place
/// aligned for it, which is the compact image that `puns` checks when loading; `shift` re-aims
/// every pointer of the value at `at` and nothing else. `REACH` is at most the `REACH` of every
/// field; `edit` returns the handle of a valid `Self` at `at`.
///
/// # Examples
///
/// ```
/// use nearest::{Flat, Near, flat};
///
/// #[flat]
/// struct Point { x: i32, y: i32 }
///
/// fn assert_flat<T: Flat>() {}
/// assert_flat::<Point>();
/// assert_flat::<Near<[Point]>>();
/// assert_flat::<Option<Near<Point>>>();
/// ```
#[diagnostic::on_unimplemented(
  message = "a region cannot store `{Self}`",
  label = "not plain data, a `Near` or a `#[flat]` type",
  note = "a number has a fixed width, such as a `u32` in place of a `usize`",
  note = "what owns memory is behind a `Near`: a `Near<str>`, a `Near<[T]>` or a `Near<T>`"
)]
pub unsafe trait Flat: Pun + Sized + 'static {
  /// The handle of a place that holds a `Self`: see [`Edit`](crate::Edit).
  ///
  /// It is for the edit `'e` of a region of the storage `S`.
  type Edit<'e, S: Storage + 'e>: ?Sized + Handle<'e, Self::Value, S> + 'e;

  /// What the handle of a `Self` writes, and what a constructor takes for a field of it.
  ///
  /// It is `Self`, except for a `Near<T, O>`, whose handle is that of the pointee: it is the
  /// `Value` of the `T` there.
  type Value: Flat;

  /// The builder of a `Self` out of one of its `Value`, whose pointee a `Near<T, O>` allocates.
  #[doc(hidden)]
  fn wrap(value: impl Emit<Self::Value>) -> impl Emit<Self>;

  /// What the methods of a handle return for a place of `Self` in it.
  ///
  /// It is a `&'a mut` to its [`Edit`](Self::Edit), except for a number, a `bool` or a `char`,
  /// whose handle is given as a [`Plain`]. Generic code writes through it by [`Handle`].
  type Ref<'a, 'e: 'a, S: Storage + 'e>: Handle<'e, Self::Value, S>;

  /// The `Ref` of a handle.
  #[doc(hidden)]
  fn reference<'a, 'e: 'a, S: Storage + 'e>(
    edit: &'a mut Self::Edit<'e, S>,
  ) -> Self::Ref<'a, 'e, S>;

  /// No pointers and no padding: may be copied as bytes. From the layout, which tells whether a
  /// field, at any depth, is a pointer (an eager aim), not to be given.
  #[doc(hidden)]
  const PLAIN: bool = <Self as Pun>::LAYOUT.is_plain() && !<Self as Pun>::LAYOUT.holds_eager_aims();

  /// What the narrowest pointer held by value (not through a pointer) reaches: the largest
  /// region with a `Self` at its root (see [`Offset`]).
  #[doc(hidden)]
  const REACH: u64 = u64::MAX;

  /// The handle of the `Self` at `at`.
  ///
  /// # Safety
  /// `buf` is the `me` of a `Bump` holding a valid `Self` at `at`, borrowed for the edit `'e`;
  /// the place is only reached through the returned handle for `'a`.
  #[doc(hidden)]
  unsafe fn edit<'a, 'e: 'a, S: Storage + 'e>(
    buf: *mut Bump<S>,
    at: usize,
  ) -> &'a mut Self::Edit<'e, S>;

  /// Writes a deep copy of `self` at `at`: each field where it is, and for each pointer a copy of
  /// its pointee, allocated depth first in the order of the fields, which is the compact image.
  /// Padding is not written, so it keeps the bytes that the buffer held there.
  ///
  /// # Safety
  /// `at` is allocated in the sink, aligned and sized for `Self`, and `self` is not in the sink's
  /// buffer.
  #[doc(hidden)]
  unsafe fn store<S: Storage>(&self, sink: &mut Sink<S>, at: usize);

  /// Re-aims every pointer of the `Self` at `at` in the buffer at `base` by `d` bytes: the value
  /// moved by `-d`, and what its pointers aim at did not. Nothing else is written.
  ///
  /// # Safety
  /// A valid `Self` is at `at` in the buffer at `base`, its pointers as they were before the move,
  /// and each new distance is within the region.
  #[doc(hidden)]
  unsafe fn shift(base: *mut u8, at: usize, d: isize);
}

/// The stored types that a [`Place`] of them derefs to: plain data, arrays and optional values. The
/// place of a list derefs to the slice, and the one of a string to the `str`.
///
/// `Copy` alone cannot tell them from an optional value: for the compiler, `Option<Near<..>>`
/// may become `Copy`.
pub trait AsSelf: Flat {}

/// A deep copy of `src` at `at`.
///
/// # Safety
/// As for [`Flat::store`].
pub unsafe fn write_copy<T: Flat, S: Storage>(src: &T, sink: &mut Sink<S>, at: usize) {
  // SAFETY: forwarded, for one element.
  unsafe { write_slice(slice::from_ref(src), sink, at) }
}

/// A deep copy of the elements of `src` at `at`.
///
/// # Safety
/// As for [`Flat::store`], with room for `src.len()` elements.
unsafe fn write_slice<T: Flat, S: Storage>(src: &[T], sink: &mut Sink<S>, at: usize) {
  // SAFETY: plain data is its bytes, all initialized, and the destination is sized for it; other
  // elements are stored one by one.
  unsafe {
    if T::PLAIN {
      let dst = Bump::ptr(sink.buf).add(at);
      ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst, size_of_val(src));
    } else {
      for (i, x) in src.iter().enumerate() {
        x.store(sink, at + i * size_of::<T>());
      }
    }
  }
}

/// Re-aims the pointers of the `n` values of `T` at `at`, which moved by `-d` bytes.
///
/// # Safety
/// `n` valid `T`s are at `at` in `buf`, `size_of::<T>()` apart, whose pointers aim where they
/// did before the move.
#[inline]
unsafe fn shift<T: Flat, S: Storage>(buf: *mut Bump<S>, at: usize, n: usize, d: isize) {
  if T::PLAIN {
    return;
  }
  // SAFETY: per the caller, each a valid value of the buffer; the pointees did not move, so each
  // new distance is within the region.
  unsafe {
    let base = Bump::ptr(buf);
    for i in 0..n {
      T::shift(base, at + i * size_of::<T>(), d);
    }
  }
}

/// Swaps the `T`s at `a` and `b`, their pointers re-aimed. The bytes are swapped, not values of
/// `T`, which would lose those of the padding.
///
/// # Safety
/// A `T` is at `a` and one at `b` in `buf`, and they do not overlap.
pub unsafe fn swap<T: Flat, S: Storage>(buf: *mut Bump<S>, a: usize, b: usize) {
  // SAFETY: per the caller; the pointees of both stay where they are.
  unsafe {
    let p = Bump::ptr(buf);
    ptr::swap_nonoverlapping(p.add(a), p.add(b), size_of::<T>());
    shift::<T, _>(buf, a, 1, distance(a, b));
    shift::<T, _>(buf, b, 1, distance(b, a));
  }
}

/// Moves the `T` that follows the `n` ones at `at` before them, by their bytes as `swap` does.
///
/// # Safety
/// `n + 1` values of `T` are at `at` in `buf`.
pub unsafe fn bring<T: Flat, S: Storage>(buf: *mut Bump<S>, at: usize, n: usize) {
  let size = size_of::<T>();
  // SAFETY: per the caller; the pointees stay where they are.
  unsafe {
    let first = Bump::ptr(buf).add(at).cast::<MaybeUninit<u8>>();
    slice::from_raw_parts_mut(first, (n + 1) * size).rotate_right(size);
    shift::<T, _>(buf, at, 1, distance(at, at + n * size));
    shift::<T, _>(buf, at + size, n, distance(at + size, at));
  }
}

/// Moves the `T` at `from` to `to`, re-aiming its pointers. The two may overlap.
///
/// # Safety
/// A `T` is at `from` in `buf`, and `to` is allocated for a `T`.
pub unsafe fn relocate<T: Flat, S: Storage>(buf: *mut Bump<S>, from: usize, to: usize) {
  // SAFETY: forwarded.
  unsafe { move_elems::<T, _>(buf, from, to, 1) }
}

/// Moves the `T` at `at` to fresh bytes, where nothing reaches it; returns their position.
///
/// # Safety
/// A `T` is at `at` in `buf`.
pub unsafe fn detach<T: Flat, S: Storage>(buf: *mut Bump<S>, at: usize) -> usize {
  // SAFETY: per the caller; the fresh bytes are allocated before anything is read.
  unsafe {
    let kept = Bump::alloc(buf, size_of::<T>(), align_of::<T>(), 0);
    relocate::<T, _>(buf, at, kept);
    kept
  }
}

/// Moves `n` consecutive `T`s from `from` to `to`, re-aiming their pointers; the ranges may
/// overlap. The bytes move at once, those of padding too, initialized or not, then the pointers of
/// the moved values are re-aimed where they are now.
///
/// # Safety
/// `n` `T`s are at `from` in `buf`, and `to` is allocated for `n` of them.
pub unsafe fn move_elems<T: Flat, S: Storage>(buf: *mut Bump<S>, from: usize, to: usize, n: usize) {
  // SAFETY: per the caller; a pointer's pointee is not one of the moved values (a value owns its
  // pointees, elsewhere), so it does not move.
  unsafe {
    let p = Bump::ptr(buf);
    ptr::copy(p.add(from), p.add(to), n * size_of::<T>());
    shift::<T, _>(buf, to, n, distance(to, from));
  }
}

/// What [`Flat`] says of the handle of a type whose handle is a [`Place`], which the getters give
/// as a [`Plain`] for `plain` data, and as a `&mut` for the others. `$check` is what an edit
/// asserts of the type when compiling, if anything.
macro_rules! place {
  (@ $($check:expr)?) => {
    type Edit<'e, S: Storage + 'e> = Place<'e, Self, S>;
    type Value = Self;
    fn wrap(value: impl Emit<Self>) -> impl Emit<Self> {
      value
    }
    unsafe fn edit<'a, 'e: 'a, S: Storage + 'e>(
      buf: *mut Bump<S>,
      at: usize,
    ) -> &'a mut Place<'e, Self, S> {
      $($check;)?
      // SAFETY: forwarded.
      unsafe { Place::new(buf, at) }
    }
  };
  (plain) => {
    place!(@ fits::<Self>());
    type Ref<'a, 'e: 'a, S: Storage + 'e> = Plain<'a, 'e, Self, S>;
    fn reference<'a, 'e: 'a, S: Storage + 'e>(
      edit: &'a mut Place<'e, Self, S>,
    ) -> Plain<'a, 'e, Self, S> {
      Plain::new(edit)
    }
  };
  ($($check:expr)?) => {
    place!(@ $($check)?);
    type Ref<'a, 'e: 'a, S: Storage + 'e> = &'a mut Place<'e, Self, S>;
    fn reference<'a, 'e: 'a, S: Storage + 'e>(
      edit: &'a mut Place<'e, Self, S>,
    ) -> &'a mut Place<'e, Self, S> {
      edit
    }
  };
}

/// `Flat` for the numbers of Rust and of [`puns::num`], `bool` and `char`.
macro_rules! plain {
  ([$($generics:tt)*] $t:ty) => {
    // SAFETY: no pointers and no padding, as its layout says. Where only some bit patterns are
    // values, the layout says that too, and loading checks it; a `&mut Self` is given only for a
    // valid `Self`, and writes only a `Self`.
    unsafe impl<$($generics)*> Flat for $t {
      place!(plain);
      unsafe fn store<S: Storage>(&self, sink: &mut Sink<S>, at: usize) {
        // SAFETY: the caller allocated `at` for `Self`, whose bytes are all initialized.
        unsafe { sink.write(at, *self) }
      }
      unsafe fn shift(_: *mut u8, _: usize, _: isize) {}
    }
    impl<$($generics)*> AsSelf for $t {}
  };
  ($($generics:tt $($t:ty),+;)+) => {$($(plain!($generics $t);)+)+};
}
plain! {
  [] u8, u16, u32, u64, i8, i16, i32, i64, f32, f64, bool, char;
  [] NonZero<u8>, NonZero<u16>, NonZero<u32>, NonZero<u64>;
  [] NonZero<i8>, NonZero<i16>, NonZero<i32>, NonZero<i64>;
  [] u16le, u16be, u24le, u24be, u32le, u32be, u48le, u48be, u64le, u64be, u128le, u128be;
  [] i16le, i16be, i32le, i32be, i64le, i64be, i128le, i128be, f32le, f32be, f64le, f64be;
  [const V: u8] u8c<V>;
  [const MIN: u8, const MAX: u8] u8in<MIN, MAX>;
  [const V: u16] u16lec<V>, u16bec<V>;
  [const V: u32] u24lec<V>, u24bec<V>, u32lec<V>, u32bec<V>;
  [const V: u64] u48lec<V>, u48bec<V>, u64lec<V>, u64bec<V>;
  [const V: u128] u128lec<V>, u128bec<V>;
}

// SAFETY: an array is its elements, without padding between them.
unsafe impl<T: Flat, const N: usize> Flat for [T; N] {
  place!(fits::<Self>());
  const REACH: u64 = T::REACH;
  unsafe fn store<S: Storage>(&self, sink: &mut Sink<S>, at: usize) {
    fits::<Self>();
    // SAFETY: the caller allocated `at` for the array. Element by element, so that the padding of
    // an element is not written.
    unsafe { write_slice(self, sink, at) }
  }
  unsafe fn shift(base: *mut u8, at: usize, d: isize) {
    for i in 0..N {
      // SAFETY: per the caller, a valid `T` is at each of these positions.
      unsafe { T::shift(base, at + i * size_of::<T>(), d) }
    }
  }
}
impl<T: Flat, const N: usize> AsSelf for [T; N] {}

// SAFETY: it has no value, so nothing is written or read as one. `fits` refuses it at the root of a
// region and behind a pointer, where it would have no bytes.
unsafe impl Flat for Infallible {
  place!();
  unsafe fn store<S: Storage>(&self, _: &mut Sink<S>, _: usize) {
    match *self {}
  }
  unsafe fn shift(_: *mut u8, _: usize, _: isize) {}
}
impl AsSelf for Infallible {}

// SAFETY: copies the pointee.
unsafe impl<T: Flat, O: Offset> Flat for Near<T, O> {
  type Edit<'e, S: Storage + 'e> = T::Edit<'e, S>;
  type Value = T::Value;
  fn wrap(value: impl Emit<T::Value>) -> impl Emit<Self> {
    Self::new(T::wrap(value))
  }
  type Ref<'a, 'e: 'a, S: Storage + 'e> = T::Ref<'a, 'e, S>;
  fn reference<'a, 'e: 'a, S: Storage + 'e>(edit: &'a mut T::Edit<'e, S>) -> T::Ref<'a, 'e, S> {
    T::reference(edit)
  }
  const REACH: u64 = O::LIMIT;
  unsafe fn edit<'a, 'e: 'a, S: Storage + 'e>(
    buf: *mut Bump<S>,
    at: usize,
  ) -> &'a mut T::Edit<'e, S> {
    fits_behind::<T, O>();
    // SAFETY: a `Near` at `at` points to a valid `T`, owned by it alone.
    unsafe { T::edit(buf, aim::<O, _>(buf, at)) }
  }
  unsafe fn store<S: Storage>(&self, sink: &mut Sink<S>, at: usize) {
    fits_behind::<T, O>();
    // SAFETY: the caller allocated `at` for a `Near`; the pointee is allocated before the source is
    // read, and the source is not in the sink's buffer, nor is its pointee.
    unsafe {
      let t = sink.alloc(size_of::<T>(), align_of::<T>(), 0);
      write_copy(&**self, sink, t);
      sink.link::<O>(at, t);
    }
  }
  unsafe fn shift(base: *mut u8, at: usize, d: isize) {
    // SAFETY: forwarded.
    unsafe { moved::<O>(base, at, d) }
  }
}

// SAFETY: copies the list.
unsafe impl<T: Flat, O: Offset> Flat for Near<[T], O> {
  place!(fits_behind::<T, O>());
  const REACH: u64 = O::LIMIT;
  unsafe fn store<S: Storage>(&self, sink: &mut Sink<S>, at: usize) {
    // SAFETY: the caller allocated `at` for a `Near`; the list is copied as `&[T]` builds one.
    unsafe { Emit::<Self>::emit(&**self, Blank::new(sink, at)) };
  }
  unsafe fn shift(base: *mut u8, at: usize, d: isize) {
    // SAFETY: forwarded.
    unsafe { moved::<O>(base, at, d) }
  }
}

// SAFETY: copies the text.
unsafe impl<O: Offset> Flat for Near<str, O> {
  place!(offset::<O>());
  const REACH: u64 = O::LIMIT;
  unsafe fn store<S: Storage>(&self, sink: &mut Sink<S>, at: usize) {
    // SAFETY: the caller allocated `at` for a `Near`.
    unsafe { copy_str::<O, _>(sink, at, self) }
  }
  unsafe fn shift(base: *mut u8, at: usize, d: isize) {
    // SAFETY: forwarded.
    unsafe { moved::<O>(base, at, d) }
  }
}

/// Where a `Some` holds its value.
pub const fn some_offset<T: Flat>() -> usize {
  const { variant_offset::<Option<T>>(1, 0) }
}

// SAFETY: `None` holds nothing; the pointers of a `Some` are those of its value.
unsafe impl<T: Flat> Flat for Option<T> {
  place!(fits::<Self>());
  const REACH: u64 = T::REACH;
  unsafe fn store<S: Storage>(&self, sink: &mut Sink<S>, at: usize) {
    // SAFETY: the caller allocated `at` for an `Option<T>`, which holds a `T` at that offset.
    unsafe {
      if let Some(value) = self {
        value.store(sink, at + some_offset::<T>());
        write_tag::<Self, 1, _>(sink, at);
      } else {
        write_tag::<Self, 0, _>(sink, at);
      }
    }
  }
  unsafe fn shift(base: *mut u8, at: usize, d: isize) {
    // SAFETY: per the caller, a valid `Option<T>` is at `at`, and a `Some` holds a `T` at that
    // offset.
    unsafe {
      if (*base.add(at).cast::<Self>()).is_some() {
        T::shift(base, at + some_offset::<T>(), d);
      }
    }
  }
}
impl<T: Flat> AsSelf for Option<T> {}

/// Re-aims the `O` of the pointer at `at` in the buffer at `base` by `d` bytes.
///
/// # Safety
/// A pointer of `O` is at `at` in the buffer at `base`, and its new distance is within the region,
/// so within the `LIMIT` of `O`.
unsafe fn moved<O: Offset>(base: *mut u8, at: usize, d: isize) {
  offset::<O>();
  // SAFETY: per the caller; offsets are read and written unaligned, as their positions may be
  // aligned more than their addresses.
  unsafe {
    let here = base.add(at).cast::<O>();
    here.write_unaligned(O::from_isize(here.read_unaligned().to_isize().wrapping_add(d)));
  }
}

/// Writes at `at` a pointer of `O` to a copy of `s`.
///
/// # Safety
/// `at` holds a `Near<str, O>` in the sink.
unsafe fn copy_str<O: Offset, S: Storage>(sink: &mut Sink<S>, at: usize, s: &str) {
  let w = size_of::<O>();
  let h = sink.alloc(s.len().saturating_add(w), w, 0);
  // SAFETY: `h` was just allocated for the length and the bytes.
  unsafe {
    sink.write_len::<O>(h, s.len());
    ptr::copy_nonoverlapping(s.as_ptr(), Bump::ptr(sink.buf).add(h + w), s.len());
    sink.link::<O>(at, h);
  }
}

/// A place in a region that has no value yet, which [`Emit::emit`] writes.
///
/// It has one use: to be given to the `emit` of another builder, which returns its `Written`. Only
/// this crate implements it.
///
/// # Safety
/// `open` gives a position in the sink that is allocated for a `T`, and gives the same one each
/// time.
// `Written` is an associated type of a type parameter. So a builder has one way to a value of it,
// the `emit` that takes its slot, and cannot return before the place is written.
pub unsafe trait Slot<T>: Sized {
  /// The proof that the place is written, which `emit` returns.
  type Written;

  #[doc(hidden)]
  type Storage: Storage;

  /// The buffer, and the position of the place in it.
  ///
  /// # Safety
  /// Only a `T` is written at the position, and only what it points to is allocated.
  #[doc(hidden)]
  unsafe fn open(&mut self) -> (&mut Sink<Self::Storage>, usize);

  /// The proof that the place is written.
  ///
  /// # Safety
  /// A valid `T` is there. All that it points to was allocated in the sink since this slot was
  /// made, or [`Sink::moved`] counts it: a list that grows moves what its items allocated.
  #[doc(hidden)]
  unsafe fn written(self) -> Self::Written;
}

/// The [`Slot`] of a position in a sink.
pub struct Blank<'s, T, S> {
  sink: &'s mut Sink<S>,
  at: usize,
  _t: PhantomData<T>,
}

/// The proof that a [`Blank`] was written.
pub struct Written(());

impl<'s, T, S> Blank<'s, T, S> {
  /// The slot at `at`.
  ///
  /// # Safety
  /// `at` is allocated in the sink, aligned and sized for a `T`.
  #[inline]
  pub const unsafe fn new(sink: &'s mut Sink<S>, at: usize) -> Self {
    Self { sink, at, _t: PhantomData }
  }
}

// SAFETY: the position is that of `new`.
unsafe impl<T, S: Storage> Slot<T> for Blank<'_, T, S> {
  type Written = Written;
  type Storage = S;
  #[inline]
  unsafe fn open(&mut self) -> (&mut Sink<S>, usize) {
    (self.sink, self.at)
  }
  #[inline]
  unsafe fn written(self) -> Written {
    Written(())
  }
}

/// What can be written as a `T`: a value, a copy, a value that moves, or a builder.
///
/// | It writes | It is |
/// |---|---|
/// | any `T` | a `T`, a `&T`, which is copied with what it points to, or an [`Old<'_, T>`](crate::Old), which moves |
/// | `Near<T, O>` | [`Near::new(e)`](Near::new) |
/// | `Option<T>` | `None`, or [`option(o)`](option) of an `Option` of a builder |
/// | `Near<[T], O>` | an array, a tuple of up to 16 elements, `()`, a `&[T]`, or [`Near::from_iter(iter)`](Near::from_iter) |
/// | `Near<str, O>` | a `&str` |
/// | `[T; N]` | a tuple of its elements, for up to 16 |
/// | a `#[flat]` type | what its constructors return, or an `XInit { .. }` |
///
/// The elements of an array, of a tuple and of an iterator are themselves anything that can be
/// written as a `T`. Those of a tuple can be of different types.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat, option};
///
/// #[flat]
/// struct Doc { title: Near<str>, tags: Near<[u16]>, parent: Option<Near<Doc>> }
///
/// let a = Region::new(Doc::new("a", [1, 2], None));
/// let b = Region::new(Doc::new("b", &a.tags[..], option(Some(&*a))));
/// assert_eq!(b.parent.as_ref().map(|p| &*p.title), Some("a"));
/// assert_eq!(b.tags[..], [1, 2]);
/// ```
///
/// A `&T` of the region that you edit does not compile, since the edit can move its bytes. Copy the
/// value into a region of its own first:
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Block { insts: Near<[u32]> }
///
/// let mut blocks = Region::<Near<[Block]>>::new([Block::new([1, 2])]);
/// let copy = Region::new(&blocks[0]);
/// blocks.edit().push(&*copy).insts().push(3);
/// assert_eq!((&blocks[0].insts[..], &blocks[1].insts[..]), (&[1, 2][..], &[1, 2, 3][..]));
/// ```
///
/// # Your own builders
///
/// Implement `Emit` for a type of yours to choose what it writes when it is written. `emit` gives
/// its slot to the `emit` of the builder that it chooses, which can borrow what `emit` computes.
///
/// The arms of a `match` can so use different builders. Each has a type of its own, so a function
/// cannot return one or the other:
///
/// ```
/// use nearest::{Emit, Near, Region, Slot, flat};
///
/// #[flat]
/// enum Term { Ret, Br(u32, Near<[u32]>), Call(Near<str>) }
///
/// /// A line of a program, such as `br 1 2 3`.
/// struct Line<'a>(&'a str);
///
/// impl Emit<Term> for Line<'_> {
///   fn emit<S: Slot<Term>>(self, slot: S) -> S::Written {
///     match self.0.split_once(' ') {
///       Some(("br", args)) => {
///         let mut numbers = args.split(' ').map(|n| n.parse::<u32>().unwrap());
///         let to = numbers.next().unwrap();
///         Term::br(to, Near::from_iter(numbers)).emit(slot)
///       }
///       Some(("call", name)) => Term::call(&*name.to_lowercase()).emit(slot),
///       _ => Term::Ret.emit(slot),
///     }
///   }
/// }
///
/// let lines = "br 1 2 3\ncall Print\nret".lines().map(Line);
/// let terms = Region::<Near<[Term]>>::new(Near::from_iter(lines));
/// assert!(matches!(&terms[0], Term::Br(1, args) if args[..] == [2, 3]));
/// assert!(matches!(&terms[1], Term::Call(name) if **name == *"print"));
/// assert!(matches!(terms[2], Term::Ret));
/// ```
///
/// What nests in itself, such as a list of lists, needs one too: the type of a builder holds those
/// of the builders inside, so that of a function that calls itself would hold itself. The builders
/// of a list and of its items are alive at once, so they share the text that they read, in a
/// `Cell`:
///
/// ```
/// use core::{cell::Cell, iter};
/// use nearest::{Emit, Near, Region, Slot, flat};
///
/// #[flat]
/// #[derive(Debug, PartialEq)]
/// enum Tree { Leaf(u32), Node(Near<[Tree]>) }
///
/// /// The tree at the start of the text, such as `(1(23)4)`, whose leaves are digits.
/// struct Parse<'a>(&'a Cell<&'a str>);
///
/// impl Emit<Tree> for Parse<'_> {
///   fn emit<S: Slot<Tree>>(self, slot: S) -> S::Written {
///     let (first, rest) = self.0.get().split_at(1);
///     self.0.set(rest);
///     if first != "(" {
///       return Tree::Leaf(first.parse().unwrap()).emit(slot);
///     }
///     // Trees up to the `)`.
///     let items = iter::from_fn(|| match self.0.get().strip_prefix(')') {
///       Some(rest) => {
///         self.0.set(rest);
///         None
///       }
///       None => Some(Parse(self.0)),
///     });
///     Tree::node(Near::from_iter(items)).emit(slot)
///   }
/// }
///
/// let tree = Region::new(Parse(&Cell::new("(1(23)4)")));
/// let inner = Tree::node((Tree::Leaf(2), Tree::Leaf(3)));
/// assert_eq!(*tree, *Region::new(Tree::node((Tree::Leaf(1), inner, Tree::Leaf(4)))));
/// ```
///
/// What a parser needs to know:
///
/// - A builder reads its text when it is written, and the fields of a type are written in the order
///   of their declaration, also those of an `XInit`. Where the text has another order, read the
///   earlier part into a value first.
/// - The variant is chosen before its fields are written. A parser that learns it only after the
///   first field, as for `a + b`, looks ahead, or wraps the value during an edit with
///   [`update`](crate::Place::update).
/// - `emit` writes a value or panics. To refuse a text, keep the error beside it, end the lists,
///   and return the error in place of the region.
/// - Each level takes a call, so bound the depth of a text that you do not trust.
///
/// [`examples/json.rs`](https://github.com/uael/nearest/blob/main/nearest/examples/json.rs) shows
/// the last two.
// An error lists the types that implement the trait. It leaves out those of `do_not_recommend`: the
// builders of a private type, whose functions the notes name, and the tuples, which fill the list.
#[diagnostic::on_unimplemented(
  message = "`{Self}` cannot be written as `{T}`",
  label = "not a value, a copy or a builder of `{T}`",
  note = "for a field `Near<X>`, a constructor takes what is written as an `X`",
  note = "an optional pointer is written as `None` or `option(Some(..))`",
  note = "a list is written as an array, a tuple, a slice or `Near::from_iter(..)`",
  note = "an array whose elements have builders is written as a tuple of these"
)]
pub trait Emit<T: Flat> {
  /// Writes the value, by giving `slot` to the `emit` of another builder.
  fn emit<S: Slot<T>>(self, slot: S) -> S::Written;

  /// The value, if `emit` would only copy it. A list of a `T` that is `PLAIN` then copies its bytes
  /// without going through the sink.
  #[doc(hidden)]
  fn plain(&self) -> Option<&T> {
    None
  }
}

impl<T: Flat> Emit<T> for T {
  fn emit<S: Slot<T>>(self, slot: S) -> S::Written {
    <&T as Emit<T>>::emit(&self, slot)
  }
  fn plain(&self) -> Option<&T> {
    T::PLAIN.then_some(self)
  }
}

impl<T: Flat> Emit<T> for &T {
  fn emit<S: Slot<T>>(self, mut slot: S) -> S::Written {
    // SAFETY: the place is for a `T`, and a deep copy is a valid one. A `&T` into a region cannot
    // coexist with a handle of that region, so it is not in the sink's buffer.
    unsafe {
      let (sink, at) = slot.open();
      write_copy(self, sink, at);
      slot.written()
    }
  }
  fn plain(&self) -> Option<&T> {
    T::PLAIN.then_some(*self)
  }
}

/// Builder made by [`Near::new`].
pub struct New<E>(pub E);

#[diagnostic::do_not_recommend]
impl<T: Flat, O: Offset, E: Emit<T>> Emit<Near<T, O>> for New<E> {
  fn emit<S: Slot<Near<T, O>>>(self, mut slot: S) -> S::Written {
    fits_behind::<T, O>();
    // SAFETY: `t` is allocated for a `T`, and the place is for a pointer to it.
    unsafe {
      let (sink, at) = slot.open();
      let t = sink.alloc(size_of::<T>(), align_of::<T>(), 0);
      self.0.emit(Blank::new(sink, t));
      sink.link::<O>(at, t);
      slot.written()
    }
  }
}

/// Builder made by [`option`].
struct Optional<E>(Option<E>);

#[diagnostic::do_not_recommend]
impl<T: Flat, E: Emit<T::Value>> Emit<Option<T>> for Optional<E> {
  fn emit<S: Slot<Option<T>>>(self, mut slot: S) -> S::Written {
    let Some(value) = self.0 else { return None::<T>.emit(slot) };
    // SAFETY: the place is allocated for an `Option<T>`, which holds a `T` at that offset. The tag of
    // a `Some` is written once that value is.
    unsafe {
      let (sink, at) = slot.open();
      T::wrap(value).emit(Blank::new(sink, at + some_offset::<T>()));
      write_tag::<Option<T>, 1, _>(sink, at);
      slot.written()
    }
  }
}

/// Returns the builder of an `Option`, from an `Option` of a builder of what it holds.
///
/// For a pointer, that is a builder of its pointee, as for a field. The `Option` can be known only
/// at run time, such as what [`take`](crate::Place::take) returns. A `None`, and a `Some` that holds
/// no pointer, are written as they are.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat, option};
///
/// #[flat]
/// struct Node { id: Option<u32>, tags: Option<Near<[u8]>>, next: Option<Near<Node>> }
///
/// let two = Node::new(None, None, option(Some(Node::new(Some(3), option(Some([1, 2])), None))));
/// let mut r = Region::new(Node::new(Some(1), None, option(Some(two))));
/// // Takes the second node out. What follows it, if anything, takes its place.
/// let n = r.edit();
/// let rest = n.next().as_mut().and_then(|two| two.next().take());
/// n.next().set(option(rest));
/// let next = r.next.as_ref().unwrap();
/// assert_eq!((next.id, next.tags.as_deref()), (Some(3), Some(&[1, 2][..])));
/// ```
// It is a function, and not an `Emit` for the `Option` of a builder, which would leave the type of
// a plain `None` open.
pub const fn option<T: Flat>(value: Option<impl Emit<T::Value>>) -> impl Emit<Option<T>> {
  Optional(value)
}

impl<O: Offset> Emit<Near<str, O>> for &str {
  fn emit<S: Slot<Near<str, O>>>(self, mut slot: S) -> S::Written {
    // SAFETY: the place is for a pointer to the text, which this copies and links.
    unsafe {
      let (sink, at) = slot.open();
      copy_str::<O, _>(sink, at, self);
      slot.written()
    }
  }
}

impl<T: Flat, O: Offset> Emit<Near<[T], O>> for &[T] {
  fn emit<S: Slot<Near<[T], O>>>(self, mut slot: S) -> S::Written {
    // SAFETY: the list has room for the elements, which are not in the sink's buffer (as for `&T`),
    // and the place is for the pointer to it.
    unsafe {
      let (sink, at) = slot.open();
      let mut list = List::<O>::new::<T, _>(sink, self.len());
      write_slice(self, sink, list.elem::<T>(0));
      list.len = self.len();
      list.finish(sink, at);
      slot.written()
    }
  }
}

/// Builder made by [`Near::from_iter`].
pub struct Seq<I>(pub I);

#[diagnostic::do_not_recommend]
impl<T: Flat, O: Offset, I: IntoIterator<Item: Emit<T>>> Emit<Near<[T], O>> for Seq<I> {
  fn emit<S: Slot<Near<[T], O>>>(self, mut slot: S) -> S::Written {
    let items = self.0.into_iter();
    // SAFETY: a new block, filled by `extend`, and the place is for the pointer to it.
    unsafe {
      let (sink, at) = slot.open();
      let mut list = List::<O>::new::<T, _>(sink, items.size_hint().0);
      list.extend(sink, items);
      list.finish(sink, at);
      slot.written()
    }
  }
}

impl<T: Flat, O: Offset, E: Emit<T>, const N: usize> Emit<Near<[T], O>> for [E; N] {
  fn emit<S: Slot<Near<[T], O>>>(self, mut slot: S) -> S::Written {
    // SAFETY: a new block with room for each element, and the place is for the pointer to it.
    unsafe {
      let (sink, at) = slot.open();
      let mut list = List::<O>::new::<T, _>(sink, N);
      list.fill(sink, self.into_iter());
      list.finish(sink, at);
      slot.written()
    }
  }
}

/// Implements `Emit` for tuples of every length from the given one down to `()`: as a list, and as
/// an array of that length. The page of `Emit` names them in its table and lists none of them: 32
/// impls of up to 17 parameters would hide the others.
macro_rules! tuples {
  ($($e:ident $x:ident)*) => {
    #[doc(hidden)]
    #[diagnostic::do_not_recommend]
    impl<T: Flat, O: Offset, $($e: Emit<T>),*> Emit<Near<[T], O>> for ($($e,)*) {
      fn emit<S: Slot<Near<[T], O>>>(self, mut slot: S) -> S::Written {
        let ($($x,)*) = self;
        // SAFETY: a new block with room for each element, which are written in order, and the place
        // is for the pointer to it.
        unsafe {
          let (sink, at) = slot.open();
          let list = &mut List::<O>::new::<T, _>(sink, 0 $(+ { let _ = &$x; 1 })*);
          $(
            $x.emit(Blank::new(sink, list.elem::<T>(list.len)));
            list.len += 1;
          )*
          list.finish(sink, at);
          slot.written()
        }
      }
    }
    tuples!(@ $($e $x)*);
  };
  (@) => {};
  (@ $e:ident $x:ident $($f:ident $y:ident)*) => {
    #[doc(hidden)]
    #[diagnostic::do_not_recommend]
    impl<T: Flat, $e: Emit<T>, $($f: Emit<T>),*>
      Emit<[T; 1 + <[&str]>::len(&[$(stringify!($y)),*])]> for ($e, $($f,)*)
    {
      fn emit<S: Slot<[T; 1 + <[&str]>::len(&[$(stringify!($y)),*])]>>(
        self,
        mut slot: S,
      ) -> S::Written {
        let ($x, $($y,)*) = self;
        // SAFETY: the elements of an array follow one another, and each is written.
        unsafe {
          let (sink, at) = slot.open();
          $x.emit(Blank::new(sink, at));
          $(
            let at = at + size_of::<T>();
            $y.emit(Blank::new(sink, at));
          )*
          slot.written()
        }
      }
    }
    tuples!($($f $y)*);
  };
}
tuples!(A a B b C c D d E e F f G g H h I i J j K k L l M m N n P p Q q);

/// A list block `[cap][len][elements]` in a buffer, its lengths `O`s: `head` is the position
/// of `len`, and `len` and `cap` are the values in use. What makes room writes the capacity, and
/// `finish` the length.
pub struct List<O> {
  pub head: usize,
  pub len: usize,
  pub cap: usize,
  _o: PhantomData<O>,
}

/// What stands after a list that takes items, from `at` to the end of the buffer: what its elements
/// from `first` on point to, and nothing else, as long as [`Sink::moved`] is `moved`.
#[derive(Clone, Copy)]
struct Tail {
  first: usize,
  at: usize,
  /// The `moved` of the sink when the tail was empty.
  moved: usize,
  /// The alignments that the sink had when the tail was empty, set aside while the list grows: they
  /// do not count for what moves the tail.
  before: usize,
}

impl Tail {
  /// How many bytes it has. Plain elements point to nothing, so there it has none.
  ///
  /// # Safety
  /// It stands after a list of `T`s in the sink's buffer.
  unsafe fn len<T: Flat, S: Storage>(self, sink: &Sink<S>) -> usize {
    // SAFETY: the sink's buffer is live.
    if T::PLAIN { 0 } else { unsafe { (*sink.buf).len - self.at } }
  }
}

impl<O: Offset> List<O> {
  /// A new block with room for `cap` elements, its header `[cap][0]`. The elements are aligned
  /// for `T` and for `O`, and the header takes the two `O`s before them.
  pub fn new<T: Flat, S: Storage>(sink: &mut Sink<S>, cap: usize) -> Self {
    fits_behind::<T, O>();
    let header = 2 * size_of::<O>();
    let bytes = size_of::<T>().saturating_mul(cap).saturating_add(header);
    let align = align_of::<T>().max(size_of::<O>());
    let start = sink.alloc(bytes, align, header);
    // SAFETY: the header was just allocated, and `cap` fits an `O` because the block is within the
    // region.
    unsafe { sink.write_len::<O>(start, cap) };
    Self { head: start + size_of::<O>(), len: 0, cap, _o: PhantomData }
  }

  /// The list the pointer at `at` points to.
  ///
  /// The capacity of a block in the image that the region was loaded from is not trusted: the
  /// check of the image claims the elements in use only, so the room after them may hold other
  /// values. Such a list is full: it moves on its first push, or grows where it is if the bytes
  /// end with it. The room of a block after the image was made by the region.
  ///
  /// # Safety
  /// `at` holds a `Near<[T], O>` in `buf`.
  pub unsafe fn read<S: Storage>(buf: *mut Bump<S>, at: usize) -> Self {
    // SAFETY: the pointer leads to a list header.
    unsafe {
      let head = aim::<O, _>(buf, at);
      let len = read_len::<O, _>(buf, head);
      let cap =
        if head < (*buf).loaded { len } else { read_len::<O, _>(buf, head - size_of::<O>()) };
      Self { head, len, cap, _o: PhantomData }
    }
  }

  /// Position of element `i`.
  pub const fn elem<T>(&self, i: usize) -> usize {
    self.head + size_of::<O>() + i * size_of::<T>()
  }

  /// Makes room for `more` elements. A list at the end of the buffer grows where it is, by what it
  /// lacks. Any other one moves to a new block of twice the capacity at least, whose header gets
  /// the length; the old block becomes garbage. Returns whether the list moved.
  ///
  /// # Safety
  /// `self` is a block of `T`s in the sink's buffer whose first `len` elements are valid.
  #[inline]
  pub unsafe fn reserve<T: Flat, S: Storage>(&mut self, sink: &mut Sink<S>, more: usize) -> bool {
    let lacks = more.saturating_sub(self.cap - self.len);
    if lacks == 0 {
      return false;
    }
    // SAFETY: the sink's buffer is live; each access ends with its statement. The new bytes are
    // those after the block, where the elements are aligned as in it, and the capacity fits an `O`
    // because the block is within the region.
    unsafe {
      if self.elem::<T>(self.cap) == (*sink.buf).len {
        Bump::alloc(sink.buf, lacks.saturating_mul(size_of::<T>()), 1, 0);
        self.cap += lacks;
        sink.write_len::<O>(self.head - size_of::<O>(), self.cap);
        return false;
      }
      self.move_block::<T, S>(sink, more);
    }
    true
  }

  /// Moves the list to a new block, with room for `more` elements.
  ///
  /// # Safety
  /// As for [`reserve`](Self::reserve).
  #[cold]
  unsafe fn move_block<T: Flat, S: Storage>(&mut self, sink: &mut Sink<S>, more: usize) {
    let cap = (self.cap * 2).max(self.len.saturating_add(more)).max(4);
    let new = Self::new::<T, _>(sink, cap);
    // SAFETY: per the caller, and the new block has room for the elements.
    unsafe {
      move_elems::<T, _>(sink.buf, self.elem::<T>(0), new.elem::<T>(0), self.len);
      sink.write_len::<O>(new.head, self.len);
    }
    (self.head, self.cap) = (new.head, cap);
  }

  /// Appends the items. A full list with nothing after it but what the items so far point to grows
  /// where it is ([`open`](Self::open)), and in the end gives back the room that it did not fill.
  /// So the values stand in the order of a copy, however many items there are. A gap of less than
  /// [`ALIGN`] bytes can stay after the list, where its elements point to several alignments or the
  /// first of what they point to stood there before the list was full. Any other full list moves,
  /// and keeps its room then, as after a `push`: else lists that take items in turn would move each
  /// time.
  ///
  /// # Safety
  /// As for [`reserve`](Self::reserve).
  pub unsafe fn extend<T: Flat, S: Storage>(
    &mut self,
    sink: &mut Sink<S>,
    mut items: impl Iterator<Item: Emit<T>>,
  ) {
    let tail = self.tail::<T, _>(sink);
    // SAFETY: per the caller; the items wrote what stands after the list.
    unsafe {
      self.fill(sink, items.by_ref());
      if self.len == self.cap
        && let Some(item) = items.next()
      {
        self.outgrow(sink, item, items, tail);
      }
    }
  }

  /// The rest of [`extend`](Self::extend), once the list is full and has one more `item`. It stands
  /// apart, so that a list whose iterator knows its length runs none of it.
  ///
  /// # Safety
  /// As for [`reserve`](Self::reserve), and `tail` is what stands after the list.
  unsafe fn outgrow<T: Flat, S: Storage, E: Emit<T>>(
    &mut self,
    sink: &mut Sink<S>,
    mut item: E,
    mut items: impl Iterator<Item = E>,
    mut tail: Option<Tail>,
  ) {
    // The room that the list keeps: what it had before, or what its last move made.
    let mut cap = self.cap;
    loop {
      // SAFETY: per the caller; the items wrote what stands after the list, since none of them
      // moved here. Then element `len` is within the room.
      unsafe {
        if let Some(tail) = tail.as_mut().filter(|tail| tail.moved == sink.moved) {
          self.open::<T, _>(sink, tail);
        } else {
          self.move_block::<T, _>(sink, 1);
          cap = self.cap;
          tail = self.tail::<T, _>(sink);
        }
        item.emit(Blank::new(sink, self.elem::<T>(self.len)));
        self.len += 1;
        self.fill(sink, items.by_ref());
      }
      if self.len < self.cap {
        break;
      }
      let Some(next) = items.next() else { break };
      item = next;
    }
    if self.cap > cap
      && let Some(tail) = tail.filter(|tail| tail.moved == sink.moved)
    {
      // SAFETY: per the caller; the items wrote the tail.
      unsafe { self.close::<T, _>(sink, tail, cap) };
    }
  }

  /// Fills the room of the list with items, as long as there are any, in one internal iteration
  /// with no check for growth.
  ///
  /// # Safety
  /// As for [`reserve`](Self::reserve).
  #[inline]
  unsafe fn fill<T: Flat, S: Storage>(
    &mut self,
    sink: &mut Sink<S>,
    items: impl Iterator<Item: Emit<T>>,
  ) {
    // Plain values are written straight through `base`. They point to nothing, so nothing grows the
    // buffer meanwhile, and the iterator itself cannot reach it.
    let mut at = self.elem::<T>(self.len);
    let mut n = 0;
    // SAFETY: the sink's buffer is live.
    let base = unsafe { Bump::ptr(sink.buf) };
    items.take(self.cap - self.len).for_each(|item| {
      // SAFETY: `at` is an element of the room, sized for a `T`.
      unsafe {
        if T::PLAIN
          && let Some(v) = item.plain()
        {
          ptr::copy_nonoverlapping(ptr::from_ref(v).cast::<u8>(), base.add(at), size_of::<T>());
        } else {
          item.emit(Blank::new(sink, at));
        }
      }
      at += size_of::<T>();
      n += 1;
    });
    self.len += n;
  }

  /// What stands after the list, if that is nothing yet.
  fn tail<T, S: Storage>(&self, sink: &Sink<S>) -> Option<Tail> {
    let at = self.elem::<T>(self.cap);
    // SAFETY: the sink's buffer is live.
    let end = unsafe { (*sink.buf).len };
    (at == end).then_some(Tail { first: self.len, at, moved: sink.moved, before: 0 })
  }

  /// Makes room for one more element at least, where the list is: moves up what stands after it.
  ///
  /// It takes as much room again as the list has, that of 16 elements, or an eighth of what moves,
  /// whichever is most, so that a long list moves it few times. But it takes no more than half of
  /// the room that is there, since what the elements point to needs some too, and asks the storage
  /// only when that room is less than a quarter of what moves: a block that was made beforehand is
  /// used up first.
  ///
  /// # Safety
  /// As for [`reserve`](Self::reserve), and `tail` is what stands after the list.
  unsafe fn open<T: Flat, S: Storage>(&mut self, sink: &mut Sink<S>, tail: &mut Tail) {
    let size = size_of::<T>();
    // SAFETY: the sink's buffer is live, and each access ends with its statement. The tail moves
    // within the bytes that it had and the new ones.
    unsafe {
      let after = tail.len::<T, _>(sink);
      let more = self.cap.max(16).saturating_mul(size).max(after / 8);
      let room = Bump::ahead(sink.buf, after / 4);
      let more = more.min(room / 2).max(size);
      let to = if after == 0 {
        // What the next elements point to begins here, at a multiple of `ALIGN` if there is room,
        // so that no gap is left before it in the end, unless values of several alignments stand
        // there.
        tail.before |= mem::take(&mut sink.aligned);
        align_up(tail.at + more, ALIGN).min(tail.at + room.max(size))
      } else {
        tail.at + align_up(more, sink.unit())
      };
      Bump::alloc(sink.buf, to - tail.at, 1, 0);
      *tail = self.slide::<T, _>(sink, *tail, to, after);
    }
  }

  /// Gives back the room that the list did not fill, but for that of `cap` elements.
  ///
  /// # Safety
  /// As for [`open`](Self::open).
  unsafe fn close<T: Flat, S: Storage>(&mut self, sink: &mut Sink<S>, tail: Tail, cap: usize) {
    let end = self.elem::<T>(self.len.max(cap));
    // SAFETY: per the caller. What stands from `end` to the tail is the room to give back.
    unsafe {
      let after = tail.len::<T, _>(sink);
      let unit = if after == 0 { 1 } else { sink.unit() };
      let to = tail.at - ((tail.at - end) & !(unit - 1));
      if to < tail.at {
        self.slide::<T, _>(sink, tail, to, after);
        (*sink.buf).len = to + after;
      }
    }
    // They count for the tail of a list around this one.
    sink.aligned |= tail.before;
  }

  /// Moves the tail, `after` bytes, to `to`, and ends the room of the list there. The bytes that it
  /// leaves are zero again. Returns the tail as it is then.
  ///
  /// # Safety
  /// As for [`open`](Self::open), and `to` is a position after the elements, where the bytes up to
  /// the end of the tail are allocated. It is a multiple of `sink.unit()` away from `tail.at`,
  /// unless the tail is empty.
  unsafe fn slide<T: Flat, S: Storage>(
    &mut self,
    sink: &mut Sink<S>,
    tail: Tail,
    to: usize,
    after: usize,
  ) -> Tail {
    let Tail { first, at, .. } = tail;
    let left = after.min(at.abs_diff(to));
    // SAFETY: per the caller. Pointers within the tail move with their pointees, and those of the
    // elements from `first` on lead into it.
    unsafe {
      if after > 0 {
        let base = Bump::ptr(sink.buf);
        ptr::copy(base.add(at), base.add(to), after);
        base.add(if to > at { at } else { at + after - left }).write_bytes(0, left);
        shift::<T, _>(sink.buf, self.elem::<T>(first), self.len - first, distance(at, to));
      }
      self.cap = (to - self.elem::<T>(0)) / size_of::<T>();
      sink.write_len::<O>(self.head - size_of::<O>(), self.cap);
    }
    Tail { at: to, ..tail }
  }

  /// Writes the length of the list, and links `at` to it. Its capacity is in the header already:
  /// what makes room writes it, and that of a loaded list is never read.
  ///
  /// # Safety
  /// `self` is a block of `T`s in the sink's buffer whose first `len` elements are valid, and
  /// `at` holds a `Near<[T], O>` there.
  pub unsafe fn finish<S: Storage>(&self, sink: &mut Sink<S>, at: usize) {
    // SAFETY: per the caller.
    unsafe {
      sink.write_len::<O>(self.head, self.len);
      sink.link::<O>(at, self.head);
    }
  }
}

#[cfg(test)]
mod tests {
  use super::{aligned, limit};

  /// Aligned to 8, more than a `u64` on `i686` and `msp430`.
  #[repr(C, align(8))]
  struct Eight(u8);

  /// More than 8.
  #[repr(C, align(16))]
  struct Sixteen(u8);

  /// What `fits` accepts: a type aligned to 8 at most, on every target, also where a `u64` is
  /// aligned to less (Miri runs the library's tests on `i686`).
  #[test]
  fn a_region_holds_types_aligned_to_8() {
    assert!(aligned::<u64>() && aligned::<f64>() && aligned::<i64>() && aligned::<u8>());
    assert!(aligned::<Eight>());
    assert!(!aligned::<Sixteen>());
  }

  /// The largest multiple of 8 of an `isize`, for a root without pointers.
  #[test]
  fn a_region_is_at_most_isize_max() {
    assert_eq!(limit::<u64>(), isize::MAX as usize - 7);
  }
}
