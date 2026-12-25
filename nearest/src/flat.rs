//! What a region can store, and how a stored value is copied and moved.

use core::{
  convert::Infallible,
  mem::{MaybeUninit, needs_drop},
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
  Emit, Near, Offset, Storage,
  bump::{ALIGN, Bump, Sink, aim, distance},
  edit::{Handle, Place, Plain},
  emit::Blank,
  near::offset,
};

/// The largest region with a `T` at its root, a multiple of [`ALIGN`]: what the pointers of the
/// root reach, and at most `isize::MAX` bytes, like any allocation. Every pointer below the root
/// is at least as wide (see [`fits_behind`]), so every distance inside the region fits its
/// pointer.
#[expect(clippy::cast_possible_truncation, reason = "at most `isize::MAX`")]
pub const fn limit<T: Flat>() -> usize {
  let most = isize::MAX as u64 & !(ALIGN as u64 - 1);
  (if T::REACH < most { T::REACH } else { most }) as usize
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

/// Makes the enum at `at` its `V`th variant: writes its tag, and no other byte. An enum whose tag
/// is in a niche of a field, such as an `Option` of a pointer, has it there.
///
/// # Safety
/// `at` is allocated in the sink for a `T`, and the fields of that variant are written there,
/// before or after.
pub unsafe fn write_tag<T: Pun, const V: usize, S: Storage>(sink: &mut Sink<S>, at: usize) {
  // SAFETY: per the caller.
  unsafe { puns::set_variant::<T, V>(Bump::ptr(sink.buf()).add(at).cast()) }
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
pub unsafe fn write_slice<T: Flat, S: Storage>(src: &[T], sink: &mut Sink<S>, at: usize) {
  // SAFETY: plain data is its bytes, all initialized, and the destination is sized for it; other
  // elements are stored one by one.
  unsafe {
    if T::PLAIN {
      let dst = Bump::ptr(sink.buf()).add(at);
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
pub unsafe fn shift<T: Flat, S: Storage>(buf: *mut Bump<S>, at: usize, n: usize, d: isize) {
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
    #[inline]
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
      #[inline]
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
  #[inline]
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
  #[inline]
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
  #[inline]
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
  #[inline]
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
  #[inline]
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
  #[inline]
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
  #[inline]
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
pub unsafe fn copy_str<O: Offset, S: Storage>(sink: &mut Sink<S>, at: usize, s: &str) {
  let w = size_of::<O>();
  let h = sink.alloc(s.len().saturating_add(w), w, 0);
  // SAFETY: `h` was just allocated for the length and the bytes.
  unsafe {
    sink.write_len::<O>(h, s.len());
    ptr::copy_nonoverlapping(s.as_ptr(), Bump::ptr(sink.buf()).add(h + w), s.len());
    sink.link::<O>(at, h);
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
