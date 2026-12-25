use core::{
  cmp::Ordering,
  fmt,
  hash::{Hash, Hasher},
  marker::{PhantomData, PhantomPinned},
  num::NonZero,
  ops::Deref,
  panic::{RefUnwindSafe, UnwindSafe},
  pin::Pin,
  ptr, slice,
};

use puns::{
  InPlace, Pun,
  num::{i16be, i16le, i32be, i32le, i64be, i64le},
};

use crate::{
  Emit, Flat,
  aim::Pointee,
  emit::{New, Seq},
};

/// A pointer to a `T` in the same [`Region`](crate::Region).
///
/// It holds the distance from its own address to its pointee, as an [`Offset`] `O` of 4 bytes by
/// default, and dereferences like a `Box`. A `Near<[T]>` is a list and a `Near<str>` a string, with
/// the length stored before the contents. An `Option<Near<T>>` is the size of a `Near<T>`.
///
/// A `Near` exists only in a region, where a builder writes it (see [`Emit`](crate::Emit)): it has
/// no constructor, and is neither `Clone` nor `Copy`. It is not `Unpin` either, so a pinned value
/// keeps its pointers.
///
/// # Size
///
/// What a pointer leads to stands at the next position that is aligned for it, also if it is empty,
/// and takes:
///
/// | Behind a | Its bytes | Aligned to |
/// |---|---|---|
/// | `Near<T, O>` | a `T` | the alignment of `T` |
/// | `Near<[T], O>` | two `O`, which are its capacity and its length, then its elements | the elements to the alignment of `T` or the size of an `O`, the larger one, and the two `O` right before them |
/// | `Near<str, O>` | an `O`, which is its length, then its text | the size of an `O` |
///
/// A list has room for the elements that it is built from, or for as many as the `size_hint` of its
/// iterator promises at least, if those are more. A loaded list is full. A `push` to a full list
/// takes room for one more element if nothing stands after the list. Otherwise, it moves the list
/// to new bytes, with room for twice as many elements and at least 4. What moves or is replaced
/// leaves its bytes behind, so a region in an array, which does not grow, needs room for them too.
/// [`Region::byte_len`](crate::Region::byte_len) counts all of them. A list whose iterator has more
/// items than it promises takes room ahead while it is built, at most half of what an array has
/// left, and gives back what it does not fill, or all but less than 8 bytes of it (see
/// [`from_iter`](Self::from_iter)).
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Pair { a: Near<[u8], i16>, b: Near<[u8], i16> }
///
/// let mut r = Region::new(Pair::new([1, 2], [3, 4]));
/// let built = 2 * 2 + (2 * 2 + 2) + (2 * 2 + 2);
/// assert_eq!(r.byte_len(), built);
/// // The last list takes one more byte.
/// r.edit().b().push(5);
/// assert_eq!(r.byte_len(), built + 1);
/// // The other one moves to the next multiple of 2, with room for 4.
/// r.edit().a().push(5);
/// assert_eq!(r.byte_len(), (built + 2) + 2 * 2 + 4);
/// ```
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat, option};
///
/// #[flat]
/// struct Pair { name: Near<str>, values: Near<[u32]>, next: Option<Near<Pair>> }
///
/// let r = Region::new(Pair::new("a", [1, 2, 3], option(Some(Pair::new("b", (), None)))));
/// assert_eq!(&*r.name, "a");
/// assert_eq!(r.values.iter().sum::<u32>(), 6);
/// assert_eq!(&*r.next.as_ref().unwrap().name, "b");
/// assert_eq!(size_of::<Option<Near<Pair>>>(), 4);
/// ```
#[derive(Pun)]
#[pun(bound(T: Pointee<O> + Pun, O: Pun))]
#[repr(transparent)]
pub struct Near<T: ?Sized, O: Offset = i32> {
  /// The distance from the pointer to its pointee, the field of an eager aim of `puns` at the
  /// pointee that [`Pointee`] maps `T` to (`aim`), read as the layout of `O::NonZero` says. An
  /// `InPlace`, so that a `Near` has no constructor. `puns` reads the pointee (`pointee`, which
  /// its derive writes, and `pointee_mut`, through `puns::aim_mut`).
  #[pun(pointer(pointee: <T as Pointee<O>>::Pointee))]
  pub(crate) off: InPlace<O::NonZero>,
  _t: PhantomData<T>,
}

/// What is never `Unpin`, for the impl below.
pub struct Pinned<T: ?Sized>(PhantomPinned, PhantomData<*const T>);

/// Never, so that a pinned value keeps its pointers. Without this impl the compiler would say so
/// too, but it would first follow the pointer to the `T`, and the pointers there: 28 types, each
/// with a pointer to the next one, reach its recursion limit.
impl<T: ?Sized, O: Offset> Unpin for Near<T, O> where Pinned<T>: Unpin {}

/// The integer in which a [`Near`] keeps its distance.
///
/// # Width
///
/// | `O` | A `Near<T, O>` takes | A region holds at most |
/// |---|---|---|
/// | `i16` | 2 bytes | 32 KiB less 8 bytes |
/// | `i32`, the default | 4 bytes | 2 GiB less 8 bytes |
/// | `i64` | 8 bytes | as much as any allocation, `isize::MAX` bytes less 7 |
///
/// A list and a string store their length as an `O` too. The narrowest pointer that the root of a
/// region holds bounds the region, and so does `isize::MAX`, as for any allocation. An edit that
/// needs more bytes panics, and longer bytes do not load. So pointers can only get wider on the way
/// down: a `Near<T, O>` to a `T` that holds a pointer with a smaller [`LIMIT`](Offset::LIMIT) does
/// not compile. A type can take the width as a parameter:
///
/// ```
/// use nearest::{Near, Offset, Region, flat};
///
/// #[flat]
/// #[derive(Debug, PartialEq)]
/// struct Tree<O: Offset> { id: u32, kids: Near<[Tree<O>], O> }
///
/// let small = Region::new(Tree::<i16>::new(1, [Tree::new(2, ())]));
/// let big = Region::new(Tree::<i64>::new(1, [Tree::new(2, ())]));
/// assert_eq!((small.kids[0].id, big.kids[0].id), (2, 2));
/// assert_eq!((size_of::<Tree<i16>>(), size_of::<Tree<i64>>()), (8, 16));
/// ```
///
/// # Byte order
///
/// `i16`, `i32` and `i64` have the byte order of the machine, like the numbers of Rust, so the
/// bytes of a region of them load as the same value only on a machine of the same byte order. For
/// bytes that go to another machine, in a file or over a network, use the integers of
/// [`puns::num`]: `i16le`, `i32le`, `i64le`, `i16be`, `i32be` or `i64be` as the `O` of every
/// pointer, and its numbers, such as `u32le` or `f64be`, as fields. The bytes of the region are
/// then the same on every machine.
///
/// Where their byte order is the machine's, they read with the same instructions as the native ones
/// on x86-64, and elsewhere with a byte swap. They are arrays of bytes, aligned to 1, so a type
/// that holds them can be smaller.
///
/// ```
/// use nearest::{
///   Near, Region, flat,
///   puns::num::{i32le, u16le},
/// };
///
/// #[flat]
/// struct Table { name: Near<str, i32le>, rows: Near<[u16le], i32le> }
///
/// let r = Region::new(Table::new("ab", [u16le::new(1), u16le::new(2)]));
/// assert_eq!((&*r.name, r.rows[1].get()), ("ab", 2));
/// // The length of the name, then its bytes: little-endian on every target.
/// let bytes = r.as_bytes().unwrap();
/// assert!(bytes.windows(6).any(|w| w == [2, 0, 0, 0, b'a', b'b']));
/// ```
///
/// # Implementing it
///
/// An `Offset` of yours is a struct around one of the offsets above, here with a smaller
/// [`LIMIT`](Offset::LIMIT). It is an integer in two's complement, as its layout as a [`Pun`] type
/// says, which `#[flat]` derives. Its [`NonZero`](Offset::NonZero) is the same integer without
/// zero.
///
/// ```
/// use std::num::NonZero;
///
/// use nearest::{Near, Offset, Region, flat, puns::Pun};
///
/// /// An `i32` of the target, for regions of at most 1 MiB.
/// #[flat]
/// #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// #[repr(transparent)]
/// struct Small(i32);
///
/// /// A `Small` that is not zero.
/// #[derive(Clone, Copy, Pun)]
/// #[pun(crate = nearest::puns)]
/// #[repr(transparent)]
/// struct NonZeroSmall(NonZero<i32>);
///
/// // SAFETY: `Small` is an `i32`, as its layout says, which `to_isize` reads and `from_isize`
/// // writes; `NonZeroSmall` is the same bytes when not zero, a `NonZero<i32>`, so the integer 0 is
/// // the zero bytes, which are `None` for `Option<NonZeroSmall>`. `from_isize` is called within
/// // `LIMIT`, which an `i32` holds.
/// unsafe impl Offset for Small {
///   type NonZero = NonZeroSmall;
///   const LIMIT: u64 = 1 << 20;
///   fn from_isize(n: isize) -> Self {
///     Small(n as i32)
///   }
///   fn to_isize(self) -> isize {
///     self.0 as isize
///   }
/// }
///
/// #[flat]
/// struct Table { name: Near<str, Small>, rows: Near<[u16], Small> }
///
/// let r = Region::new(Table::new("ab", [1, 2]));
/// assert_eq!((&*r.name, &r.rows[..]), ("ab", &[1, 2][..]));
/// let bytes = r.as_bytes().unwrap();
/// assert!(bytes.windows(6).any(|w| w[..4] == 2i32.to_ne_bytes() && w[4..] == *b"ab"));
/// ```
///
/// An offset of a fixed byte order is a struct around one of [`puns::num`], and its `NonZero` one
/// around the [`puns::num::NonZero`] of it:
///
/// ```
/// use nearest::{
///   Near, Offset, Region, flat,
///   puns::{
///     Pun,
///     num::{NonZero, i32le},
///   },
/// };
///
/// /// An `i32le`, for regions of at most 1 MiB.
/// #[flat]
/// #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// #[repr(transparent)]
/// struct SmallLe(i32le);
///
/// /// A `SmallLe` that is not zero.
/// #[derive(Clone, Copy, Pun)]
/// #[pun(crate = nearest::puns)]
/// #[repr(transparent)]
/// struct NonZeroSmallLe(NonZero<i32le>);
///
/// // SAFETY: `SmallLe` is an `i32le`, as its layout says, which `to_isize` reads and `from_isize`
/// // writes; `NonZeroSmallLe` is the `NonZero` of an `i32le`, the same bytes when not zero, so the
/// // integer 0 is the zero bytes, which are `None` for `Option<NonZeroSmallLe>`. `from_isize` is
/// // called within `LIMIT`, which an `i32le` holds.
/// unsafe impl Offset for SmallLe {
///   type NonZero = NonZeroSmallLe;
///   const LIMIT: u64 = 1 << 20;
///   fn from_isize(n: isize) -> Self {
///     SmallLe(i32le::from_isize(n))
///   }
///   fn to_isize(self) -> isize {
///     self.0.to_isize()
///   }
/// }
///
/// #[flat]
/// struct Table { name: Near<str, SmallLe>, rows: Near<[u16], SmallLe> }
///
/// let r = Region::new(Table::new("ab", [1, 2]));
/// assert_eq!((&*r.name, &r.rows[..]), ("ab", &[1, 2][..]));
/// let bytes = r.as_bytes().unwrap();
/// assert!(bytes.windows(6).any(|w| w == [2, 0, 0, 0, b'a', b'b']));
/// ```
///
/// # Valid offsets
///
/// The distances and lengths of a region are the `O`s that `from_isize` makes of an integer within
/// [`LIMIT`](Offset::LIMIT) of 0. The loaders refuse any other, for every `Offset`, and so one
/// whose integer does not fit `isize`, which `to_isize` truncates: an `i64` of 2^32 + 8 on a 32-bit
/// target, or an `i32` of 2^16 on a 16-bit one.
///
/// # Safety
///
/// A region reads and writes the distances and lengths of an `O` only through `from_isize` and
/// `to_isize`, and reads stored ones as values of `Self` and [`NonZero`](Offset::NonZero) made of
/// bytes it checked (see [Valid offsets](#valid-offsets)) or wrote. Its loaders, which are `puns`,
/// read them as their layouts as [`Pun`] types say. It trusts that:
///
/// - **Two's complement.** The bytes of every `Self` are a signed integer in two's complement,
///   `size_of::<Self>()` bytes, which the layout of `Self` is: a scalar whose `Spec` says its byte
///   order and that it is signed (as `i32` and the offsets of [`puns::num`]), or a
///   `#[repr(transparent)]` struct around one. `to_isize` is that integer converted as `as`
///   converts (it truncates an integer wider than `isize`). So every bit pattern of
///   `size_of::<Self>()` bytes is a valid `Self`, and `Self` has no padding.
/// - **Round trip.** `from_isize(n)` is the `Self` whose integer is `n`, for every `n: isize` from
///   `-LIMIT` to `LIMIT`; so `from_isize(0)` is all zero bytes.
/// - **`NonZero`** is `Self` without zero: its valid values are the bit patterns of `Self` other
///   than all zero bytes, its layout is the integer of `Self` without zero (the same byte order and
///   sign), it has the size and the alignment of `Self`, and `Option<Self::NonZero>` has the size
///   of `Self` with `None` all zero bytes (as for a `#[repr(transparent)]` wrapper of a
///   [`core::num::NonZero`]).
/// - **Plain functions.** `from_isize` and `to_isize` depend only on their argument, never panic
///   (`from_isize` is only called within `LIMIT`), and do nothing else.
///
/// What can be checked when compiling is checked where a region uses `O`: `Self` is 2, 4 or 8
/// bytes, `NonZero` and `Option<NonZero>` have its size, `NonZero` has its alignment, and
/// [`LIMIT`](Offset::LIMIT) is a multiple of 8 that the integers of `Self` reach.
// The derives of `core` bound each type parameter by their own trait: with these supertraits, a
// type that is generic over `O: Offset` can have them.
pub unsafe trait Offset: Flat + Copy + fmt::Debug + Eq + Ord + Hash {
  /// A `Self` that is not zero, which is what a `Near` holds.
  ///
  /// Its layout as a [`Pun`] type says how `puns` checks and reads the offset of a `Near`.
  type NonZero: Copy + Pun + Send + Sync + UnwindSafe + RefUnwindSafe;
  /// The size of the largest region whose distances and lengths fit, a multiple of 8.
  ///
  /// It is the same on every target. By default, it is the largest multiple of 8 that a signed
  /// integer of the size of `Self` holds.
  const LIMIT: u64 = (1 << (8 * size_of::<Self>() - 1)) - 8;
  /// Returns the `Self` whose integer is `n`, which is within `LIMIT` of 0.
  fn from_isize(n: isize) -> Self;
  /// Returns the integer of `self`.
  fn to_isize(self) -> isize;
}

/// Rejects, at compile time, an `O` whose layout a region cannot use (see the `# Safety` of
/// [`Offset`]). Every function that reads or writes the bytes of an `O` calls it.
pub const fn offset<O: Offset>() {
  const {
    let w = size_of::<O>();
    assert!(w == 2 || w == 4 || w == 8, "an `Offset` is 2, 4 or 8 bytes");
    assert!(
      size_of::<O::NonZero>() == w && align_of::<O::NonZero>() == align_of::<O>(),
      "the `NonZero` of an `Offset` has its size and its alignment"
    );
    assert!(
      size_of::<Option<O::NonZero>>() == w,
      "`Option` of the `NonZero` of an `Offset` has the size of the `Offset`"
    );
    assert!(
      O::LIMIT % 8 == 0 && O::LIMIT > 0 && O::LIMIT <= (1 << (8 * w - 1)) - 8,
      "the `LIMIT` of an `Offset` is a multiple of 8 that its integers reach"
    );
  };
}

macro_rules! offsets {
  ($($t:ty),*) => {$(
    // SAFETY: an integer of the target, so in its byte order: any bit pattern, `as` round-trips
    // within `MAX` and `isize`, zero is the zero bytes, and `NonZero` is the integer without zero,
    // `None` being zero. Each converts one way that may truncate: `from_isize` never for a
    // distance or a length of a region (at most `LIMIT`), `to_isize` for an integer wider than
    // `isize`, as `as` does, which is not valid in a region (`read` refuses it).
    #[expect(clippy::cast_possible_truncation, reason = "values within a region fit both")]
    unsafe impl Offset for $t {
      type NonZero = NonZero<$t>;
      #[inline]
      fn from_isize(n: isize) -> Self {
        n as Self
      }
      #[inline]
      fn to_isize(self) -> isize {
        self as isize
      }
    }
  )*};
}
offsets!(i16, i32, i64);

macro_rules! fixed {
  ($($name:ident: $raw:ident;)+) => {$(
    // SAFETY:
    // - a byte array, whose bytes are the integer in two's complement in the byte order of the
    //   type, as its layout says (`puns::num`), which `get` reads and `to_isize` converts with
    //   `as`: every bit pattern is a value, and it has no padding;
    // - `new` writes the bytes of the integer in that byte order and `get` reads them back: a
    //   round trip for every integer of its size, which those within `LIMIT` are;
    // - `NonZero` is the `puns::num::NonZero` of the offset: its bytes, of its size and its
    //   alignment (1), valid for every bit pattern but zeros, read as the integer of the byte
    //   order of the offset, as its layout says; `Option` of it has its size (a `const` assertion
    //   of `offset`, where a region uses it), so `None` is the only bit pattern left, zeros;
    // - `from_isize` and `to_isize` are conversions between integers.
    #[expect(clippy::cast_possible_truncation, reason = "values within a region fit both")]
    unsafe impl Offset for $name {
      type NonZero = puns::num::NonZero<$name>;
      #[inline]
      fn from_isize(n: isize) -> Self {
        Self::new(n as $raw)
      }
      #[inline]
      fn to_isize(self) -> isize {
        self.get() as isize
      }
    }
  )+};
}

fixed! {
  i16le: i16;
  i16be: i16;
  i32le: i32;
  i32be: i32;
  i64le: i64;
  i64be: i64;
}

impl<T: Flat, O: Offset> Near<T, O> {
  /// Returns the builder of a pointer to a new `T`, which is written from `value`.
  ///
  /// It is for the elements of a list of pointers, and for a function that returns a builder. A
  /// constructor takes the builder of a `T` itself for a field `Near<T>`, and
  /// [`option`](crate::option) that for a field `Option<Near<T>>`.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat, option};
  ///
  /// #[flat]
  /// struct Boxed { inner: Near<u64>, maybe: Option<Near<u64>>, many: Near<[Near<u64>]> }
  ///
  /// let r = Region::new(Boxed::new(7, option(Some(8)), [Near::new(9)]));
  /// assert_eq!((*r.inner, r.maybe.as_deref(), *r.many[0]), (7, Some(&8), 9));
  /// ```
  pub const fn new(value: impl Emit<T>) -> impl Emit<Self> {
    New(value)
  }
}

impl<T: Flat, O: Offset> Near<[T], O> {
  /// Returns the builder of a list of the items of an iterator.
  ///
  /// The iterator need not know how many items it has, as that of a parser does not. What the items
  /// point to stands after the list, so it moves up when the list grows, and the room that no item
  /// fills goes back in the end. So a region is built in one pass: its values stand in the order of
  /// a copy, which a loader takes. A copy has as many bytes, or less than 8 fewer for each such
  /// list: one whose items point to values of several alignments, or whose iterator gave more items
  /// than it promised. A parser whose lists stand in one
  /// another at any depth gives items of a type that [reads each
  /// itself](crate::Emit#your-own-builders). An iterator whose `size_hint` promises all its items
  /// saves the moves, and the room that the list takes ahead: a storage that does not grow needs
  /// some bytes more than the region has in the end.
  ///
  /// During an edit, an [`Old`](crate::Old) that holds pointers can be one of the items, or inside
  /// one. What it points to stays where it is. So the list keeps the room that it took ahead, and
  /// if it grows after that, it moves, and leaves its old bytes in the region until you compact it.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Text { lines: Near<[Line]> }
  /// #[flat]
  /// struct Line { words: Near<[Near<str>]> }
  ///
  /// // Neither `lines` nor `split` knows how many items it has.
  /// let lines = "one pass\nis enough".lines();
  /// let lines = lines.map(|line| Line::new(Near::from_iter(line.split(' '))));
  /// let text = Region::new(Text::new(Near::from_iter(lines)));
  /// assert_eq!(&*text.lines[1].words[0], "is");
  /// assert_eq!(text.as_bytes(), Region::new(&*text).as_bytes());
  /// ```
  pub const fn from_iter<I: IntoIterator<Item: Emit<T>>>(items: I) -> impl Emit<Self> {
    Seq(items)
  }

  /// Returns an iterator over the elements of a pinned list, all pinned at once.
  ///
  /// [`Place::pin`](crate::Place::pin) pins the value of a place, and says what a pinned value
  /// allows.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Node { id: u32, kids: Near<[Node]> }
  ///
  /// let mut r = Region::new(Node::new(0, [Node::new(1, ()), Node::new(2, ())]));
  /// let NodePin { mut id, kids } = r.edit().pin().project();
  /// for kid in kids.iter_pin_mut() {
  ///   *kid.project().id += 10;
  ///   *id += 1;
  /// }
  /// assert_eq!((r.id, r.kids[0].id, r.kids[1].id), (2, 11, 12));
  /// ```
  #[must_use = "the iterator does nothing unless it is used"]
  pub fn iter_pin_mut(self: Pin<&mut Self>) -> impl ExactSizeIterator<Item = Pin<&mut T>> {
    offset::<O>();
    // SAFETY: As for `Near::as_pin_mut`; the elements are disjoint and stay where they are.
    unsafe {
      (Self::pointee_mut(Pin::get_unchecked_mut(self)).iter_mut())
        .map(|element| Pin::new_unchecked(element))
    }
  }
}

impl<T: ?Sized + Pointee<O> + Pun, O: Offset> Near<T, O> {
  /// Returns the pointee of a pinned pointer, pinned.
  ///
  /// [`Place::pin`](crate::Place::pin) pins the value of a place, and says what a pinned value
  /// allows. The pointee of a list is its slice, which derefs to a `&mut [T]` of plain data. For
  /// other elements, use [`iter_pin_mut`](Near::iter_pin_mut).
  ///
  /// # Examples
  ///
  /// ```
  /// use core::pin::Pin;
  ///
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Scores { best: Near<u32>, all: Near<[u32]> }
  ///
  /// let mut r = Region::new(Scores::new(0, [2, 9, 4]));
  /// // Both fields at once.
  /// let ScoresPin { best, all } = r.edit().pin().project();
  /// let mut best: Pin<&mut u32> = best.as_pin_mut();
  /// let mut all: Pin<&mut [u32]> = all.as_pin_mut();
  /// all.sort_unstable();
  /// *best = all[2];
  /// assert_eq!((*r.best, &r.all[..]), (9, &[2, 4, 9][..]));
  /// ```
  #[must_use]
  pub const fn as_pin_mut(self: Pin<&mut Self>) -> Pin<&mut T> {
    offset::<O>();
    // SAFETY: A `Near` is in a region, which holds its pointee at its offset, in the buffer that
    // the `&mut` comes from, so it has its provenance under tree borrows, as `pointee_mut`
    // requires ("Reading a pointee" in `aim`). A `Near` owns its pointee alone, and a pinned view
    // borrows the handle that it comes from, so the pointee is reached only through the result,
    // and nothing grows the buffer, which would move it, while the pin lives. The pointer is not
    // moved out of the pin.
    unsafe { Pin::new_unchecked(Self::pointee_mut(Pin::get_unchecked_mut(self))) }
  }

  /// The pointee, to write: what `pointee` reads, from a pointer made from `self`
  /// (`puns::aim_mut`).
  ///
  /// # Safety
  ///
  /// The caller must ensure that, for the lifetime of the result, the bytes of the pointee are
  /// accessed only through it, and that what it writes leaves a valid `T`: a `&mut Near` borrows
  /// the bytes of the pointer, not those of its pointee ("Reading a pointee" in `aim`).
  const unsafe fn pointee_mut(&mut self) -> &mut T {
    // SAFETY: A `Near` is in a region, or where `puns` checked it, with a valid pointee at its
    // offset, and a pointer made from `self` has the provenance of the bytes of the pointee under
    // tree borrows ("Reading a pointee" in `aim`). The caller ensures the rest of what `aim_mut`
    // requires.
    unsafe { puns::aim_mut(ptr::from_mut(self), Self::AIMS.pointee) }
  }
}

/// The pointee: a `T`, a slice or a `str`.
impl<T: ?Sized + Pointee<O> + Pun, O: Offset> Deref for Near<T, O> {
  type Target = T;
  #[inline]
  fn deref(&self) -> &T {
    self.pointee()
  }
}

/// Iterates over the elements.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct List { items: Near<[u8]> }
///
/// let r = Region::new(List::new(b"abc".as_slice()));
/// let mut n = 0;
/// for x in &r.items { n += u32::from(*x) }
/// assert_eq!(n, 294);
/// ```
impl<'a, T: Pun, O: Offset> IntoIterator for &'a Near<[T], O> {
  type Item = &'a T;
  type IntoIter = slice::Iter<'a, T>;
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

impl<T: ?Sized + fmt::Debug, O: Offset> fmt::Debug for Near<T, O>
where
  Self: Deref<Target = T>,
{
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    (**self).fmt(f)
  }
}

/// Shows the pointee.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Greeting { to: Near<str>, times: Near<u8> }
///
/// let r = Region::new(Greeting::new("world", 3));
/// assert_eq!(format!("hello {} x{}", r.to, r.times), "hello world x3");
/// ```
impl<T: ?Sized + fmt::Display, O: Offset> fmt::Display for Near<T, O>
where
  Self: Deref<Target = T>,
{
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&**self, f)
  }
}

impl<T: ?Sized + PartialEq, O: Offset> PartialEq for Near<T, O>
where
  Self: Deref<Target = T>,
{
  fn eq(&self, other: &Self) -> bool {
    **self == **other
  }
}

impl<T: ?Sized + Eq, O: Offset> Eq for Near<T, O> where Self: Deref<Target = T> {}

impl<T: ?Sized + PartialOrd, O: Offset> PartialOrd for Near<T, O>
where
  Self: Deref<Target = T>,
{
  fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
    (**self).partial_cmp(&**other)
  }
}

impl<T: ?Sized + Ord, O: Offset> Ord for Near<T, O>
where
  Self: Deref<Target = T>,
{
  fn cmp(&self, other: &Self) -> Ordering {
    (**self).cmp(&**other)
  }
}

impl<T: ?Sized + Hash, O: Offset> Hash for Near<T, O>
where
  Self: Deref<Target = T>,
{
  fn hash<H: Hasher>(&self, state: &mut H) {
    (**self).hash(state);
  }
}
