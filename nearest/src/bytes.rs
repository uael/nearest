use core::fmt;
#[cfg(not(feature = "alloc"))]
use core::mem::MaybeUninit;

use crate::{
  Flat, Storage,
  flat::{Sink, fits, limit},
};

/// Why bytes could not be loaded: the error of [`view`] and
/// [`Region::from_bytes_in`](crate::Region::from_bytes_in).
///
/// ```
/// use core::mem::MaybeUninit;
///
/// use nearest::{Error, Near, Region, flat, puns};
///
/// #[flat]
/// struct Msg { id: u8, body: Near<str> }
///
/// let r = Region::new(Msg::new(1, "hi"));
/// let bytes = r.as_bytes().unwrap();
/// let cut = Region::<Msg>::from_bytes(&bytes[..bytes.len() - 1]);
/// // The text, cut short: refused at its pointer, after the byte of `id`.
/// assert_eq!(cut.err(), Some(Error::Invalid(puns::Error::Validity { at: 4 })));
/// let mut small = [MaybeUninit::<u64>::uninit(); 1];
/// let full = Region::<Msg, _>::from_bytes_in(bytes, &mut small[..]);
/// assert_eq!(full.err(), Some(Error::Alloc)); // a valid image, larger than 8 bytes
/// assert_eq!(Error::Alloc.to_string(), "the storage did not give the bytes of the region");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
  /// The bytes are not the image of a valid value: what the check of `puns` found
  /// ([`puns::from_head`]). [`puns::Error::Size`] also for bytes longer than the limit of the
  /// root (see [`Offset`](crate::Offset)).
  Invalid(puns::Error),
  /// The storage did not give the bytes of the region.
  Alloc,
}

impl fmt::Display for Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Invalid(error) => write!(f, "invalid region bytes: {error}"),
      Self::Alloc => f.write_str("the storage did not give the bytes of the region"),
    }
  }
}

impl core::error::Error for Error {}

/// The value at the start of `bytes`, read in place, for example from a memory-mapped file.
///
/// The check is the one of `puns` ([`puns::from_head`]): the slice aligned for `T`, every value
/// and every pointee valid, each pointee within the bytes and aligned for it, the pointees in the
/// order of a copy, each after everything before it. Bytes that no pointer reaches are allowed,
/// after the value or between pointees. So two pointers to one pointee, a pointee that overlaps a
/// value, and a cycle are refused. It is `const`, and takes no memory: the pointees that wait for
/// their check are kept in its own frame, which bounds them (see Errors).
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Msg { id: u8, body: Near<str> }
///
/// let r = Region::new(Msg::new(1, "hi"));
/// let bytes = r.as_bytes().unwrap(); // the region's own buffer, aligned as a region is
/// let msg: &Msg = nearest::view(bytes)?;
/// assert_eq!(&*msg.body, "hi");
/// # Ok::<(), nearest::Error>(())
/// ```
///
/// # Errors
/// [`Error::Invalid`] with what `puns` found if the bytes do not start with a valid `T` (an
/// address not aligned for `T` is [`puns::Error::Alignment`]), or with [`puns::Error::Size`] if
/// they are longer than the limit of `T`. [`Error::Invalid`] with [`puns::Error::Limit`] for
/// bytes whose check would keep more pointees waiting than the 64 entries of its frame, and then
/// nest past [`puns::AIM_PARTS`] parts the ones that find no entry, valid or not. The parts are
/// those of the layouts, so the depth depends on the type: for
/// `enum Expr { Lit(i64), Add(Near<Expr>, Near<Expr>) }`, a sum whose left operand is a sum, 70
/// deep, each with a right operand that is a sum 3 deep, stops so.
pub const fn view<T: Flat>(bytes: &[u8]) -> Result<&T, Error> {
  view_in::<T, Probe>(bytes)
}

/// The storage in which `view` instantiates the stores of its type: with `alloc`, the default,
/// which a region of the type instantiates anyway.
#[cfg(feature = "alloc")]
type Probe = crate::Buf<alloc::alloc::Global>;
/// The storage in which `view` instantiates the stores of its type: an empty array, which runs
/// nothing.
#[cfg(not(feature = "alloc"))]
type Probe = [MaybeUninit<Word>; 0];

/// [`view`], which instantiates the stores of `T` in the storage `S`: a region in `S` instantiates
/// them anyway, so a loader of such a region adds none.
pub const fn view_in<T: Flat, S: Storage>(bytes: &[u8]) -> Result<&T, Error> {
  fits::<T>();
  // A read refuses at compile time what a build refuses: the stores of a value of `T`, which this
  // instantiates, assert at every depth where a pointer may lead (`fits_behind`). A constant
  // cannot hold that assertion: the types that a recursive type reaches lead back to it, a cycle
  // of constants, which Rust refuses (E0391), where functions instantiate each other. Any storage
  // will do.
  let _: unsafe fn(&T, &mut Sink<S>, usize) = T::store;
  if bytes.len() > limit::<T>() {
    return Err(Error::Invalid(puns::Error::Size));
  }
  match puns::from_head::<T>(bytes) {
    Ok((value, _)) => Ok(value),
    Err(error) => Err(Error::Invalid(error)),
  }
}

/// [`view`] without the check, for bytes that are trusted, or that the caller checked itself:
/// nothing is read before the value is used.
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Msg { id: u8, body: Near<str> }
///
/// let r = Region::new(Msg::new(1, "hi"));
/// let bytes = r.as_bytes().unwrap(); // the region's own buffer, aligned as a region is
/// assert!(nearest::view::<Msg>(bytes).is_ok());
/// // SAFETY: `view` accepts the bytes, in this build.
/// let msg: &Msg = unsafe { nearest::view_unchecked(bytes) };
/// assert_eq!(&*msg.body, "hi");
/// ```
///
/// # Safety
/// [`view::<T>(bytes)`](view) would return `Ok`, in this build: every offset and length is an `O`
/// that `from_isize` makes (see [`Offset`](crate::Offset)). Bytes that [`view`] accepted, or a
/// check of the caller's that accepts no more than it, are such bytes in every build with the same
/// layout of `T`, at an address aligned as a region is. The bytes of
/// [`Region::as_bytes`](crate::Region::as_bytes) may not be: see there.
#[must_use]
pub const unsafe fn view_unchecked<T: Flat>(bytes: &[u8]) -> &T {
  fits::<T>();
  // SAFETY: per the caller, `view` would accept the bytes: they are aligned for `T` and start
  // with a valid `T`, whose pointers all aim inside them, at addresses aligned for their
  // pointees.
  unsafe { &*bytes.as_ptr().cast::<T>() }
}

/// An element of a storage for the instantiation of `view`: aligned to 8 on every target.
#[cfg(not(feature = "alloc"))]
#[repr(align(8))]
struct Word;
