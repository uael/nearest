use core::fmt;
#[cfg(not(feature = "alloc"))]
use core::mem::MaybeUninit;

use crate::{
  Flat, Storage,
  flat::{Sink, fits, limit},
};

/// Why bytes could not be loaded.
///
/// [`view`] and the loaders of a [`Region`](crate::Region) return it.
///
/// # Examples
///
/// ```
/// use core::mem::MaybeUninit;
///
/// use nearest::{Error, Near, Region, Word, flat, puns};
///
/// #[flat]
/// struct Msg { id: u8, body: Near<str> }
///
/// let r = Region::new(Msg::new(1, "hi"));
/// let bytes = r.as_bytes().unwrap();
/// let cut = Region::<Msg>::from_bytes(&bytes[..bytes.len() - 1]);
/// // The text, cut short: refused at its pointer, after the byte of `id`.
/// assert_eq!(cut.err(), Some(Error::Invalid(puns::Error::Validity { at: 4 })));
/// let mut small = [MaybeUninit::<Word>::uninit(); 1];
/// let full = Region::<Msg, _>::from_bytes_in(bytes, &mut small[..]);
/// assert_eq!(full.err(), Some(Error::Alloc)); // a valid image, larger than 8 bytes
/// assert_eq!(Error::Alloc.to_string(), "the storage did not give the bytes of the region");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
  /// The bytes could not be read as a valid value.
  ///
  /// It holds what the check of `puns` found. [`puns::Error::Alignment`] is about the address of
  /// the bytes, and [`puns::Error::Limit`] says that the check stopped, not that they are wrong.
  /// [`puns::Error::Size`] also stands for bytes longer than what the pointers of the root reach
  /// (see [`Offset`](crate::Offset#width)).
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

/// Checks that `bytes` start with a valid `T`, and reads it where it is.
///
/// Nothing is copied, so this is the way to read a memory-mapped file. `T` and all that it points
/// to must be aligned where they are, as they always are when the bytes of a region start at a
/// multiple of 8.
///
/// The check is the one of [`puns::from_head`]. Every value must be valid, and every pointee within
/// the bytes, aligned, and in the order in which a copy writes them: depth first, the fields in the
/// order of their declaration and the elements of a list one after the other. Each pointee starts
/// after all that comes before it in this order, so it has one pointer, and overlaps no other
/// value. Bytes that no pointer reaches are allowed. No bytes make the check panic.
///
/// # Reading an old version
///
/// The bytes hold no version number: they are checked as the `T` that is asked for. So a program
/// reads the bytes that its last version saved, as long as they are a value of the new type. An
/// enum can have more variants at its end, if its size and its alignment stay the same, and if no
/// new pointer is so narrow that the old bytes are longer than [what it
/// reaches](crate::Offset#width):
///
/// ```
/// use nearest::{Error, Near, Region, flat, puns::Error::Validity, view};
///
/// #[flat]
/// enum OldExpr { Lit(i64), Neg(Near<OldExpr>) }
///
/// #[flat]
/// enum Expr { Lit(i64), Neg(Near<Expr>), Abs(Near<Expr>) }
///
/// let old = Region::new(OldExpr::neg(OldExpr::Lit(2)));
/// let new: &Expr = view(old.as_bytes().unwrap())?;
/// assert!(matches!(new, Expr::Neg(e) if matches!(**e, Expr::Lit(2))));
///
/// // The old type has no `Abs`: refused at its tag, the first byte.
/// let abs = Region::new(Expr::abs(Expr::Lit(2)));
/// let refused = view::<OldExpr>(abs.as_bytes().unwrap()).err();
/// assert_eq!(refused, Some(Error::Invalid(Validity { at: 0 })));
/// # Ok::<(), nearest::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Invalid`] with what the check found:
///
/// - [`puns::Error::Alignment`] if the address of `bytes` is not aligned for `T`.
/// - [`puns::Error::Size`] if `bytes` is shorter than a `T`, or longer than what its pointers
///   reach.
/// - [`puns::Error::Validity`], with a position, if a value or a pointer is not valid, such as a
///   pointer to an address that is not aligned for its pointee.
/// - [`puns::Error::Limit`] if the check runs out of room for the pointees that still wait, which
///   valid bytes can cause too. It allocates nothing, and does not recurse with the depth of the
///   data: it keeps 64 pointees, and nests the others up to [`puns::AIM_PARTS`] parts of their
///   layouts. So this depends on the type and on the shape of the data. For `enum Expr { Lit(i64),
///   Add(Near<Expr>, Near<Expr>) }`, it stops at a sum whose left operand is a sum, 70 deep, each
///   with a right operand that is a sum 3 deep, and reads one 1,000 deep whose right operands are
///   sums of two numbers.
///
/// # Examples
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
type Probe = [MaybeUninit<crate::Word>; 0];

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

/// Reads the `T` at the start of `bytes`, which are known to be valid, where it is.
///
/// This is [`view`] without the check: nothing is read before the value is used.
///
/// # Safety
///
/// [`view::<T>(bytes)`](view) must return `Ok`, in this build. Reading the value relies on all that
/// it checks.
///
/// Bytes that it accepted at an address that is a multiple of 8 are such bytes at every such
/// address, in every build in which `T` and all that it points to have the same layout, byte order,
/// rules and limits. Those that [`Region::as_bytes`](crate::Region::as_bytes) returns may not be,
/// as it says.
///
/// # Examples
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
#[must_use]
pub const unsafe fn view_unchecked<T: Flat>(bytes: &[u8]) -> &T {
  fits::<T>();
  // SAFETY: per the caller, `view` would accept the bytes: they are aligned for `T` and start
  // with a valid `T`, whose pointers all aim inside them, at addresses aligned for their
  // pointees.
  unsafe { &*bytes.as_ptr().cast::<T>() }
}
