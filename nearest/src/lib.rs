// The README is the crate page. Its links lead to docs.rs, and rustdoc keeps the first definition
// of a link, so these, before it, lead to the items of this build.
//! [Region]: Region
//! [Near]: Near
//! [Edit]: Edit
//! [Old]: Old
//! [pin]: Place::pin
//! [view]: view
//! [from_iter]: Near::from_iter
//! [from_bytes]: Region::from_bytes
//! [as_bytes]: Region::as_bytes
//! [flat]: macro@flat
//! [Offset]: Offset
//! [Storage]: Storage
//! [Flat trait]: Flat
//! [Emit]: Emit
//! [option]: option
//! [Handle]: Handle
#![doc = include_str!("../README.md")]
#![cfg_attr(
  doc,
  expect(rustdoc::redundant_explicit_links, reason = "the README names each link, for GitHub")
)]
#![no_std]
#![deny(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

mod aim;
mod bump;
mod bytes;
mod edit;
mod emit;
mod flat;
mod list;
mod near;
mod region;
mod storage;

pub use bytes::{Error, view, view_unchecked};
pub use edit::{Handle, Old, Place, Plain};
pub use emit::{Emit, Slot, option};
pub use flat::Flat;
pub use near::{Near, Offset};
/// Makes a struct or an enum storable in a region.
///
/// It implements [`Flat`], and generates what you build and edit the type with. For a type `X`:
///
/// | It generates | For | It is |
/// |---|---|---|
/// | `X::new` | a struct with fields | its constructor |
/// | `XInit` | a struct with fields | the same constructor, with the names of the fields |
/// | `X::variant` | each variant with fields | its constructor, named after the variant in snake case |
/// | [`Edit<X>`](Edit) | every type | the handle of a place that holds an `X` |
/// | `XMut` | an enum with fields | the handles of the fields of its variant |
/// | `X::project`, `XPin` | a type with fields | the fields of a pinned value |
///
/// `XInit`, `XMut` and `XPin` are types next to `X`. They, the constructors and the fields of
/// `XInit` have the visibility of `X`, also for a field of `X` that is private.
///
/// # Constructors
///
/// A constructor takes for each field what the handle of the field writes (see [`Flat::Value`] and
/// [`Emit`]): for a list or a string its contents, and for a field `Near<T>` a builder of the `T`,
/// for which it makes the pointer. A `Near<Near<u32>>` takes a `u32` too. An optional pointer takes
/// `None`, or what [`option`] returns. `XInit { name: "f", blocks: () }` takes the same as
/// `X::new("f", ())`, in any order.
///
/// `#[flat(rename = "name")]` gives a constructor another name. A struct needs it to have a `new`
/// of its own, and a variant when another one would have the same constructor. `#[flat(into)]`
/// makes the parameter of a field of plain data an `impl Into` of its type:
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat(rename = "build")]
/// #[derive(Clone, Copy, PartialEq, Debug)]
/// struct Id(u32);
///
/// // Returns an `Id`, where `Id::build` returns a builder of one.
/// impl Id {
///   const fn new(n: u32) -> Self { Self(n) }
/// }
///
/// #[flat]
/// enum Value {
///   Int(#[flat(into)] i64),
///   #[flat(rename = "text")]
///   Str(Near<str>),
/// }
///
/// let r = Region::new(Value::int(7u8));
/// assert!(matches!(&*r, Value::Int(7)));
/// let r = Region::new(Value::text("hi"));
/// assert!(matches!(&*r, Value::Str(s) if &**s == "hi"));
/// assert_eq!(*Region::new(Id::build(7)), Id::new(7));
/// ```
///
/// The names `project`, `self`, `super` and `crate` get a trailing underscore, as in `project_` for
/// a variant `Project`. Another keyword is a raw identifier, as in `r#type` for a variant `Type`.
///
/// In a generic type, a field `T` or `Near<T>` of a type parameter `T` takes a builder of a `T`. If
/// it is written with an alias, it takes one of a `T::Value`, which is the same with the bound `T:
/// Flat<Value = T>`, and a call may have to name the type, as in `X::<u64>::new(5)`.
///
/// # Handles
///
/// The handle of a struct has a method for each field, with the name and the visibility of the
/// field, which returns the handle of the field. For a tuple struct these are `_0`, `_1` and so on.
/// A field called `set`, `replace`, `update` or `pin` gets a trailing underscore, as in `set_`.
///
/// The handle of an enum with fields has `as_mut`, which returns an `XMut`. It has the variants of
/// `X`. One with a single field holds the handle of the field. One with several holds a handle with
/// a method for each, because only one handle is usable at a time. This handle has no `set`, so the
/// variant stays while it lives.
///
/// # Pinned values
///
/// `X::project` takes a `Pin<&mut X>`, such as [`Place::pin`] returns, and returns an `XPin`: a
/// struct or an enum with the shape of `X`, whose fields are all pinned. `X` is `Unpin` exactly
/// when its fields are. This is an impl that `#[flat]` writes, so the type cannot have one of its
/// own.
///
/// # Rules
///
/// `#[flat]` derives [`puns::Pun`], whose options can be written on the type. Two of them say which
/// values are valid: `#[pun(valid(..))]` on a field and `#[pun(assert(..))]` on a struct. The
/// loaders check them. Building and editing a value do not, because safe code can write any value
/// into a field at any time: a value that breaks a rule is saved by [`Region::as_bytes`], and
/// refused when it is loaded. The error has the position of the field or, for an `assert`, of the
/// struct.
///
/// ```
/// use nearest::{Error, Region, flat, puns::Error::Validity};
///
/// #[flat]
/// #[pun(assert(lo <= hi))]
/// struct Span { lo: u32, hi: u32 }
///
/// let right = Region::new(Span::new(1, 2));
/// assert!(Region::<Span>::from_bytes(right.as_bytes().unwrap()).is_ok());
/// let wrong = Region::new(Span::new(2, 1));
/// let refused = Region::<Span>::from_bytes(wrong.as_bytes().unwrap()).err();
/// assert_eq!(refused, Some(Error::Invalid(Validity { at: 0 })));
/// ```
///
/// # Layout
///
/// A struct becomes `#[repr(C)]`, unless it is already `C` or `transparent`, and an enum
/// `#[repr(u8)]`. So the layout does not depend on the order that the compiler would choose for the
/// fields.
///
/// # Compile-time errors
///
/// `#[flat]` refuses
///
/// - a lifetime parameter, because a stored type borrows nothing;
/// - a union, an enum without variants, and one with more than 256;
/// - `repr(packed)`, a `repr` of an enum other than `u8`, and an explicit discriminant;
/// - `#[cfg]` on a field or a variant, because the macro reads the type before the compiler applies
///   it: write the whole type once for each `cfg`;
/// - `#[pin_v2]`, and a derive of [`puns::Pun`] beside its own.
///
/// The type of a field must be [`Flat`], and as visible as the type. Each type parameter gets the
/// bound [`Flat`], on the type itself, so that a derive such as `Debug` can read what the pointers
/// lead to: you do not have to write it.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// #[derive(Debug, PartialEq)]
/// enum Json { Null, Num(f64), Str(Near<str>), Arr(Near<[Json]>), Obj(Near<[Field]>) }
///
/// #[flat]
/// #[derive(Debug, PartialEq)]
/// struct Field { key: Near<str>, value: Json }
///
/// // Tuples are lists whose elements may be different builders.
/// let mut doc = Region::new(Json::obj((
///   Field::new("a", Json::Num(1.0)),
///   Field::new("b", Json::arr((Json::Null, Json::str("x")))),
/// )));
/// if let JsonMut::Obj(fields) = doc.edit().as_mut() {
///   fields.at(0).value().set(Json::Null);
///   let key = fields.at(1).key().replace("c");
///   fields.at(0).key().set(key); // the old key moves
/// }
/// let Json::Obj(fields) = &*doc else { unreachable!() };
/// assert_eq!((&*fields[0].key, &fields[0].value), ("b", &Json::Null));
/// assert_eq!(fields[1].value, *Region::new(Json::arr((Json::Null, Json::str("x")))));
/// ```
pub use nearest_derive::flat;
/// The crate that checks the bytes of a region, and has the numbers of a fixed byte order.
///
/// It is re-exported so that [`puns::num`], and the derive that `#[pun(..)]` belongs to, are those
/// of the version that `nearest` uses.
pub use puns;
pub use region::Region;
pub use storage::{Buf, Storage, Word};

/// The handle of a place that holds a `T`, during the edit `'e` of a region of the storage `S`.
///
/// [`Region::edit`] returns the handle of the root, and a handle returns those of the places inside
/// its own:
///
/// | The place holds | Its handle | Its methods |
/// |---|---|---|
/// | a `#[flat]` struct | generated | one for each field, which returns the handle of the field |
/// | a `#[flat]` enum `X` | generated | `as_mut`, if a variant has fields, which returns the handles of the fields as an `XMut` |
/// | `Near<T>` | the handle of the `T` | |
/// | plain data, `[T; N]`, `Near<[T]>`, `Near<str>`, `Option<T>` | [`Place`] | listed on its page |
///
/// Every handle also has `set`, `replace` and `update`, and every one but a [`Plain`] has `pin`:
/// [`Place`] documents them. A handle dereferences to the value, mutably if the value is plain data
/// (`T: Copy`). It is neither `Send` nor `Sync`: an edit stays on one thread.
///
/// A handle is a `&mut Edit<T>`, but that of a number, a `bool` or a `char` is a [`Plain`], so that
/// one star reaches the value: `*c.hits() += 1`. Its [`edit`](Plain::edit) is the `&mut Edit<T>`,
/// which has `pin`. An array and a `#[flat]` type that is `Copy` take two, as in `**block.term() =
/// Term::Ret(0)`, because their handles have methods that lead inside.
///
/// # Lifetimes
///
/// In `&'a mut Edit<'e, T>`, the edit `'e` is the borrow of the region that [`Region::edit`] takes.
/// Every handle of the edit has the same one. `'a` borrows the handle that this one came from, so
/// one handle is usable at a time. A function that only takes a handle leaves both out, as `hit`
/// does below. One that returns a handle, or an [`Old`], names them:
///
/// ```
/// use nearest::{Edit, Near, Old, Region, flat};
///
/// #[flat]
/// struct Block { insts: Near<[Inst]> }
/// #[flat]
/// struct Inst { op: u8, args: Near<[u32]> }
///
/// fn first<'a, 'e>(b: &'a mut Edit<'e, Block>) -> &'a mut Edit<'e, Inst> {
///   b.insts().at(0)
/// }
///
/// fn pop<'e>(b: &mut Edit<'e, Block>) -> Old<'e, Inst> {
///   let last = b.insts().len() - 1;
///   b.insts().remove(last)
/// }
///
/// let mut r = Region::new(Block::new([Inst::new(1, [10]), Inst::new(2, [20])]));
/// let b = r.edit();
/// *first(b).op() = 3;
/// let popped = pop(b);
/// b.insts().insert(0, popped);
/// assert_eq!((r.insts[0].op, r.insts[1].op), (2, 3));
/// ```
///
/// # Examples
///
/// ```
/// use nearest::{Edit, Near, Region, flat};
///
/// #[flat]
/// struct Counter { hits: u64, log: Near<[u64]> }
///
/// fn hit(c: &mut Edit<Counter>) {
///   *c.hits() += 1;
///   let n = c.hits;
///   c.log().push(n);
/// }
///
/// let mut r = Region::new(Counter::new(0, ()));
/// hit(r.edit());
/// hit(r.edit());
/// assert_eq!((r.hits, &r.log[..]), (2, &[1, 2][..]));
/// ```
pub type Edit<
  'e,
  T,
  #[cfg(feature = "alloc")] S = Buf<alloc::alloc::Global>,
  #[cfg(not(feature = "alloc"))] S,
> = <T as Flat>::Edit<'e, S>;

/// Plumbing for the code [`#[flat]`](flat) generates. Not public API.
#[doc(hidden)]
pub mod __private {
  use crate::Storage;
  pub use crate::{
    bump::{Bump, Sink},
    emit::Blank,
    flat::{copy_tag, fits, reach, variant_offset, write_tag},
  };

  /// Names the type of the field `K` of the variant `I` of a `#[flat]` type. A struct is the
  /// variant 0.
  pub trait Field<const I: usize, const K: usize> {
    /// The type, as it is written in the type.
    type Type;
  }

  /// Names the handle of a variant with several fields, for `XMut`.
  pub trait Variant<const I: usize> {
    /// The handle, during the edit `'e`, in a region of the storage `S`.
    type Edit<'e, S: Storage + 'e>: ?Sized;
  }
}
