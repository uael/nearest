//! What `nearest` takes from the layouts of `puns`: numbers of a fixed byte order in a region, a
//! value that holds pointers read as plain data, and from bytes once `puns` checked its pointees,
//! optional pointers, generic types, the alignment of the elements of a list, and the rules of
//! `#[pun(..)]`, checked at load.

use std::{marker::PhantomData, num::NonZero};

use nearest::{
  Flat, Near, Region, flat, option,
  puns::{
    self,
    Error::Validity,
    num::{i16be, i32le, u16le, u32le},
  },
};

// -------------------------------------------------------------------------------------------------
// Enums without fields

/// Only its type names the constant.
#[flat]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side<const N: usize> {
  Left,
  Right(),
}

#[flat]
#[derive(Debug, PartialEq, Eq)]
struct Door {
  side: Side<3>,
  name: Near<str>,
}

#[test]
fn an_enum_without_fields_is_its_tag() {
  let mut r = Region::new(Door::new(Side::Right(), "front"));
  let copy = Region::new(&*r);
  r.edit().side().set(Side::Left);
  assert_eq!(
    [&*r, &*copy].map(|d| (d.side, &*d.name)),
    [(Side::Left, "front"), (Side::Right(), "front")]
  );
}

// -------------------------------------------------------------------------------------------------
// Generic types

/// Two generic types that hold each other: the bounds that the derive of `Pun` would find go round
/// in a circle (`Ping<O>` is `Pun` if the pointer to `Pong<O>` is, which is if `Pong<O>` is...), so
/// `#[flat]` gives it none but the ones of the types, where `O` is `Pun`.
#[flat]
#[derive(Debug, PartialEq, Eq)]
struct Ping<O: nearest::Offset> {
  id: u8,
  pongs: Near<[Pong<O>], O>,
}

#[flat]
#[derive(Debug, PartialEq, Eq)]
enum Pong<O: nearest::Offset> {
  End(bool),
  Ping(Near<Ping<O>, O>),
}

#[flat]
struct Link<T> {
  next: Option<Near<T>>,
}

type Links4<T> = Link<Link<Link<Link<T>>>>;
type Links16<T> = Links4<Links4<Links4<Links4<T>>>>;

/// A type with 32 others behind its pointer, each behind that of the one before. It compiles only
/// if the compiler does not follow them all to tell that it is not `Unpin`.
#[flat]
struct Line {
  first: Near<Links16<Links16<u32>>>,
}

#[test]
fn a_type_can_lead_to_many_others() {
  let r = Region::new(Line::new(Link::new(option(Some(Link::new(None))))));
  assert!(r.first.next.as_ref().is_some_and(|link| link.next.is_none()));
}

/// A generic type whose parameter is what it holds. `Debug` and `PartialEq` read the pointees,
/// whose `Deref` reads with `puns`, which requires the parameter to be `Pun`: `#[flat]` bounds it
/// on the type, so the impls that the derives of `core` write have the bound.
#[flat]
#[derive(Debug, PartialEq, Eq)]
struct Boxed<T> {
  id: u8,
  value: Near<T, i32le>,
  more: Near<[T], i32le>,
}

#[test]
fn generic_types() {
  let r = Region::new(Ping::<i16be>::new(1, [Pong::ping(Ping::new(2, [Pong::End(true)]))]));
  let ping: &Ping<i16be> = nearest::view(r.as_bytes().unwrap()).unwrap();
  assert_eq!((ping.id, ping.pongs.len()), (1, 1));
  let flags = Region::new(Boxed::<bool>::new(1, true, [false, true]));
  let bytes: &Boxed<u8> = nearest::view(flags.as_bytes().unwrap()).unwrap();
  assert_eq!((bytes.id, *bytes.value, &bytes.more[..]), (1, 1, &[0, 1][..]));
  // A `u8` of 2 is no `bool`: refused where the pointee is.
  let two = Region::new(Boxed::<u8>::new(1, 2, [0]));
  let bytes = two.as_bytes().unwrap();
  let at = (&raw const *two.value).addr() - bytes.as_ptr().addr();
  assert_eq!(
    nearest::view::<Boxed<bool>>(bytes).err(),
    Some(nearest::Error::Invalid(Validity { at }))
  );
}

// -------------------------------------------------------------------------------------------------
// Numbers of a fixed byte order, and pointers read as bytes

/// A type that points at itself, with a type parameter.
#[flat]
struct Chain<T> {
  value: T,
  next: Option<Near<Chain<T>>>,
}

/// `puns` checks such a type in a loop, so valid bytes load at every depth.
#[test]
fn a_generic_type_that_points_at_itself_loads_at_every_depth() {
  let depth = if cfg!(miri) { 100 } else { 1000 };
  let mut r = Region::new(Chain::new(0u32, None));
  let mut last = r.edit();
  for value in 1..depth {
    last = last.next().insert(Chain::new(value, None));
  }
  let loaded = Region::<Chain<u32>>::from_bytes(r.as_bytes().unwrap()).unwrap();
  let chain = std::iter::successors(Some(&*loaded), |link| link.next.as_deref());
  assert_eq!(chain.map(|link| link.value).collect::<Vec<_>>(), (0..depth).collect::<Vec<_>>());
}

/// Numbers of a given byte order are stored as their bytes are, and edited in place.
#[flat]
#[derive(Debug, PartialEq, Eq)]
struct Table {
  version: u8,
  count: u32le,
  rows: Near<[u16le], i32le>,
}

#[test]
fn numbers_of_a_byte_order_in_a_region() {
  let mut r = Region::new(Table::new(1, u32le::new(2), [u16le::new(0x0102), u16le::new(3)]));
  // The version, the count, the distance to the length of the rows; the capacity and the length,
  // so placed that the rows are aligned to the width of the offset; the rows.
  let image = [1, 2, 0, 0, 0, 11, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 1, 3, 0];
  assert_eq!(r.as_bytes().unwrap(), image);
  assert_eq!(nearest::view::<Table>(r.as_bytes().unwrap()), Ok(&*r));
  // A byte array: a pointer may be anywhere.
  assert_eq!((align_of::<i32le>(), align_of::<Near<u64, i32le>>()), (1, 1));
  assert_eq!((size_of::<Table>(), align_of::<Table>()), (9, 1));
  // Plain data: a handle derefs to the number itself.
  let t = r.edit();
  *t.count() = u32le::new(3);
  t.rows().push(u16le::new(0xffff));
  let sum = r.rows.iter().map(|row| u32::from(row.get())).sum::<u32>();
  assert_eq!((r.count.get(), sum), (3, 0x0102 + 3 + 0xffff));
  const { assert!(<u32le as Flat>::PLAIN && <i16be as Flat>::PLAIN) };
}

/// A value that holds pointers is read as plain data: an offset is initialized bytes.
#[test]
fn pointers_are_read_as_bytes() {
  let r = Region::new(Table::new(1, u32le::new(2), [u16le::new(3)]));
  assert_eq!(puns::as_bytes(&*r), [1, 2, 0, 0, 0, 11, 0, 0, 0]);
  assert_eq!(puns::head_ref::<Table, u8>(&r), &1);
  assert_eq!(puns::tail_ref::<Table, i32le>(&r).get(), 11);
  assert_eq!(puns::try_pun_ref::<Table, Flagged>(&r).map(|f| f.set), Ok(true));
}

/// Two pointers, which `puns` reads from bytes once it checked their pointees.
#[flat]
#[derive(Debug, PartialEq, Eq)]
struct Two {
  a: Near<u32, i32le>,
  b: Near<u32, i32le>,
}

/// `puns` reads a value that holds pointers from bytes as it reads any value, once it checked
/// every pointee (`Deref` then reads them). Without its compact check, it does not require the
/// image to be compact: two pointers may share a pointee, which a region refuses, since an edit of
/// one pointee through a `&mut` would be seen through the other pointer.
#[test]
fn puns_reads_pointers_from_bytes_once_it_checked_their_pointees() {
  let r = Region::new(Two::new(7, 9));
  let image = r.as_bytes().unwrap();
  let (two, _) = puns::from_head::<Two>(image).unwrap();
  assert_eq!((*two.a, *two.b), (7, 9));
  // In words: an address aligned as a region is, for the pointees.
  let in_words = |bytes: &[u8], f: &dyn Fn(&[u8])| {
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold at least `bytes.len()` bytes, all initialized.
    let at =
      unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    at.copy_from_slice(bytes);
    f(at);
  };
  // `b` aims at the pointee of `a`: two pointers to one pointee, which `puns` refuses where `b`
  // is, since the pointees of a check form a tree.
  let at = core::mem::offset_of!(Two, b);
  let a_target = i32::from_le_bytes(image[..4].try_into().unwrap());
  let b = a_target - i32::try_from(at).unwrap();
  let shared = [&image[..at], &b.to_le_bytes(), &image[at + 4..]].concat();
  in_words(&shared, &|bytes| {
    assert_eq!(puns::from_head::<Two>(bytes).err(), Some(Validity { at }));
    assert_eq!(nearest::view::<Two>(bytes).err(), Some(nearest::Error::Invalid(Validity { at })));
  });
  // `b` aims past the bytes: invalid for both, where `b` is.
  let far = [&image[..at], &1000i32.to_le_bytes(), &image[at + 4..]].concat();
  in_words(&far, &|bytes| {
    assert_eq!(puns::from_head::<Two>(bytes).err(), Some(Validity { at }));
    assert_eq!(nearest::view::<Two>(bytes).err(), Some(nearest::Error::Invalid(Validity { at })));
  });
}

/// A flag, then any bytes.
#[derive(puns::Pun)]
#[pun(crate = nearest::puns)]
#[repr(C)]
struct Flagged {
  set: bool,
  rest: [u8; 8],
}

// -------------------------------------------------------------------------------------------------
// Optional pointers

/// A pointer that may be null.
#[flat]
#[derive(Debug, PartialEq, Eq)]
struct Maybe {
  level: u8,
  owner: Option<Near<u32, i32le>>,
  more: Near<[Maybe], i32le>,
}

/// One that may not.
#[flat]
#[derive(Debug, PartialEq, Eq)]
struct Named {
  level: u8,
  owner: Near<u32, i32le>,
  more: Near<[Maybe], i32le>,
}

#[test]
fn optional_pointers() {
  // `Option<Near>` has the layout of `Near`: zero is `None`.
  assert_eq!(size_of::<Maybe>(), size_of::<Named>());
  let owned = Region::new(Maybe::new(1, option(Some(7)), [Maybe::new(9, None, ())]));
  assert_eq!(Region::<Maybe>::from_bytes(owned.as_bytes().unwrap()).as_deref(), Ok(&*owned));
  // An image whose pointer is not null is one whose pointer may not be.
  let named = nearest::view::<Named>(owned.as_bytes().unwrap()).unwrap();
  assert_eq!((named.level, *named.owner, named.more[0].level), (1, 7, 9));
  assert_eq!(named.more[0].owner, None);
  // One that is null is not: refused where the pointer is.
  let anonymous = Region::new(Maybe::new(2, None, ()));
  let at = core::mem::offset_of!(Named, owner);
  assert_eq!(
    nearest::view::<Named>(anonymous.as_bytes().unwrap()).err(),
    Some(nearest::Error::Invalid(Validity { at }))
  );
}

// -------------------------------------------------------------------------------------------------
// The alignment of the elements of a list

/// Elements of alignment 1, of the size of an aligned integer.
#[flat]
struct Bytes<O: nearest::Offset> {
  quads: Near<[[u8; 4]], O>,
  numbers: Near<[i32le], O>,
  octets: Near<[[u8; 8]], O>,
  pairs: Near<[[u8; 2]], O>,
}

/// Asserts that the elements of each list are at a position, from the root at `base`, that is a
/// multiple of the larger of their alignment and the width of the offset: the layout of a list
/// block, which every way of making or moving a list keeps, and which a check at load requires.
fn aligned<O: nearest::Offset>(bytes: &Bytes<O>, base: usize) {
  fn at<T, O>(list: &[T], base: usize) {
    let align = align_of::<T>().max(size_of::<O>());
    assert_eq!((list.as_ptr().addr() - base) % align, 0, "{}", core::any::type_name::<T>());
  }
  at::<_, O>(&bytes.quads, base);
  at::<_, O>(&bytes.numbers, base);
  at::<_, O>(&bytes.octets, base);
  at::<_, O>(&bytes.pairs, base);
}

fn quad(i: u8) -> [u8; 4] {
  u32::from(i).to_ne_bytes()
}

/// Built, then edited every way that makes or moves a list block (pushes past the capacity,
/// insertions, removals, `retain`, `swap`, a list moved from one place to another, one that comes
/// apart), compacted, cloned, loaded at an odd address, and grown where it is: aligned each time.
fn lists_stay_aligned<O: nearest::Offset>() {
  let mut r = nearest::Region::<Bytes<O>>::new(Bytes::new(
    [quad(1)],
    [i32le::new(2)],
    [[1u8; 8]],
    [[3u8, 0]],
  ));
  let base = |r: &Bytes<O>| (&raw const *r).addr();
  aligned(&r, base(&r));
  let e = r.edit();
  for i in 2..12 {
    e.quads().push(quad(i)); // grows: new blocks
    e.numbers().push(i32le::new(i32::from(i)));
    e.octets().insert(0, [i; 8]);
    e.pairs().push([i, 0]);
  }
  e.quads().retain(|q| u32::from_ne_bytes(*q) % 3 != 0);
  e.quads().swap(0, 2);
  let _ = e.numbers().remove(1);
  // A list moved to another place.
  let old = e.quads().replace([quad(7), quad(8)]);
  e.quads().set(old);
  // The end of a list, in a new block.
  let old = e.numbers().replace(()).into_iter();
  e.numbers().set(Near::from_iter(old.skip(3)));
  let old = e.octets().replace(()).into_iter();
  e.octets().set(Near::from_iter(old.skip(3)));
  let old = e.pairs().replace(()).into_iter();
  e.pairs().set(Near::from_iter(old.skip(3)));
  aligned(&r, base(&r));
  let compact = nearest::Region::<Bytes<O>>::new(&*r);
  aligned(&compact, base(&compact));
  let clone = compact.clone();
  aligned(&clone, base(&clone));
  let image = compact.as_bytes().unwrap();
  let mut odd = vec![0u8; image.len() + 1];
  odd[1..].copy_from_slice(image);
  let loaded = nearest::Region::<Bytes<O>>::from_bytes(&odd[1..]).unwrap();
  aligned(&loaded, base(&loaded));
  let view = nearest::view::<Bytes<O>>(loaded.as_bytes().unwrap()).unwrap();
  aligned(view, base(view));
  // An empty list that ends a loaded image: its first element goes right behind the header.
  let empty = nearest::Region::<Near<[u64], O>>::new(());
  let mut grown = nearest::Region::<Near<[u64], O>>::from_bytes(empty.as_bytes().unwrap()).unwrap();
  grown.edit().push(7);
  assert_eq!((&grown[..], grown.byte_len()), (&[7][..], empty.byte_len() + size_of::<u64>()));
  let at = grown.as_ptr().addr() - (&raw const *grown).addr();
  assert_eq!(at % align_of::<u64>().max(size_of::<O>()), 0);
}

#[test]
fn the_elements_of_a_list_are_aligned_as_declared() {
  lists_stay_aligned::<i16>();
  lists_stay_aligned::<i32>();
  lists_stay_aligned::<i32le>();
  lists_stay_aligned::<i64>();
  lists_stay_aligned::<nearest::puns::num::i64be>();
}

// -------------------------------------------------------------------------------------------------
// Rules

#[flat]
#[derive(Debug, PartialEq, Eq)]
#[pun(assert(lo <= hi))]
struct Span {
  lo: u16le,
  #[pun(valid(..1000))]
  hi: u16le,
}

#[flat]
#[derive(Debug, PartialEq, Eq)]
struct Spans {
  spans: Near<[Span], i32le>,
}

/// A rule on a type that holds pointers.
#[flat]
#[derive(Debug, PartialEq, Eq)]
#[pun(assert(lo <= hi))]
struct Ruled {
  lo: u16le,
  hi: u16le,
  name: Near<str, i32le>,
  next: Option<Near<Ruled, i32le>>,
}

#[flat]
#[derive(Debug, PartialEq, Eq)]
struct Book {
  names: Near<[Ruled], i32le>,
}

/// A value that breaks a rule of its type, and holds pointers, is copied and moved as any
/// other (`Flat::store` and `shift` do not read its rules, which `puns` checks at load):
/// compacted, moved in its list (`insert`, `swap`, `retain`, `replace` and `set`), copied into
/// another region, and still the value it was (under Miri on every target of CI).
#[test]
fn a_value_that_breaks_a_rule_is_copied_and_moved() {
  let leaf = |lo, hi, name| Ruled::new(u16le::new(lo), u16le::new(hi), name, None);
  let show = |b: &Book| {
    (b.names.iter())
      .map(|n| {
        let next = n.next.as_ref().map(|m| (m.lo.get(), &*m.name));
        format!("{} {} {} {next:?}", n.lo.get(), n.hi.get(), &*n.name)
      })
      .collect::<Vec<_>>()
  };
  // `9 > 1` and `8 > 2`: both break `lo <= hi`, one inside the other.
  let bad = Ruled::new(u16le::new(9), u16le::new(1), "bad", option(Some(leaf(8, 2, "worse"))));
  let mut r = Region::new(Book::new((bad, leaf(1, 2, "good"))));
  let names = r.edit().names();
  names.insert(0, leaf(7, 3, "front"));
  names.swap(0, 2);
  names.retain(|n| &*n.name != "front");
  // `bad` moves out of its place, and into the place of `good`.
  let old = names.at(1).replace(leaf(5, 4, "other"));
  names.at(0).set(old);
  let compact = Region::new(&*r);
  let copy = Region::new(Book::new(&r.names[..]));
  let expected = vec!["9 1 bad Some((8, \"worse\"))".to_owned(), "5 4 other None".to_owned()];
  assert_eq!(show(&r), expected);
  assert_eq!(show(&compact), expected);
  assert_eq!(show(&copy), expected);
  // And it is still refused at load.
  assert!(Region::<Book>::from_bytes(compact.as_bytes().unwrap()).is_err());
}

/// A value that breaks a rule of its type can be built and saved, not loaded.
#[test]
fn a_value_that_breaks_a_rule_is_saved_not_loaded() {
  let span = |lo, hi| Span::new(u16le::new(lo), u16le::new(hi));
  let good = Region::new(Spans::new([span(1, 2), span(3, 3)]));
  assert_eq!(Region::<Spans>::from_bytes(good.as_bytes().unwrap()).as_deref(), Ok(&*good));
  // Built and edited without a check: the rules are requirements, not guarantees.
  let mut bad = Region::new(Spans::new([span(1, 2), span(5, 3)]));
  let image = bad.as_bytes().unwrap().to_vec();
  // Refused where the span is, for a rule of the type, or where the field is.
  let place =
    |r: &Region<Spans>, part: *const u8| part.addr() - r.as_bytes().unwrap().as_ptr().addr();
  let at = place(&bad, (&raw const bad.spans[1]).cast());
  assert_eq!(
    Region::<Spans>::from_bytes(&image).err(),
    Some(nearest::Error::Invalid(Validity { at }))
  );
  *bad.edit().spans().at(1).hi() = u16le::new(1000);
  *bad.edit().spans().at(1).lo() = u16le::new(0);
  let copy = Region::new(&*bad);
  let image = copy.as_bytes().unwrap().to_vec();
  // `valid(..1000)` of `hi`.
  let at = place(&copy, (&raw const copy.spans[1].hi).cast());
  assert_eq!(
    Region::<Spans>::from_bytes(&image).err(),
    Some(nearest::Error::Invalid(Validity { at }))
  );
}

/// A module where the names of primitive types mean other types: the code that `#[flat]` writes
/// there names those of `core`.
mod shadowed_primitives {
  use nearest::{Near, Region, flat};

  macro_rules! shadow {
    ($($name:ident)*) => {$(
      #[expect(non_camel_case_types, dead_code, reason = "a name that the generated code uses")]
      type $name = ();
    )*};
  }
  shadow!(u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize f32 f64 char str);

  #[flat]
  #[derive(Debug, PartialEq)]
  enum Cell {
    Empty,
    One(bool),
    Two(bool, bool),
  }

  #[test]
  fn the_fields_of_a_variant_are_written_where_they_are() {
    let r = Region::<Near<[Cell]>>::new((Cell::one(true), Cell::two(false, true), Cell::Empty));
    assert_eq!(r[..], [Cell::One(true), Cell::Two(false, true), Cell::Empty]);
  }
}

// -------------------------------------------------------------------------------------------------
// The types of the fields

/// The same tokens can name another type where they stand again: here by a name that `#[flat]`
/// gives to an item too, which a macro takes from `Self`. A field is moved as what it is in the
/// type, a pointer that is re-aimed.
#[test]
fn a_field_is_moved_as_the_type_that_it_has() {
  type Number = NonZero<u32>;
  trait Pick {
    type Out;
  }
  #[expect(dead_code, reason = "only its type is used")]
  struct __NearestFields<'x>(PhantomData<&'x ()>, [u8]);
  impl Pick for __NearestFields<'_> {
    type Out = Near<Number>;
  }
  impl<T> Pick for T {
    type Out = Number;
  }
  macro_rules! ty {
    (Self) => { <__NearestFields<'static> as Pick>::Out };
    (Link) => { Near<Number> };
  }
  #[flat]
  struct Link {
    to: ty!(Self),
  }

  let number = |n| Number::new(n).unwrap();
  let mut r = Region::new(Link::new(number(5)));
  let mut old = None;
  r.edit().update(|link| {
    old = Some(Region::new(link));
    Link::new(number(6))
  });
  assert_eq!((*r.to, *old.unwrap().to), (number(6), number(5)));
}
