# nearest — specification

This file is the specification of the crate: code, tests and documentation follow it. Commands,
toolchain, releases and style are in the root `CLAUDE.md`. The user's documentation is the root
`README.md`, which is the crate page too, and the docs of each item: a fact stands on the item that
it belongs to, and the README links to it. Their examples are doc tests. Longer ones are in
`examples/` (`expr`, `passes`, `ir`).

## Idea

A `Region<T>` keeps a `T` and everything it points to in one buffer. A pointer is a `Near<T, O>`:
the distance from its own address to its pointee, an `O` (`i32`, 4 bytes, by default; `i16` or
`i64`). So copying the buffer copies the value (`Clone` is a `memcpy`), reading is plain `&T`
(`Near` derefs like `Box`), and the bytes mean the same at any address (a region is saved and loaded
as bytes). Stable Rust, `#![no_std]`, no dependency but the macro and `puns` (and `serde`,
optional). Aliasing, lifetimes, moves and the tree shape are enforced by types; see [Runtime
checks](#runtime-checks) for the rest.

`puns` (type punning proven at compile time, same owner) knows the layout and the valid values of
every stored type: `#[flat]` derives `puns::Pun`, and so does `Near`, with an eager aim of `puns` at
its pointee (see [Pointers and `puns`](#pointers-and-puns)). So the loaders check bytes with `puns`
alone, pointees included (`puns::from_head`), and the numbers of a fixed byte order of `puns::num`
make the bytes of a region the same on every machine.

## Public surface

- `#[flat]`: attribute for structs and enums (see [Generated code](#generated-code)); every
  `#[flat]` type is a `puns::Pun` type.
- `nearest::puns`: the crate `puns`, re-exported, so that `puns::num` and the derive are those of
  the version that `nearest` uses.
- `trait Flat: puns::Pun + Sized + 'static`: `type Edit<'e, S: Storage + 'e>: ?Sized + Handle<'e,
  Self::Value, S>`, `type Value: Flat` (what its handle writes and a constructor takes for a field:
  `Self`, the pointee's for `Near<T>`), `type Ref<'a, 'e: 'a, S: Storage + 'e>: Handle<'e,
  Self::Value, S>` (what getters give: `&'a mut Edit<'e, Self, S>`, a `Plain` for plain data); the
  rest is hidden.
  `trait Emit<T>`: all hidden; "can be written as a `T`". `type Edit<'e, T, S = Buf<Global>> =
  <T as Flat>::Edit<'e, S>`: the handle of a place holding a `T`.
- `Near<T, O: Offset = i32>`: `const` builders `new`, `from_iter`; pinned view `as_pin_mut`
  (`const`), `iter_pin_mut`.
- `unsafe trait Offset`: the integer of a `Near`, implemented for `i16`, `i32`, `i64`, for
  `puns::num::{i16le, i32le, i64le, i16be, i32be, i64be}`, and open to the user's: `type
  NonZero` (a `puns::Pun` type), `LIMIT` (defaulted from the size), `from_isize`, `to_isize`;
  its `# Safety` is the contract (see [Offsets](#offsets)), and the layouts of `Self` and `NonZero`
  say the byte order of its integer. Its supertraits `Flat + Copy + Debug + Eq + Ord + Hash` let a
  type generic over the width be `#[flat]` (which bounds every type parameter by `Flat`) and derive
  the usual traits.
- `Region<T, S: Storage = Buf<Global>>`: `new`, `from_bytes` (`Buf<Global>`); `new_in`,
  `from_bytes_in`, `edit`, `reserve`, `as_bytes`, `byte_len`; `unsafe` `from_bytes_unchecked_in`.
- Functions `const fn view::<T>(bytes)`; `unsafe` `view_unchecked::<T>(bytes)`.
- `unsafe trait Storage`: `unsafe fn bytes(this: *const Self) -> NonNull<[u8]>`, `fn grow(&mut
  self, len: usize)` (provided); the memory of a region (see [Storage](#storage)). Implemented by
  `Buf<A: Allocator>` (`new(alloc)`, `Default`), `[MaybeUninit<Word>; N]` and `&mut
  [MaybeUninit<Word>]`.
- `Word`: eight bytes aligned to 8, without padding, the element of an array or a slice storage.
- `trait Handle<'e, T: Flat, S: Storage + 'e = Buf<Global>>`: `set`, `replace`, `update`,
  implemented by every handle (each also has them as its own methods) and by a `&mut` to one: the
  bound of `Flat::Edit` and `Flat::Ref`, for code generic over the stored type.
- `Place<'e, T, S>`: the handle of a `T` that is plain data, a list, a string or an optional
  pointer, in a region of storage `S` (`Buf<Global>` by default, with `alloc`): `set`, `replace`,
  `update`, `pin`; for a `Near<[T], O>` also `push`, `insert`, `remove`, `swap`, `truncate`,
  `retain`, `at`, `try_at`; for an `Option<Near<T, O>>` also `as_mut`, `insert`, `take`.
- `Plain<'a, 'e, T, S>`: the `Place` of plain data by value; `edit` gives the `&mut Place`.
- `Old<'e, T, S>`: no methods; a value that left its place, which can only be written somewhere.
- `enum Error`: `Invalid(puns::Error)`, `Alloc`; the error of every loader.

Trait impls: `Region`: `Deref`, `Clone` (`S: Clone`), `Debug`, `Display`, `PartialEq`, `Eq`;
with `serde`, `Serialize` and `Deserialize` (`S: Default`). Its storage is dropped with it.
`Buf`: `Storage`, `Default`, `Clone` (`A: Clone`: a `Buf` with no block), `Drop` (gives the block
back), `Send`/`Sync` as `A`. `Near`: `Deref`, `Debug`, `Display`, `PartialEq`, `Eq`, `PartialOrd`,
`Ord`, `Hash`, and `IntoIterator` for `&Near<[T]>`; `Debug`, `Display` and the comparisons forward
to the value or the pointee. Handles: `Deref`, and `DerefMut` for plain data. `Error`: `Debug`,
`Display`, `core::error::Error`, `Clone`, `Copy`, `PartialEq`, `Eq`.

Hidden: `nearest::__private::{Bump, Sink, fits, byte_tag, numbered, reach, variant_offset, Field,
Variant}`, `Place::{new, field, value, value_mut}` and `Handle::place`, the plumbing of the macro
(those that take a place without `self` do so because a method would hide one of the value, such as
the `get` of a slice); `Near::AIMS`, which the derive of `puns` writes, and which names the aim of a
`Near` for `puns::aim_mut`; the hidden items of `Flat` (`wrap`, `PLAIN`, `REACH`, `edit`, `store`,
`shift`; `PLAIN` is not given: it is `Pun::LAYOUT.is_plain()` and no eager aim,
`!Pun::LAYOUT.holds_eager_aims()`) and `Emit` (`emit`, `plain`). The trait `aim::Pointee<O>`, which
maps the `T` of a `Near<T, O>` to the pointee of its aim, is public in a private module: a bound of
`Near` and its `Deref` that a user cannot name or implement. So is `flat::AsSelf`, the bound of the
`Deref` of a `Place` to its `T`: plain data and optional pointers. Nothing else is public; do not
add public items.

Features:

- `alloc` (default) gives the default `A = Global` (so `Region<T>`, `Region::new` and
  `Region::from_bytes`; a `#[cfg]` on the generic parameter). Without it nothing allocates but
  the storage a region names, such as an array, and every loader remains, since a check takes no
  memory. The feature is additive: code that builds without it names every storage, so it
  builds with it.
- `serde` (implies `alloc`; the optional `serde` dependency, without its `std`) makes a `Region`
  `Serialize` and `Deserialize` as its bytes (see [Bytes](#bytes)). It adds no public item.

## Stored types

| Type | `Edit` |
|---|---|
| `u8`..`u64`, `i8`..`i64`, `f32`, `f64`, `bool`, `char`, `NonZero<_>` of those integers | `Place<'e, Self, S>` |
| the numbers of `puns::num`: `u16le`..`u128be`, `i16le`..`i128be`, `f32le`..`f64be` (byte arrays, every value valid), `u8c<V>`, `u8in<MIN, MAX>`, `u16lec<V>`..`u128bec<V>` (checked as `puns::try_pun` checks them) | `Place<'e, Self, S>` |
| `[T; N]`, `T: Flat + Copy`, `N > 0` | `Place<'e, Self, S>` |
| `Near<T, O>`, `T: Flat` | `Edit<'e, T, S>`: the handle is the pointee's |
| `Near<[T], O>`, `T: Flat` | `Place<'e, Self, S>` |
| `Near<str, O>` | `Place<'e, Self, S>` |
| `Option<Near<T, O>>`, `T: Flat` | `Place<'e, Self, S>` (it is an `O`, `None` is 0) |
| `#[flat]` types | generated |

`Flat: 'static`: a stored type has no lifetime. Alignment at most `ALIGN` (8, see
[Layout](#layout)), non-zero size and no drop glue are checked at compile time by `fits`, a `const`
block that every use instantiates (building, editing, checking bytes, the unchecked loaders); the
alignment through `aligned::<T>()`, which a unit test of the library checks on each Miri target, and
`a_region_is_aligned_to_8` with a type aligned to 8. Every use of a pointer also instantiates
`fits_behind`: its pointee holds no narrower pointer (see [Layout](#layout)). Plain data means `T:
Copy`; a `Copy` type cannot contain a `Near`, so it is safe to hand out as `&mut T`.

## Layout

- The root is at position 0. Byte 0 of the buffer is aligned to `ALIGN = 8` on every target
  (`flat.rs`): every storage gives its bytes so aligned. It is also the largest alignment of a
  position (a stored type, or the elements of a list behind `i64`), so positions and addresses
  agree modulo 8: a position aligned for a type is an address aligned for it, and a check of
  `puns` by address is a check by position. Offsets and lengths are read and written unaligned
  (`read_unaligned`, `Sink::write`), as they always were.
- `Near<T, O>`: `NonZero<O>`, pointee address minus own address. Below, `w` is `size_of::<O>()`.
- `Near<str, O>` points at an `O` length, `w`-aligned; the bytes follow.
- `Near<[T], O>` points at an `O` length; the elements follow at `+w`, an `O` capacity sits at
  `-w`. The elements are aligned to `max(w, align_of::<T>())` and the header `[cap][len]` takes
  the `2w` bytes before them (`Bump::alloc` places a block by its byte `inset = 2w`). With `i32`
  and `i64` the block itself starts so aligned; with `i16`, before 8-aligned elements, it starts
  4 bytes past a multiple of 8.
- `#[flat]` adds `#[repr(C)]` to structs (unless already `C` or `transparent`) and `#[repr(u8)]`
  to enums: the layout does not depend on the compiler's field order. The tag of a variant is its
  number, which `numbered` proves of the type as compiled, and the offsets of its fields are those
  that `puns` finds there (`variant_offset`). An enum without fields is one byte (`byte_tag`) and
  keeps the tags that the compiler gives to its names, which another attribute may set, such as one
  for bit flags.
- A region holds at most the limit of its root type, `limit::<T>()`: `T::REACH` (hidden `Flat`
  const: the `Offset::LIMIT`, `iN::MAX & !7`, of the narrowest pointer `T` holds by value, not
  through a pointer; `u64::MAX` without one) capped at `isize::MAX & !7`. So 32760 bytes with
  `i16` at the root, `i32::MAX & !7` with `i32`, `isize::MAX & !7` with `i64`. Limits are
  multiples of `ALIGN` (8), the largest alignment of a position, so that a position aligned up
  from below a limit stays below it; this is about positions, not addresses, and not about
  words. On a 16-bit target every limit is `isize::MAX & !7` = 32760. A pointer only
  leads to types whose `REACH` is at least its own `LIMIT` (`fits_behind`): widths grow, or stay,
  going down, so every distance and length in the region fits its `O`. `REACH` and `LIMIT` are
  `u64` so the rule is the same on every target (an `i64` pointer to an `i32` one is rejected on
  32-bit targets too, where both reach 2 GiB).

## Offsets

An `O: Offset` is how a region reads and writes the distances of its pointers and the lengths and
capacities of its lists and strings: only through `O::from_isize` and `O::to_isize`, and by
reading stored bytes as `O` (`read_unaligned`) or as `O::NonZero` (the field of a
`Near`). Its bytes are a two's complement integer in the byte order that its layout says, a
`puns` scalar (`Spec`) or a `#[repr(transparent)]` struct around one: `i16`, `i32`, `i64` are
native-endian; `i16le`, `i32le`, `i64le`, `i16be`, `i32be`, `i64be` of `puns::num` (byte arrays,
of alignment 1, implemented in `near.rs` with `puns::num::NonZero<O>` as `NonZero`, whose
`Scalar` says the byte order of `O`: packing gives alignment 1 and keeps the niche) and a
user's offset fix one for every target. `puns` reads the offset of a `Near` as the layout of
`O::NonZero` says, and a length or a capacity as the layout of `O` says, so the layout is the
byte order: there is no other statement of it to keep in step. The image of a type with one
offset loads as the type with another of the same width and byte order (`view`), which finds the
same pointees only because both read the same integer from the same bytes: hence the first item.
The contract (the trait's `# Safety`, keep both the same):

- two's complement: the bytes of every `O` are a signed integer, `size_of::<O>()` bytes, which
  the layout of `O` is, and `to_isize` is that integer converted as `as` converts (truncated if
  wider than `isize`); so every bit pattern is a valid `O`, which has no padding;
- round trip: `from_isize(n)` is the `O` whose integer is `n`, for every `n: isize` with
  `|n| <= LIMIT`; so `from_isize(0)` is all zero bytes, and the only valid offset whose integer
  is 0: zeroed memory reads as 0 (null, an empty list), and a `None` is never read as a `Near`;
- `O::NonZero` is `O` without zero: same size and alignment, valid for every pattern but zero,
  its layout the integer of `O` without zero (the same byte order and sign), and
  `Option<O::NonZero>` of `O`'s size with `None` zero;
- `from_isize` and `to_isize` depend only on their argument, never panic (a panic between
  allocating and linking would leave a zero `Near`, where [a panic leaves a valid
  value](#a-panic-leaves-a-valid-value)), and do nothing else. `from_isize` is only called within
  `LIMIT`.

0.7 asked less of `to_isize` (a round trip within `LIMIT`, anything elsewhere): an offset whose
`to_isize` read past `LIMIT` as something else was one. It no longer is, since an image
written with one offset loads with another. `contract` (`tests/width.rs`) checks the items on values
for every offset of the tests, on every Miri target.

**Native and fixed byte orders.** The default offset is `i32`, native-endian, like `i16`, `i64`
and the numbers of Rust: a region of them is the bytes of the machine that wrote it, and loads as
the same value only on a machine of the same byte order. Bytes that cross machines (files, the
network) use the offsets and the numbers of `puns::num`, of a fixed byte order; the docs of `Offset`
say so. They read with the same instructions where the order is the machine's (`eval` of a tree: 25
instructions with `i32` and with `i32le` on x86-64) and with a byte swap elsewhere; they are aligned
to 1, so the layout of a type that holds them may be tighter (`Expr::Add`'s pointers at 1 and 5, not
4 and 8). The default stays native: a fixed order is a choice of the type, made where its bytes
leave the machine.

**Valid offsets.** A region holds only the `O`s that `from_isize` makes: `o` is valid when
`from_isize(o.to_isize())` has the very bytes of `o` (and `|o.to_isize()| <= LIMIT`). By the
contract, that is the two's complement integer of the width and the byte order of the offset,
which `puns` reads as the layout of the offset says, as an integer of any width: a distance that
leads out of the bytes, or a length that does not fit in them, is refused, and no distance or
length past `LIMIT` is in bounds (the bytes are at most the limit of the root, at most the `LIMIT`
of every pointer, `fits_behind`). So an integer that does not fit `isize` (an `i64` of 2^32 + 8
on a 32-bit target), which `to_isize` truncates, is invalid: in 0.7.1 it was read as the
truncated value (2^32 + 8 as 8); so is one past `LIMIT`.
Truncation cannot be reached otherwise: a dereference, an edit and a copy read only offsets the
region wrote (`from_isize` of a distance or a length within `LIMIT`) or that a loader checked;
the unchecked loaders ask for bytes that the checker would accept.

`near::offset::<O>()`, a `const` block, checks the layout half at compile time (2, 4 or 8 bytes, so
at most `ALIGN`; `NonZero` and `Option<NonZero>` of that size, `NonZero` of that alignment; `LIMIT`
a multiple of 8 that the integers of that size reach). Every function that reads or writes the bytes
of an `O` calls it: `fits_behind`, `aim`, `read_len`, `Sink::link`, `Sink::write_len`, `moved`, the
`None` of `Option<Near>`, and the loaders, through the `store` of the type they load
(`bytes::check`), which reaches `fits_behind` for every pointer of the type, at every depth. `LIMIT`
defaults to `2^(8 * size - 1) - 8`, the largest multiple of 8 of a signed integer of that size
(`iN::MAX & !7` for the three integers).

## Pointers and `puns`

`Near<T, O>` derives `puns::Pun` (`near.rs`): a `repr(transparent)` struct of its offset, an
`InPlace<O::NonZero>` (so zero is not a `Near`, and `puns` makes no `Near`), with a named eager
aim, `#[pun(pointer(pointee: <T as Pointee<O>>::Pointee))]`: the pointee starts
at the address of the pointer plus the offset, read as the layout of `O::NonZero` says.
`aim::Pointee<O>` maps the `T` of the three pointers to their pointees, `puns::Pointee` types:

| Pointer | Pointee | Points at |
|---|---|---|
| `Near<T, O>` | `T` | the `T` |
| `Near<[T], O>` | `puns::Thin<[T], ListLen<O>>`: the capacity, the length, the elements | the length |
| `Near<str, O>` | `puns::Thin<str, O>`: the length, the UTF-8 bytes | the length |

A `Thin<T, M>` stores the metadata of a pointer to `T` before it: for a list or a text, an `M`
stored right before the elements (its last integer is the length, read as its layout says; a
negative one is refused), the pointer aimed at the length, and the elements aligned to their
alignment and to the size of the length; nothing for a sized `T`. That is the format of 0.8 (see
[Layout](#layout)), byte for byte. `ListLen<O>` is a `#[repr(C)]` struct of the capacity and the
length, whose rule `len <= cap` an image keeps, with a capacity within `LIMIT` of 0, and whose
length is within `LIMIT` of 0 (`#[pun(valid(..))]`), so that a check refuses a length past it where
the length is. An image may hold spare room, as a region does; a region does not trust the capacity
of a list of a loaded image (see [Bytes](#bytes)). `aim::Pointee<O>` exists because the format puts
a capacity before the length of a list and none before the length of a text: a `Thin<T, M>` of every
`T` with one `M` cannot say both. The `Pun` of a `Near` does not evaluate `fits_behind`, which a
read of `puns` does not need: the loaders instantiate `Flat::store`, a function pointer to it (see
[Bytes](#bytes)), as every other way into a region does. A constant of `Flat` cannot hold the
assertion: the types that a recursive type reaches lead back to it, a cycle of constants that Rust
refuses (E0391).

`puns` reads the pointee: the aim is named, so the derive writes `Near::pointee`, safe, which
makes the `&T`, the `&[T]` or the `&str`, and `Near::AIMS.pointee`, with which `Near::pointee_mut`,
`unsafe`, calls `puns::aim_mut` (the derive of `puns` writes no method that writes a pointee: it
would be `unsafe`, and call a function that a crate path names). `Deref` calls
`pointee` with no `unsafe` block: a `&Near` comes from a check of `puns` or from the region, whose
`Deref` takes the obligation that `puns::InPlace` states for unsafe code that gives a reference to
a value that holds one (a region holds each pointee at its offset, and the reference has the
provenance of the buffer under Tree Borrows). The pinned view (`as_pin_mut`, `iter_pin_mut`)
calls `pointee_mut`, one `unsafe` block each, whose `// SAFETY:` is the contract of "Reading a
pointee" in `aim.rs` (a `Near` owns its pointee alone).
`Deref` requires only what the read needs, `T: Pun`; `#[flat]` bounds every type parameter of the
type by `Flat`, a `Pun` type, so a generic type that derives `Debug` or `PartialEq` over a `Near<T>`
reads it (`Pair`, `Lst`, `Tree` in `tests/common/integration.rs`, `Boxed` in `tests/layouts.rs`).

`Option<Near<..>>` is the `Option` of the pointer, which `puns` lays out as the `Option` of its
`NonZero`: of a native offset, the niche that `core` documents; of an offset of `puns::num`, the
one of the `NonZero<iN>` that the `Scalar` of `puns::num::NonZero` says its bytes are
(`Spec::stored_as`), which `puns` assumes and checks when compiling, without its `unstable`
feature.

What `puns` does with a value that holds a pointer:

- It reads it as plain data: a pointer is initialized bytes (`as_bytes`, `head_ref`, a pun to a
  type without pointers: `pointers_are_read_as_bytes`, `tests/layouts.rs`).
- It checks it with its pointee, and the pointees of the pointee, in the bytes that it checks:
  `from_bytes`, `from_head`, `from_tail` make a reference to a value that holds a pointer only
  once every pointee is a valid value within the bytes, aligned for it, so a `&Near` from `puns`
  is one whose pointee `Deref` may read
  (`puns_reads_pointers_from_bytes_once_it_checked_their_pointees`, `tests/layouts.rs`). Those
  follow pointers without recursion with the depth of the data, and keep the pointees that wait
  for their check in the frame of the check, which bounds them (`puns::AIM_PARTS`): past it,
  they stop with `puns::Error::Limit`, valid bytes too (see [Bytes](#bytes)).
- It requires the pointees in the order of a copy, each after everything before it, with gaps
  allowed: so no pointee is shared, overlaps another value, or is reached by a cycle, and the
  bytes form [a tree](#the-pointees-form-a-tree), which the edits of a region rely on. The reads of
  `puns` give `&T` only, never a region or a handle.
- It makes no value that holds one (`pun`, `try_pun`, `zeroed` do not compile; a `Near` is not
  `Copy` either), and no `&mut` to or from one (`pun_mut`, `from_bytes_mut`:
  `tests/compile-fail/puns_mut_bytes_as_pointer.rs`).

So with `puns` in the build, the [invariants](#invariants) hold: `puns` makes no pointer, is never
handed a `&mut` to a value that holds one, since no safe API gives it, makes no handle and takes
nothing mutably from a region, writes nothing to a region and never reaches its `Bump`, and makes a
`&T` that holds a pointer only when its pointees are valid.

Whether a type holds a pointer is whether its layout holds an eager aim
(`Layout::holds_eager_aims`). `PLAIN` (copied as bytes) is a layout without padding
(`Layout::is_plain`) and without an eager aim.

**The alignment of the elements of a list.** The position of the first element of a list is
aligned to `max(align_of::<T>(), w)` (`List::new`), and so is its address, since the block is
aligned to `ALIGN`, at least that; `T` is never more aligned than `ALIGN` (`fits`). Every way a list
block comes to exist is `List::new` (builders, a push past the capacity, a deep copy, so compaction)
or a loader's check, both at a position aligned to `max(align_of::<T>(), w)`; `insert`, `remove`,
`swap`, `retain`, `truncate` move elements inside a block, and a move of a list (an `Old`, `set`)
re-aims its pointer, not the block; `clone` and loading copy the image to another buffer aligned to
`ALIGN`, at the same positions. `the_elements_of_a_list_are_aligned_as_declared`
(`tests/layouts.rs`, Miri on x86-64, `i686` and `s390x`) builds and edits lists of elements of
alignment 1 every such way, and asserts the positions of their elements.

**Rules.** `#[pun(valid(..))]` on a field and `#[pun(assert(..))]` on a struct (and the other
rules of the derive) are requirements of the type, in `puns`'s terms (its crate docs),
never relied upon for soundness, since safe code can write any value to a field. `nearest` treats
them so: builders, edits (`&mut` to plain data, `set`, the pinned view) and moves do not check
them, so a region can hold a value that breaks a rule of its type, as a struct of safe code can.
Checking at construction would not make them a guarantee: an edit can break one right after,
through a `&mut u8`. Copies and moves do not need them: `store` and `shift` read valid tags and
the fields of the active variant, not rules (`a_value_that_breaks_a_rule_is_copied_and_moved`,
under Miri). The loaders check them (see [Bytes](#bytes)): a value that breaks a rule is saved by
`as_bytes` and refused when loaded (`a_value_that_breaks_a_rule_is_saved_not_loaded`), where the
field is for a rule of a field, where the value is for a rule of the type.

## Runtime checks

Only what cannot be known before:

- **Size.** Growing past the limit (2 GiB with `i32` at the root), or past what the storage
  gives, panics before anything changes (the capacity overflow of `Vec`); it is only looked at
  when `cap`, the zeroed end, is used up. `from_bytes_in` returns `Error::Alloc` instead (and
  `Error::Invalid(puns::Error::Size)` for bytes shorter than a `T` or longer than the limit). The
  growth is `max(end, 2 * cap, 64)` capped at the limit (not `clamp`, which panicked on a limit
  below 64, possible with an `Offset` of the user's).
- **Indices.** `at`, `insert`, `remove`, `swap` panic out of bounds; `try_at` returns `None`.
- **One use of a storage.** A storage and an allocator are code of the user, which may hold a handle
  or an `Old` of the very region that waits for it. While a value of a region is copied into
  another one, the region does not grow, and while it grows, no value of it is copied: both panic
  (`Bump::hold`).
- **Loaded bytes.** The loaders check bytes from outside (see [Bytes](#bytes)). A region built or
  edited in the program is never checked; the `unsafe` unchecked loaders skip the check.

## Invariants

What every function of the crate keeps, and its `unsafe` code relies on.

### Pointers live in a region

`Near` has no constructor and is not `Clone`/`Copy`: one exists only inside a region, and a `&Near`
always has its pointee at the stored offset.

### No `&mut` to a pointer

No safe API yields `&mut T` for a `T` containing a `Near`. Such places are reached through handles,
which are unsized: they cannot be swapped, moved out of or assigned through.

### One chain of handles

A handle borrows its parent handle mutably, the root handle the region. So one handle is usable at a
time, no `&T` into the buffer is live while a handle can allocate, and a `&mut` to plain data from a
handle is unique. This makes growing the buffer during an edit sound.

### The pointees form a tree

Every pointee has exactly one owning pointer. Builders make fresh pointees, `&T` copies deeply, and
the only moves are `Old` (affine, one use) and list operations.

### An edit only appends

Nothing in the buffer is freed, and bytes no longer reachable from the root are never written again;
positions stay valid when the buffer grows. So an `Old` stays intact, with all it points to, for the
whole edit.

### Copies and moves

A deep copy (`write_copy`) never reads the buffer it writes: a `&T` into a region cannot coexist
with a handle of it, and an `Old` of the same region is moved, not copied. A move (`move_elems`)
only writes the destination, and allocates nothing.

### A panic leaves a valid value

A place is unchanged or holds the complete new value: list lengths are written after the element,
`retain` keeps unvisited elements, `set`, `replace` and `update` restore the old value.

### One provenance per edit

`Region::edit` and `new_in` store the address of the region's `Bump`, from the borrow of the region,
in `Bump::me` (`Bump::bind`), where the region is then. A handle is a reference to a zero-sized
place, which has no write permission of its own and no tag shared with the rest of the edit: it
reads `me` through its own reference, then every access of the edit (handles, `Sink`, `Old`) goes
through that pointer, each access a reborrow that ends with the statement, and the bytes of the
storage through `Storage::bytes` of it, so with the write permission of the region's `&mut` also
from the `&self` methods of a handle, and for an array, whose bytes have no provenance but the
region's. So no access invalidates a pointer kept by another part of the edit (Tree Borrows). `me`
is only read during an edit, which borrows the region, so the region does not move while it is used:
a move between two edits, with the bytes of an array storage too, finds `me` written again by the
next. Never keep a `&mut Bump`/`&Bump` across a call that touches the bytes or runs the code of a
storage, so what grows a region takes a pointer to its `Bump`; allocate before taking references
into them.

### An edit stays on one thread

`Place` holds a `PhantomData<(&'e mut (), T, *mut (), S)>` and `Old` a `*mut Bump<S>`: neither is
`Send` or `Sync`. An `Old` reads its region without borrowing a handle (when copied into another
region), so a handle on another thread could grow the buffer under it. References from a handle
(`&T`, `&mut` plain data) and the `Region` are `Send`/`Sync` as usual.

### The bytes in use

`len <= cap <= max` (the limit) and `cap` at most the bytes of the storage, also while unwinding;
`[len, cap)` is zero, and the bytes past `cap` anything; `[0, len)` is initialized while `init`
holds, which a `&mut` that can reach padding clears (see [Bytes](#bytes)).

### Unsafe functions

`pub(crate)` never relaxes a safety precondition: a function that has one is an `unsafe fn`,
whatever its visibility.
## Target assumptions

0.7.1 was released with two bugs that no check could find: "memory is `u64` words, so
8-aligned" (false where a `u64` is aligned to 4 or 2: `fits` let an 8-aligned type in, references
to it were misaligned, and `view` refused a region's own bytes) and `i64::to_isize` truncating on
32-bit targets (an offset of 2^32 + 8 loaded as 8). What let them through:

- **Nothing ran where the assumptions are false.** Miri ran on x86-64 only; `thumbv7em` and
  `msp430` were only built, and a build finds no undefined behavior.
- **An assumption about the target was written as a fact**, in prose, and never asserted.
- **No test used a type that stresses it**: an over-aligned type, an integer wider than `isize`.

The rule since: every assumption about the target that `unsafe` code relies on (the alignment of
a primitive, the width of `usize` and `isize`, the byte order) is a `const` assertion where it
is used or a constant derived from the target, never a literal justified by prose; the code runs
under Miri on a target where the assumption does not hold (`i686-unknown-linux-gnu`: 32 bits, a
`u64` aligned to 4; `s390x-unknown-linux-gnu`: big-endian), with the tests that run on x86-64;
and a new `unsafe` access comes with the test that stresses it. A 16-bit target cannot run under
Miri: assertions carry it. The assumptions, and what holds each:

| Assumption (where) | Held by |
|---|---|
| A region is aligned to 8, on every target, and so is every position that a type needs: `ALIGN = 8` (`flat.rs`; `Region::deref`, `Place::value`/`reach`, `relocate`, `set`'s `Restore`, `insert`, `swap`, `retain`, `Old::emit`, the `deref_mut` of a list, `Near::deref`/`list`/`as_pin_mut`/`iter_pin_mut`, `view_unchecked`) | the contract of `Storage`: `Buf` allocates with `Layout` of alignment `ALIGN` (`storage::layout`), an array or a slice is of `MaybeUninit<Word>`, and `Word` is aligned to `ALIGN` (a `const` assertion in `storage.rs`); `fits` refuses a type more aligned (`aligned`, unit test on each Miri target; trybuild for 16); `a_region_is_aligned_to_8` with a type aligned to 8, in every storage of the tests, Miri on `i686` |
| An offset is 2, 4 or 8 bytes, so its block needs at most `ALIGN` (`List::new`, `list`) | `near::offset` (`const`) |
| The integer of an offset fits `isize` (`aim`, `read_len`, and the address that `Near::pointee` computes) | Valid offsets: the loaders refuse an `O` that leads out of the bytes or counts past them, so past `LIMIT`, for every `Offset`; `integers_wider_than_isize_are_invalid` (Miri on `i686`), `offsets_that_from_isize_does_not_make_are_invalid` (every target); 16 bits: the same code, not run |
| A region is at most `isize::MAX` bytes, so a distance fits `isize` (`distance`, `wrapping_offset`) | `limit` caps at `isize::MAX & !7`, from `isize::MAX` of the target |
| `usize` is at least 16 bits (`limit`, positions) | Rust supports no narrower `usize`; built for `msp430` (and `puns`, whose assumptions of `usize` are in its crate docs) |
| The bytes of an offset are a two's complement integer in the byte order of its layout, which `to_isize` reads (`puns` reads it so) | the contract of `Offset` (`unsafe`); the layouts of `i16`, `i32`, `i64`, from the target; `contract` (`tests/width.rs`) for every offset of the tests, Miri on `i686` and `s390x` |
| The first element of a list is at a position that is a multiple of `max(align_of::<T>(), w)` (the slice that `Near::pointee` makes, aligned for `T`) | `List::new`, and the alignment of the aim of a `Thin`, which `puns` checks at load; `tests/layouts.rs` under Miri on `i686` |
| An image written with the offsets and the numbers of a fixed byte order is the same on every machine (`examples/ir.rs`, `ir.image`) | `tests/ir.rs` under Miri on `s390x` compares it byte for byte |
| The byte order of `i16`, `i32`, `i64` and of stored numbers is the target's (`plain!`'s `from_ne_bytes`, the images) | no `unsafe` code depends on it; Miri on `s390x` runs the tests of the library, of offsets and of every storage big-endian; the tests write expected bytes with `to_ne_bytes` |

## Handles

```rust
#[repr(transparent)]
pub struct Place<'e, T, S>(PhantomData<(&'e mut (), T, *mut (), S)>, [()]);
// &'a mut Place<'e, T, S> == (*mut Bump<S>, position)
```

A handle is `&'a mut` to a `Place`, which is unsized, or to the `#[repr(transparent)]` wrapper of
one that `#[flat]` generates, whose methods are the fields of the type: its address is the region's
`Bump` (which cannot move while the region is borrowed), its slice length the position of the place.
It holds no address into the buffer, so it survives reallocation; real references (`&T` from
`Deref`, `&mut` plain data) borrow the handle and so end before the next allocation ([one chain of
handles](#one-chain-of-handles)). `Flat::edit(buf, at)` (hidden) builds a place's handle; for
`Near<T>` it reads the offset and returns the pointee's. Every handle implements `Handle<'e,
Value>`, the bound of `Flat::Edit`: its one required method, `place` (hidden), gives the `Place`,
whose `set`, `replace` and `update` the trait calls.

Getters (field methods, `at`, `try_at`, `push` and `insert` of a list, `as_mut` and `insert` of an
optional pointer, the variants of `XMut`, `Region::edit`) give `T::Ref<'a, 'e, S>`, through the
hidden `Flat::reference`: `&'a mut Edit<'e, T, S>`, but for plain data a `Plain<'a, 'e, T, S>`, the
handle by value, whose `Deref`/`DerefMut` are the value, so that one star reaches it as with a
`&mut` (`*e.count() += 1`, `*list.at(0) = 5`; a field `bump` is `inc byte [..]`, as with `&mut u8`).
Bound by a pattern, it is mutable as a value is (`Some(mut n) => *n += 1`). A `#[flat]` type that is
`Copy` keeps `&mut` to its generated handle, so two stars reach its value (`**e.term() = ..`): the
macro cannot know that a type is `Copy` (an impl can be written apart from its derive), and a
by-value `Ref` derefs to one target, the value, which would hide the handle's field methods and
`as_mut`.

Lifetimes: `'e` is the edit, the borrow taken by
`Region::edit(&'e mut self) -> T::Ref<'e, 'e>`, the same for every handle of it; `'a`
borrows the parent handle. Both are elided when a
handle is only passed down (`fn pass(e: &mut Edit<Expr>)`); a function returning a handle or an
`Old` names them:

```rust
fn first<'a, 'e>(e: &'a mut Edit<'e, Block>) -> &'a mut Edit<'e, Inst> { e.insts().at(0) }
fn count<'a, 'e>(e: &'a mut Edit<'e, Block>) -> Plain<'a, 'e, u32> { e.count() }
fn pop<'e>(list: &mut Edit<'e, Near<[Inst]>>) -> Old<'e, Inst> { list.remove(0) }
```

Every handle has `set`, `replace`, `update` and `pin` (a `Plain` after its `edit`), and derefs to
its value (`[T]` and `str` for a list and a string), mutably for data without pointers (`T: Copy`).
Beside them:

- plain `T` (numbers, `bool`, `char`, `NonZero`, `puns::num`, arrays of them): `Place<'e, T>`,
  given as `Plain`;
- `#[flat]` struct: generated; a method per field;
- `#[flat]` enum: generated; `as_mut`, if a variant has fields;
- `Near<[T]>`: `Place<'e, Near<[T]>>`; the operations of a list (see [Lists](#lists));
- `Option<Near<T>>`: `Place<'e, Option<Near<T>>>`; `as_mut() -> Option<T::Ref<'_, 'e, S>>`,
  `insert(x) -> T::Ref<'_, 'e, S>`, `take() -> Option<Old<'e, T, S>>`;
- `Near<str>`: `Place<'e, Near<str>>`.

Every handle, `Old` and generated type with a handle (`XMut`) takes the storage `S` of its region,
so its code is made for that storage, as `Vec<T, A>` is for its allocator; `Edit`, `Old`, `Place`
and `Plain` default it to `Buf<Global>` with `alloc`.

## Generated code

On the type itself, `#[flat]` adds `::nearest::Flat` to the bounds of each type parameter, and
puts `#[derive(::nearest::puns::Pun)]` and `#[pun(crate = ::nearest::puns, bound(T: Pun))]` (without
`bound` for a type without type parameters, which `puns` refuses on an enum without fields) first
(so that the user's `#[pun(..)]` attributes, which it leaves as they are, come after the derive that
reads them). This is the derive of `puns`, not code of this crate's: the layout of the type is what
`puns` finds (`#[repr(C)]` for a struct, `#[repr(u8)]` for an enum, as `#[flat]` makes them), and
every field type must be `Pun` (every `Flat` type is). The bounds of `Pun` are those of the type,
and none that the derive would find from the fields: through pointers, the bounds of types that hold
each other would go round in a circle (a user's `#[pun(bound(..))]` adds to them). `bound(T: Pun)`
names `Pun` for each type parameter `T`, though `Flat` implies it, since the derive reads the text
of a bound: without it the type has no identity in `puns`, which then checks the pointees of a type
that points at itself nested in each other, and refuses valid bytes a few levels deep. The bound is
on the type, not only on the impls of `#[flat]`, so that the impls that the derives of `core` write
(`Debug`, which reads the pointees) have it, and the user does not write it: written twice, clippy
reports it. A derive rather than an implementation written by `#[flat]`: the items of `Pun` are
`puns`'s own, which it may change, and the derive is how it writes them for a struct or an enum.
Consequences for a user: a type that derives `Pun` itself conflicts, and the field types of a `pub`
type must be as visible as it is (the derive names them in public associated types). Deriving `Pun`
exposes no more than `#[flat]` did: a loader already made any value whose fields are valid from
bytes.

For a type `X`, `#[flat]` emits, inside `const _: () = { .. }`, the `Flat` impl (`Edit<'e, S>`,
`REACH` (the least of the fields', left at the default without fields), `edit`, calling `fits`, and
`store` and `shift`: see [Mechanics](#internals)), the constructors, the handle `__NearestEdit<'e,
.., S>`, for the storage `S` of the region (`set`, `replace`, `update`, `pin`, `Handle`, a method
per struct field returning the field's `Ref`, `as_mut` for enums, `Deref`, `DerefMut` under `for<'a>
X: Copy`), a builder struct per variant with fields, and for a type with fields `X::project`; next
to `X`, with its visibility, for a type with fields `XPin<'a>`, for a struct with fields
`XInit<..>`, and for an enum with fields `XMut<'a, 'e, S>` (an item of the user's with one of those
names is a duplicate definition).

- Constructors: `X::new(fields..)` for a struct; one function per variant with fields, in snake
  case. They return `impl Emit<X>` (see [Building](#building)): `new` an `XInit` of its parameters,
  and the constructor of a variant `V` a `__NearestBuildV<..>` of them, a tuple struct with a type
  parameter per field and the same `Emit<X>` as `XInit`, which writes the tag first. Its `Emit` is
  `#[diagnostic::do_not_recommend]`, since a user cannot name it. A closure cannot be generic over
  the storage that `Emit::emit` is, so builders are structs.
- `XInit<__F0, ..>`: for a struct with fields, a struct (tuple-like for a tuple struct) with the
  fields of `X`, each of a type parameter bounded as the parameter of `new` is (a builder of the
  field, of the pointee of a pointer, `impl Into` with `#[flat(into)]`), all with the visibility of
  `X`, as `new` takes every field. It is `Emit<X>`, writing each field at its offset as `new`
  does: the same machine code (an `XInit` and `X::new` of the same fields compile to identical
  functions), and the same bytes (`init_structs_name_the_fields`). The names are the point: a
  struct of seven fields (`Function` of `examples/ir.rs`) reads as a literal.
- Field methods are named after the field (`_0`, `_1`, .. for tuple fields), have its visibility and
  return the `Ref` of the field. Names the code uses itself get a trailing underscore: fields `set`,
  `replace`, `pin`, `update`; the constructor of a variant `Project` is `project_`.
- `#[flat(rename = "name")]` on a variant with fields names its constructor: not `project` and
  not another constructor's name; two variants whose constructors collide are an error until one
  is renamed. A unit variant, a field or the type take no `rename`.
- `#[flat(into)]` on a field of plain data makes its parameter `impl Into<FieldType>`, converted
  when written; rejected on a field written `Near<..>` or `Option<Near<..>>`.
- The macro reads a struct as an enum of one variant that has no tag, so that the same code writes
  the builders, the pinned view, the copies and the moves of both. `#[flat]` reads and strips every
  `#[flat(..)]` on the type, variants and fields (`take_args`); unknown, repeated or misplaced
  arguments are errors.
- `XMut<'a, 'e, S>` has the variants of `X`, all tuple-like: a unit stays a unit; one field holds
  `Field::Ref<'a, 'e, S>` (a `Plain` for plain data); several fields hold one `&'a mut` payload
  handle with a method per field, returning its `Ref` ([two handles cannot be live at
  once](#one-chain-of-handles)). The payload handle is a `Place` of a type that is not `Flat`, named
  through `__private::Variant<I>`, so it has no `set` or `replace`: the variant cannot change under
  it. An enum with only unit variants gets no `as_mut`.
- The attribute sees a type as it is written, and a `cfg` or an attribute below it may change the
  type afterwards. So what `unsafe` code needs of it comes from the type as compiled: the offsets
  (`offset_of!`, `variant_offset`), the tags (`numbered`, or without fields a cast of the variant),
  the types of the fields.
- The type of each field is written once for `unsafe` code, in an `impl Field<I, K> for X` beside
  `X`, where a name, `Self` or a macro in it means what it means in `X`; the code that reads, moves
  or edits a field names it by that impl. Written again inside the generated code, it could be
  another type (`a_field_is_moved_as_the_type_that_it_has`). A closure per variant, which nothing
  calls, makes the value from fields of these types: it compiles only if they are the types of the
  compiled fields. Another one borrows each field of a struct, which a union refuses outside
  `unsafe`: so they stand in a safe function, since the body of an `unsafe fn`, with the closures in
  it, is inside. The signatures write the type again, and the compiler compares it with what the
  code gives. `project` pins each field before it builds `XPin`, so that none goes through a
  `DerefMut`. What an attribute can change is tested with `test-macros`, whose attribute puts any
  item in place of the type (`tests/compile-fail/flat_becomes_*.rs`).
- Generated code calls each method by its path, never on a value: a trait of the user, in scope
  there, can give every type a `&self` method of that name, which such a call takes before the `&mut
  self` one of the handle. It names no associated type through `Self`, such as `Self::Edit`: a
  variant can have that name.
- Generic type parameters must be `Flat` (an `O: Offset` is). Rejected: lifetime parameters,
  unions, `cfg` on a field or a variant, `repr(packed)`, enum `repr`s other than `u8`, explicit
  discriminants, empty enums, more than 256 variants, and `#[pin_v2]`.

## Moving values

```rust
pub fn set(&mut self, value: impl Emit<T>)                    // `*place = value`
pub fn replace(&mut self, value: impl Emit<T>) -> Old<'e, T, S> // `mem::replace(place, value)`
pub fn update<'a, E: Emit<T>>(&'a mut self, f: impl FnOnce(Old<'a, T>) -> E)
```

An optional pointer also has `take`, which returns the pointee instead of the pointer (`replace`
returns the old `Option<Near<T>>`). `replace` and `update` share `Place::swap_in`.

- `set` keeps the old bytes of the place on the stack while the new value is written and puts them
  back if that unwinds ([a panic leaves a valid value](#a-panic-leaves-a-valid-value)). They are
  copied as bytes, into a place that does not move: a `MaybeUninit<T>` that moves loses the padding
  of `T`. It allocates nothing for the old value.
- `replace` moves the old value to `size_of::<T>()` fresh bytes (`detach`: pointers re-aimed,
  pointees stay), writes the new value (a guard moves the old one back on unwind), and returns
  an `Old` designating the moved value.
- `Old<'e, T, S>` comes from `replace`, `update`, `remove` of a list, `take` of an option. It is
  `Emit<T>`: written into its own region (same `me`) it moves (`size_of::<T>()` bytes, pointers
  re-aimed, whatever it points to); into another region, or `Region::new`, it is deep-copied;
  dropped, it is garbage until compaction. Not `Copy`/`Clone`: used at most once, so [the pointees
  form a tree](#the-pointees-form-a-tree). It holds `(me, position)`, so it survives growth. Its
  lifetime `'e` keeps the region mutably borrowed: the region cannot be read, replaced, dropped or
  edited by a second `Region::edit` meanwhile, and an `Old` never reaches a later edit. It cannot be
  read: a reference would not survive the next allocation, and nothing ties an `Old` to the handle
  that allocates; read through the handle before moving.
- `update` moves the old value aside, calls `f` and writes its result (`e.update(Expr::neg)`);
  if `f` or the writing unwinds, the old value moves back. Its `Old` lives for `'a`, the borrow
  of the handle, not `'e`: an `Old` that leaves the closure keeps every handle of the region
  borrowed, so it can never be written into its region after the old value moved back; into
  another region it is a copy.

Every rearrangement is then a sequence of statements: wrap (`update`, or `replace` with a
placeholder then `set` the wrapper), hoist (`replace` the child, `set` the parent), swap,
rotate, and moving elements or lists between distant places.

## Lists

`push` and `insert` return the new element's handle. `push` writes into spare capacity, then
bumps the length; a full list moves to a new block of twice the capacity (at least 4) and its
pointer is re-aimed. `insert`, `remove`, `swap`, `retain` move elements inside the block (each
move re-aims pointers; plain elements are moved with `memmove`). `remove` first moves the element
to fresh bytes and returns it as an `Old`. `truncate` only writes the length. `at(i)` panics out
of bounds, `try_at(i)` returns `None`. `retain` keeps the unvisited elements if its closure
panics.

## Building

`Emit<T>` is implemented for:

- any `T`: `T` by value, `&T` (deep copy), `Old<'_, T>` (move; for a list or string place, `T`
  is `Near<[U]>` or `Near<str>`);
- `Near<T>` and `Option<Near<T>>`: `Near::new(e)`;
- `Near<[T]>`: `[E; N]`, tuples up to 12 and `()`, `&[T]`, `Near::from_iter(iter)`;
- `Near<str>`: `&str`;
- `#[flat]` types: the generated constructors, and `XInit { .. }` for a struct.

Constructors are lazy: nothing is written until the builder reaches a region. Types without
pointers can also be built with a plain literal. Pointers are transparent: a constructor takes for a
field what the handle of the field writes, `Flat::Value`. For a `Near<X>`, whose handle is the
`X`'s, that is a builder of `X`, and `Flat::wrap` allocates the pointee
(`Expr::add(Expr::Lit(1), Expr::neg(Expr::Lit(2)))`); for a list or a string, a builder of the
pointer itself, since its handle is the list's. An `Option<Near<X>>` takes `None` or
`Near::new(x)`. Builders are generic over the width, which the place gives.

The type of the field decides, so it may be written with an alias. The macro reads one thing from
the text: a field written `T`, `Near<T>` or `Near<T, O>`, with `T` a type parameter, takes an
`impl Emit<T>`, since the argument infers `T` only where the parameter names it. Rust does not find
`T` from `<Near<T> as Flat>::Value` (E0283), so behind an alias, such as a field `Ptr<T>`, the call
names the type: `X::<u64>::new(5)`. The parameter is then a builder of `T::Value`, so code generic
over `T` bounds it by `Flat<Value = T>`.

A list built from an iterator reserves its size hint's lower bound; if the iterator yields
another count, the list keeps its real capacity (or grows) and the region holds it as it is.

## The pinned view

[One handle](#one-chain-of-handles) is usable at a time. Where an edit only reads, writes plain data
or assigns values without pointers, several places are borrowed together through `Pin`:

- `pin(&mut self) -> Pin<&mut X>` (`Place::pin`, on every `Edit`) borrows the handle, so nothing
  grows the buffer while a pin, which holds an address, lives. Nothing is pushed, built or moved
  through a pin.
- `X::project(self: Pin<&mut X>) -> XPin<'_>`: a struct with the fields of `X`, or an enum with
  its variants, each field `Pin<&'a mut Field>`. `Near::as_pin_mut` pins a pointee,
  `Near::<[T]>::iter_pin_mut` the elements; `core` has
  `Option::as_pin_mut`.
- `Near` holds a `PhantomPinned`. A stored type is `Unpin` exactly when its fields are: the macro
  emits `impl Unpin for X where __NearestFields<'a, ..>: Unpin` (all field types), so a hand-written
  impl conflicts. A `Pin<&mut T>` thus gives `&mut T` only for data without pointers: there is [no
  `&mut` to a pointer](#no-mut-to-a-pointer). A `Region` is `Unpin` as its storage is (nothing
  pinned outlives a borrow of it).
- `#[flat]` rejects a `#[pin_v2]` it sees, since the type gets that impl, which a `#[pin_v2]`
  type cannot have; a `#[pin_v2]` added by another macro after `#[flat]` meets the impl, and the
  compiler rejects the two, so soundness does not depend on the macro seeing it. Patterns that
  project a pinned value (`pin_ergonomics`, nightly) wait for that feature to be stable: until
  then `project` does what they would. 0.7 had a feature `nightly` for them, which took
  `specialization` to check by hand what the compiler does for a `#[pin_v2]` type; 0.8 has none.
- `Pin::set` assigns a value held by value, which has no pointer, since [pointers live in a
  region](#pointers-live-in-a-region): the place then holds a complete value, and what it pointed to
  is garbage, as after `set`.

## Storage

`Region<T, S: Storage>` keeps its bytes in its storage. `Storage` is the least that a region asks
of memory: `bytes(this)`, which only reads `*this` (`Deref` passes a pointer from `&self`), the
bytes (a `NonNull<[u8]>`) aligned to `ALIGN` (8) if there are any, of any content, valid for
writes if `this` allows writes, the storage value's alone, and kept, every byte, while it lives,
grows or moves; and `grow(len)`, which may add bytes and keeps the content of those there were, also
when it unwinds. It returns nothing: the region reads from `bytes` how many there are
(`Bump::have`), so it trusts no other answer. `grow` is safe, so `Buf::grow` refuses a length that
no `Layout` has, and does nothing for one that it holds (`a_storage_grows_only_to_more_bytes`,
Miri). Its default is a storage that does not grow. `bytes` takes a raw pointer, not a reference, so
that a storage that holds its bytes inline gives them with the provenance of the region's `&mut`,
through `me`: from a `&self`, they would be read-only. The contract is the trait's `# Safety`.
A clone of a storage has bytes of its own, of any content: `Region::clone` copies the bytes in use
there. So a `Buf`, which does not know how many of its bytes are in use, clones to one with no
block.

- `Buf<A: Allocator>`: a block of `A` (`core::alloc::Allocator`, stable since 1.100), of the layout
  `layout(size)`, aligned to `ALIGN`; `allocate` for the first, `grow` after, which may move it;
  used up to the size asked, the layout given back on drop. `Buf<Global>` is the default (`alloc`);
  `new` is `new_in(value, Buf::new(Global))`, `from_bytes` is `from_bytes_in(bytes,
  Buf::new(Global))`.
- `[MaybeUninit<Word>; N]`: the bytes are in the region, and move with it;
  `&mut [MaybeUninit<Word>]`: the bytes of a buffer of the caller's, with no heap. `MaybeUninit`
  holds any bytes, and `Word` aligns them. Only `Word`: a move or a copy of a `MaybeUninit<U>`
  keeps the bytes of `U` that are not padding, and only those, so an element with padding would
  lose bytes of the region when it moves or is cloned; `Word` has none
  (`tests/compile-fail/storage_of_a_padded_element.rs`). They do not grow. Each length of an
  array is a type, for which the code of a region is compiled again; a slice is one type.

The region zeroes the bytes of its storage itself, as it uses them, so a storage may hold
anything, initialized or not, and needs no length of its own: `cap`, a fact of the region, is the
zeroed end. Zeroing costs the bytes used, never the size of the storage: a large slice is not
zeroed when a region takes it, `reserve` writes nothing, and loading copies the image and zeroes
nothing. A storage that holds the bytes a growth needs is not asked for more (`Bump::have`), so
a region does not move its bytes within what `reserve` made room for
(`reserve_keeps_the_bytes_where_they_are`, Miri).

The region holds a `Bump<S>` (`flat.rs`), its facts without the type of its root: `me` ([one
provenance per edit](#one-provenance-per-edit)), `len`, `cap` (`[len, cap)` zero), `max` (the limit,
given at creation: `limit::<T>()`, or the source's for `clone`), `loaded` (the end of the loaded
image), `init`, `busy` (see [Runtime checks](#runtime-checks)), and the storage, in this order
(`repr(C)`): so a region that a storage holds has its `Bump` at another address, by which an `Old`
knows its region. Handles reach the `Bump`, and the bytes through `S::bytes`. `Bump` is
`Send`/`Sync` as its storage is, by an explicit impl; a region is `Send`, `Sync`, `Unpin` as its
storage is (`Buf<Global>` is all three). `me` is a `*const Bump<S>`, so a region is covariant in its
storage, as it was in its allocator, which it held by value: a region over a `&'a mut [..]` passes
for one over a shorter borrow (`tests/compile-pass/baseline.rs`). A handle is behind a `&mut` and an
`Old` holds a `*mut Bump<S>`: both are invariant in it.

- Allocating below `cap` is the hot path and calls nothing. Past it, the cold `Bump::extend`
  zeroes the next part, doubling (`max(end, 2 * cap, 64)`, at most `max` and the bytes of the
  storage), asking the storage for that many first, or for `end` if it does not give them
  (`Bump::grow`).
- Reads through `&self` (`Deref`, `as_bytes`, `clone`) take the bytes from the storage where the
  region is then, so a storage whose bytes move with the region is read where they are.
- A region cannot move while a handle, an `Old` or a reference into it lives: all borrow it.
- `Clone` clones the storage (`S: Clone`), asks it for as many bytes as the region used up (`cap`),
  and copies those in use. So a `Buf` asks for one block, with the room that the region had for its
  next edits but not the room of `reserve`, and an edit zeroes it when it uses it. An array is
  copied twice, since its clone holds its bytes. `Region::new_in(&*r, storage)` is a copy of what is
  reachable only.

Soundness for any storage keeping its contract: the region reads only below `len`, and every
byte there was written by it (a value, or the zeros of `Bump::extend`) and kept since, so it is
initialized but for the padding that an assignment through a `&mut` wrote (`init`); the bytes
are the region's alone while it holds the storage; a growth that the storage refuses leaves the
bytes as they were, and panics. The bytes are aligned to `ALIGN`, and no stored type is more
aligned (`fits`), so every typed access at a position aligned for its type is at an address
aligned for it; no more than the limit is used, so every offset fits.

A storage that does not give the bytes panics where the heap would grow: `new_in`,
`from_bytes_unchecked_in`, `clone` (a `Buf`), `reserve`, edits. `from_bytes_in` loads bytes from
outside and returns an error: it asks the storage for the bytes (`Bump::copy_of`), copies, and
checks the copy.

## Bytes

The compact image of a value is what a deep copy writes: the root at 0, then every pointee in the
order the copy reaches it (depth first, fields in declaration order, list elements in order),
each at the next position aligned for it; lists have `cap == len`; nothing follows the last
pointee. Builders write the same image, but for a list built from an iterator whose size hint was
wrong, which keeps spare room, or moved as it grew.

```rust
pub fn as_bytes(&self) -> Option<&[u8]>                                          // Region
pub fn from_bytes_in(bytes: &[u8], storage: S) -> Result<Region<T, S>, Error>
pub unsafe fn from_bytes_unchecked_in(bytes: &[u8], storage: S) -> Region<T, S> // may panic
pub const fn view<T: Flat>(bytes: &[u8]) -> Result<&T, Error>                     // crate root
pub const unsafe fn view_unchecked<T: Flat>(bytes: &[u8]) -> &T
```

- `as_bytes` borrows the bytes in use: the value, what it reaches, and what edits left behind.
  It never allocates. It is `None` once `init` is cleared: an assignment through a `&mut T`
  writes the padding of `T` as uninitialized bytes, so handing out a `&mut` that reaches a type
  that is not `PLAIN` clears it (`Place::handed`): the `DerefMut` of every handle, and the pinned
  view (`Place::pin`). The region's own writers write initialized bytes only and keep the bytes of
  padding. Edits may leave pointees out of the order of a copy (a value set after the pointees of
  later fields, a list that moved after its later siblings), and so may a list built from an
  iterator that yields more than its size hint (it moves after the pointees of its first elements as
  it grows), so the bytes of a region may not load as a region: before saving, `view` tells, and
  `Region::new(&*r)` is the copy that does, in the order of a copy, with only what is reachable.
- `view` is `puns::from_head` (`const`, no memory): the slice aligned for `T`, every value and
  pointee valid, the pointees in the order of a copy, bytes that no pointer reaches allowed. A
  `&T` needs nothing else, since `Near` resolves relative to itself. It is a function, not a
  method: it makes no region and has no storage.
- `from_bytes_in` copies the bytes (any alignment) into `storage`, then checks the
  copy as `view` does, so the region holds the image as it is, and edits append after it. Bytes
  shorter than a `T` or longer than the limit are `Invalid(Size)` before anything is allocated; a
  storage that does not give the bytes is `Error::Alloc`, not a panic.
- The capacity of a list whose block is in the loaded image is not trusted (`List::read`, from
  `Bump::loaded`): the check claims the elements in use only, so the room after them may hold other
  values. Such a list is full, and its first push moves it. The room of a list after the image
  was made by the region.
- The unchecked forms are `unsafe`: `from_bytes_in` (or `view`) would accept the bytes, in this
  build, which makes them a tree. Bytes that one of them accepted are such bytes in every build
  with the same layout of `T`; the bytes of `as_bytes` may not be. Loading is then one `memcpy`,
  and viewing reads nothing. `from_bytes_unchecked_in` panics if the storage does not give the
  bytes.
- `Error` (exhaustive): `Invalid(puns::Error)`, what `puns` found (`Size` also for bytes shorter
  than a `T` or longer than the limit of `T`); `Alloc`.

Checking is `puns::from_head::<T>`, after `fits::<T>()` and a function pointer to `Flat::store`
of `T`, so that a load refuses at compile time, at every depth, the types that a build refuses
(`fits_behind`): `view_in::<T, S>`, in the storage of the region for the loaders, whose stores the
region instantiates anyway, and for `view` in `Buf<Global>`, the default, or without `alloc` in an
empty array. Each value is checked as its layout says: its scalars (`bool`, `char`,
`NonZero`, the numbers of given values of `puns::num`), the tag of an enum then the fields of its
variant, its rules (`valid(..)` of a field, `assert(..)` of the type), each `Near` (an offset of
zero bytes is not one, and is `None` for an `Option<Near>`), UTF-8 and `len <= cap` (the rule of
`ListLen`). Padding is not looked at. The pointees are claimed in the order of a copy, each after
everything before it: that gives bounds, alignment, no sharing, no overlap and no cycles, with
gaps allowed. `tests/corpus.rs` compares, on every image of a corpus and every corruption, which
ones are compact images of valid values (accepted, and copied to the same bytes) with what the
loaders of 0.8.1 accepted, whose results were those of 0.7.

- The only `unsafe` steps of a loader are the copy of `from_bytes_in` and the cast of checked
  bytes to `&T`. It never panics on any input.
- It does not recurse with the depth of the data, and takes no memory from the caller: `puns`
  checks the pointees of a type that points at itself in a loop of that type, with 64 entries for
  the pointees that wait, in its own frame; those that find no entry are checked in place, within
  `puns::AIM_PARTS` parts. Past them it stops with `puns::Error::Limit`, valid bytes too: a sum
  whose left operand is a sum, each with a right operand that is a sum 3 deep, stops at a depth
  that the parts of the type set: 70 for `enum { Lit(i64), Add(Near, Near) }` (`tests/serde.rs`),
  where 69 load, and less with a `Neg` variant too (`a_check_stops_where_too_many_pointees_wait`).
  With right operands that are sums of two numbers, 65 and 1,000 load.
- Elements of which every value is valid (no pointers, no rules, every bit pattern a value: lists
  and arrays of numbers) are not walked, so checking costs pointers, text and values that can be
  invalid, not bulk numbers: a large mapped table is ready at once.
- The bytes hold the layout of the target, its values in the byte order of their types, and
  distances and lengths as their `Offset` writes them (native-endian for `i16`, `i32`, `i64`);
  no header, no version in the bytes. A build with the same layout reads back what `as_bytes` gave
  and `view` accepts.
- With `serde`, a region serializes as its bytes (`serialize_bytes` of `as_bytes` if `view`
  accepts them, or else of a copy, `Region::new(&*r)`, and `ser::Error::custom` if `view` refuses
  the copy too), and deserializes through `from_bytes_in`
  (any storage with `Default`); its `Error` becomes `de::Error::custom`. The visitor takes bytes
  borrowed or owned, or a sequence of `u8` (as JSON writes them), whose size hint it trusts up
  to 64 KiB. It needs `alloc`: a sequence is collected into a `Vec`.

## Internals

Files of `src/`:

- `lib.rs`: the crate page (the README, whose links it leads to the items of the build), exports,
  `Edit<'e, T, S>`, `__private`.
- `storage.rs`: `Storage`, `Buf` (`layout`, `Drop`, `Clone`), `Word`, the impls for arrays and
  slices of it.
- `flat.rs`: `ALIGN` (see [Layout](#layout)), `limit`, `aligned`, `fits`, `fits_behind`, `reach`,
  `byte_tag`, `numbered`, `variant_offset`, `Bump` (`new`, `copy_of`, `bind`, `ptr`, `base`,
  `alloc`, `extend`, `grow`, `have`, `hold`, `Clone`), `Sink` (`link`, `write_len`), `aim`, `Flat`
  and `Emit` with their impls (`plain!` for the numbers, those of `puns::num` too; `moved` for
  pointers), the deep copy (`write_copy`, `write_slice`), moves (`relocate`, `detach`, `move_elems`,
  `swap`, `bring`, `shift`), the list block `List<O>`.
- `edit.rs`: `Place` (the core of every handle: `set`, `replace`, `update`, `swap_in`, `pin`, and
  the methods of lists and optional pointers), `Handle`, `Plain`, `Old`.
- `aim.rs`: `Pointee<O>`, the pointee of the aim of a `Near<T, O>`, `ListLen<O>`, and the
  contract of a read of a pointee.
- `bytes.rs`: `Error`, `view` (`puns::from_head`), `view_unchecked`.
- `near.rs`: `Near<T, O>` (its `Pun` and its aim): `Deref`, builders, trait impls, the pinned
  view, `pointee_mut`; `Offset`, its impls (`offsets!` for the integers of the target, `fixed!`
  for those of `puns::num`, whose `NonZero` is the one of `puns::num`), `offset` (its layout,
  checked).
- `region.rs`: `Region<T, S>`: constructors, `edit`, `reserve`, `as_bytes`, the loaders,
  trait impls, `serde` impls.

Mechanics:

- `Sink<S>`: a `*mut Bump<S>` (`alloc`, `write`, `link`), never a `&mut Bump`.
- Copies and moves are the hidden methods of `Flat`, which `#[flat]` writes per type and
  `flat.rs` for numbers and pointers. A deep copy (`write_copy`) copies `PLAIN` values as bytes
  and calls `store` on others: each field at its offset (the tag of an enum, then the fields of
  its variant), and for a pointer, the pointee allocated as the pointer says (one value, a list
  block `[cap][len]` as `List::new` makes it, text), copied the same way, then the offset;
  depth first and in the order of the fields, which is the compact image. Padding is not written,
  so it keeps what the buffer held there: zeros in new capacity (so a compact copy has zero
  padding), the old bytes under `set`, the bytes of the image after a load. They are initialized
  but for what an assignment through a `&mut` wrote (`init`, see [Bytes](#bytes)). A move
  (`move_elems`, and `relocate`, `detach` for one value) copies the bytes at once (`ptr::copy`: the
  buffer's bytes are initialized) and re-aims the pointers where they are now (`shift`, which calls
  `Flat::shift` on each value: the pointers of its fields, of its variant for an enum); `insert` and
  `swap` rotate and swap the bytes in place (`bring`, `swap`), since a value kept aside would lose
  its padding.
- Self-relative pointers are resolved from `&self`: valid under Tree Borrows, not Stacked
  Borrows. No pointer is made from an integer. Miri runs with `-Zmiri-tree-borrows
  -Zmiri-strict-provenance`.
- Tests: `tests/common/integration.rs` runs in two storages (`integration`: `Buf<Global>`,
  `user_alloc`: a `Buf` of an allocator written there, which moves every block that grows, with the
  tests of arrays and slices, an array moved with its region among them); `width` runs tests generic
  over the width with `i16`, `i32` and `i64`, the limit (reached cheaply with `i16`), mixed widths,
  and `a_region_past_2_gib` (`#[ignore]`d; CI runs it in release), offsets that do not round-trip,
  the contract of every offset, and the same tests with the offsets of `puns::num`; `layouts` covers
  what `nearest` takes from `puns`: generic types, numbers of a fixed byte order, pointers as bytes,
  optional pointers, the alignment of the elements of a list, and rules; `ir` runs `examples/ir.rs`
  (an image the same on every machine, `-Zmiri-disable-isolation` under Miri: it writes a file);
  `corpus` compares the loaders with recorded results (`corpus.expected`) and checks the rules at
  load; `no_alloc` also without `alloc`; `serde` with that feature; `compile_fail` (trybuild) holds
  the compile-time guarantees (`puns_*.rs`: what `puns` refuses of the pointers of a region). Miri
  runs `--lib` and the tests above (not `serde`, `compile_fail`) on x86-64, and on `i686` and
  `s390x` what the target can change (the `miri` job of `ci.yml`): the tests assume nothing of the
  target (sizes and alignments are written from `size_of`, `align_of` and `to_ne_bytes`).

## What is not here, and why

- No sibling handles that can grow the buffer. Several live handles, references into the
  buffer and a buffer that grows in place cannot hold together: growing may move the buffer and
  dangle a reference from another handle. Only a buffer that never moves would allow it, which a
  growable heap allocation is not. So handles grow, one at a time, and the pinned view borrows
  several places without growing. A value moves between places through an `Old`.
- No sibling swap in the pinned view: two pins do not say whether they are in the same region,
  and a pointer cannot be re-aimed across regions.
- No pin back to a handle: a pin has an address, not a position.
- No single-lifetime handles: a moved value must outlive the borrow of the handle it came
  through, or it could not be written elsewhere; that longer borrow is `'e`. Both lifetimes are
  elided wherever a handle is only passed down.
- No reading of an `Old`, and no `Old` across two calls of `Region::edit`.
- No handle or `Old` sent to another thread, since [an edit stays on one
  thread](#an-edit-stays-on-one-thread): send the `&mut Region` and edit there, or the `&mut [T]` of
  plain data.
- No in-place reuse of freed space: compact with `Region::new(&*region)`.
- No `dyn` storage: handles are generic over the storage, and a caller who wants dispatch at run
  time writes a storage that does it.
- No region over memory that already holds an image, edited in place: an assignment through a
  `&mut` to a type with padding writes uninitialized bytes, which would reach the `&mut [u8]` of
  the caller once the region is dropped. Load with `from_bytes_in`, a copy; a mapped image is read
  in place with `view`.
- No `to_bytes`: `as_bytes` borrows the bytes of a region whose bytes are all initialized and
  `Region::new(&*r)` copies any; a method fusing the two needs a `Cow` and exists only with
  `alloc`.
- No views on `Region`: viewing builds no region and needs no storage. As methods of
  `Region<T>` they only served inference.
- No `#[non_exhaustive]` on `Error`: its two cases are every way a loader fails (the bytes, the
  allocator), and an exhaustive match lets callers handle each one, checked by
  the compiler. A new case would be a breaking release anyway.
- Copies recurse once per level of nesting (`Region::new(&*region)`, so saving an edited
  region), like `Clone` for a `Box`. Checking bytes does not.
- No check of the rules at construction: an edit can break one right after (a `&mut u8`), so it
  would not make a rule a guarantee; nothing relies on one (see [Rules](#pointers-and-puns)).
- No `isize` or `usize` width: the bytes would change with the target, for no reach that a
  fixed width lacks (`i64` already reaches `isize::MAX`). No unsigned width: after a move a
  pointer may aim backward. No cargo feature for the width: two crates of one build would
  disagree.
- No narrower pointer below a wider one: the limit comes from the root alone, as a const that
  followed pointers would cycle on recursive types; so widths may only grow going down.
- No fallback to `i32` in inference: Rust does not default type parameters in expressions, so a
  region whose root is a bare pointer names its type (`Region::<Near<[u32]>>::new(..)`).
- No test-only limit: `i16` pointers reach the real one at 32 KiB.
