# nearest — specification

This file says what the docs of an item cannot: what holds across the crate, how it works inside,
and why it is so. What an item does for its user stands on the item, and in the root `README.md`,
which is the crate page too. Commands, toolchain, releases and style are in the root `CLAUDE.md`.

## Idea

A `Region<T>` keeps a `T` and everything it points to in one buffer. A pointer is a `Near<T, O>`:
the distance from its own address to its pointee, an `O` (`i32` by default). So a copy of the buffer
is a copy of the value, a read is a plain `&T`, and the bytes mean the same at any address. Types
enforce aliasing, lifetimes, moves and the tree shape. [Runtime checks](#runtime-checks) lists the
rest.

The crate `puns`, of the same owner, knows the layout and the valid values of every stored type, and
follows its pointers. The loaders check bytes with it alone.

## Public items

- The attribute `#[flat]`, the traits `Flat`, `Emit`, `Slot`, `Handle`, `Offset` and `Storage`, the
  types `Near`, `Region`, `Buf`, `Word`, `Place`, `Plain`, `Old` and `Error`, the alias `Edit`, the
  functions `option`, `view` and `view_unchecked`, and the crate `puns`, so that a user has the
  derive and the `puns::num` of the version that `nearest` uses. Add an item only when it has a user
  and the others cannot do its work.
- Hidden, for the code that the macro writes: `nearest::__private`, `Place::{new, field, value,
  value_mut}`, `Handle::place`, and the items of `Flat`, `Emit` and `Slot` that their docs do not
  show. A hidden function of a handle takes no `self`, since a method would hide one of the value,
  such as the `get` of a slice.
- Public in a private module, because a bound of a public item names them: `aim::Pointee<O>` (see
  [Pointers and `puns`](#pointers-and-puns)), `flat::AsSelf`, for the `Deref` of a `Place` to its
  `T`, and `near::Pinned`, for the `Unpin` of a `Near`. A user can neither name nor implement them.
  So is `edit::Elements`, the iterator of the `Old` of a list.
- The feature `alloc` is additive: code that builds without it names every storage, so it builds
  with it. Without it `Region::new` and `Region::from_bytes` go. The loaders that name a storage or
  need none stay, since a check takes no memory. `serde` adds no item.

## Stored types

The docs of `Flat` list them. The compiler checks what each must be where it is used:

- `fits`, a `const` block that every way into a region instantiates (a build, an edit, a load, also
  an unchecked one): aligned to at most `ALIGN`, of a size other than zero, without drop glue.
  So `Infallible` is refused at the root and behind a pointer, and stored in a variant that is
  never made, such as one that only a later step of a compiler has.
- `fits_behind`, the same wherever a pointer is built, edited, copied or checked: its pointee holds
  no pointer that reaches less (see [Layout](#layout)).

Plain data is `T: Copy`. A `Copy` type cannot contain a `Near`, so a handle can give a `&mut T` to
it.

## Layout

A position counts from the root, which is at 0. Byte 0 of a region is aligned to `ALIGN = 8` on
every target, which is also the largest alignment of a position. So a position aligned for a type is
an address aligned for it, and a check of `puns` by address is one by position. `view` takes bytes
at any address: those that it accepts at 4 modulo 8 may be none of a region
(`view_checks_addresses`). Offsets and lengths are read and written unaligned. Below, `w` is
`size_of::<O>()`.

| Stored | Its bytes |
|---|---|
| `Near<T, O>` | a `NonZero<O>`: the address of the pointee less its own |
| `Option<T>` | as the compiler lays it out, which `puns` finds: that of a `Near<T, O>` is an `O`, 0 for `None` |
| behind a `Near<str, O>` | an `O` length, aligned to `w`, where the pointer leads, then the text |
| behind a `Near<[T], O>` | an `O` capacity, an `O` length, where the pointer leads, then the elements, aligned to `max(w, align_of::<T>())` |
| a `#[flat]` struct | as `#[repr(C)]`, or `#[repr(transparent)]` where the user wrote it |
| a `#[flat]` enum | as `#[repr(u8)]`: the tag, which is the number of the variant, then its fields |
| a `#[flat]` enum without fields | one byte, the tag that the compiler gives to the name, which another attribute may set, such as one for bit flags |

The header of a list takes the `2w` bytes before its elements, so `Bump::alloc` aligns the byte `2w`
of a block (`inset`). With `i16`, before elements aligned to 8, the block starts 4 bytes past a
multiple of 8.

**The limit.** A region holds at most `limit::<T>()` bytes: the `REACH` of its root, capped at
`isize::MAX & !7`. `REACH` is the least `Offset::LIMIT` of the pointers that a type holds by value,
and `u64::MAX` without one. A pointer leads only to types whose `REACH` is at least its `LIMIT`
(`fits_behind`). So limits grow or stay on the way down, and every distance and length in the region
fits its `O`. `REACH` looks at no pointee: a constant that followed pointers would be a cycle on a
recursive type. So the root alone sets the limit. A limit is a multiple of 8, so a position aligned
up from below it stays below it. `REACH` and `LIMIT` are `u64`, so that the rule is the same on
every target: an `i64` pointer to an `i32` one is refused on 32 bits too, where both reach 2 GiB.

**The elements of a list are aligned** by position, and so by address. A block comes from
`List::new` (a builder, a list that moves as it grows, a copy) or from a load, where `puns` checks
the alignment of the aim. A list that grows moves the blocks after it by a multiple of their
alignments (`Sink::unit`, see [Lists](#lists)). Every other operation moves elements within a block,
makes the block longer or re-aims the pointer to it, and a clone keeps the positions.
`the_elements_of_a_list_are_aligned_as_declared` (`tests/layouts.rs`) makes a list each such way.

## Offsets

The contract of an `Offset` is its `# Safety` section. A region reads and writes distances, lengths
and capacities through `from_isize` and `to_isize` alone, and `puns` reads the same bytes as the
layouts of `O` and `O::NonZero` say. So the layout of an offset is its byte order, and nothing else
states it. Why the contract asks what it asks:

- The bytes are a two's complement integer in the byte order of the layout, and no encoding of the
  type's own: `puns` reads them so, and an image written with one offset loads as the type with
  another of the same width and byte order, if its `LIMIT` is not below the length of the image.
- `from_isize(0)` is all zero bytes, so zeroed memory reads as an empty list, and a `None` is never
  read as a `Near`.
- Neither function panics: between the allocation of a pointee and the link to it, the place would
  keep a zero `Near` (see [A panic leaves a valid value](#a-panic-leaves-a-valid-value)).

**Valid offsets.** Every distance and length in a region is what `from_isize` makes of a number
within `LIMIT`. A load refuses the others, since `puns` reads an integer of any width. A distance
that leads out of the bytes, or a length that does not fit in them, is refused, and the bytes are
never longer than the `LIMIT` of a pointer in them. So a 32-bit target refuses an `i64` of 2^32 + 8,
which `to_isize` would truncate to 8. The capacity of a loaded list can be one that `isize` does not
hold, since no region reads it (see [Bytes](#bytes)).

`near::offset::<O>()`, a `const` block, checks the half of the contract that a layout tells. Every
function that reads or writes the bytes of an `O` calls it, the checked loaders through the `store`
of the type.

## Pointers and `puns`

The head of `aim.rs` says what `puns` knows of a pointer: which type stands behind it, how it is
read, and what `unsafe` code promises for that. A trait gives the type, `aim::Pointee<O>`, because a
list has a capacity before its length and a text has none, which one `puns::Thin<T, M>` for every
`T` cannot say. The `Deref` of a `Near` asks only for `T: Pun`, which every type parameter of a
`#[flat]` type is, so a generic type can derive `Debug` over a `Near<T>`.

**`fits_behind`** is not in the `Pun` of a `Near`, whose reads do not need it. `view` and
`from_bytes_in` instantiate it through `Flat::store`, and the unchecked loaders rely on their
contract. A constant of `Flat` cannot hold it either: the types that a recursive type reaches lead
back to it, a cycle that Rust refuses (E0391).

**The rest of `puns`** keeps the [invariants](#invariants) for a value that holds a pointer:

- It reads the value as plain data, since a pointer is initialized bytes.
- It gives a reference to it only from bytes that hold every pointee, valid, aligned, and in the
  order of a copy: each after everything before it, with gaps allowed. So no pointee is shared,
  overlaps another value or is in a cycle: the bytes form a tree.
- It makes no such value, and no `&mut` to or from one (`tests/compile-fail/puns_*.rs`).
- It makes no region and no handle, and writes nothing to a region.

`PLAIN`, what is copied as bytes, is a layout without padding and without an eager aim. The crate
asks a layout only in constants, since `puns` walks the whole of it for each answer.

**Rules.** `#[pun(valid(..))]` and the other rules of `puns` are requirements of a type. No `unsafe`
code relies on one, since safe code can write any value to a field. Builders, edits and moves do not
check them: an edit could break one right after, through a `&mut u8`. The loaders check them. So a
region can hold a value that `as_bytes` saves and that no loader takes
(`a_value_that_breaks_a_rule_is_saved_not_loaded`).

## Runtime checks

Only what cannot be known before:

- **Size.** Growing past the limit, or past what the storage gives, panics before the region takes
  the bytes, as the capacity overflow of a `Vec` does. The value is then as it was, and what the
  edit took before stays in use. `from_bytes_in` returns an error instead.
- **Indices.** `at`, `insert`, `remove` and `swap` panic out of bounds. `try_at` returns `None`.
- **One use of a storage.** A storage and an allocator are code of the user, which may hold a handle
  or an `Old` of the very region that waits for it. While a value of a region is copied into another
  one, the region does not grow, and while it grows, no value of it is copied and no `Old` of a list
  comes apart: both panic (`Bump::hold`).
- **Loaded bytes.** The loaders check bytes from outside (see [Bytes](#bytes)). A region built or
  edited in the program is never checked.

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

Nothing that held a value is freed, and bytes no longer reachable from the root are never written
again, but for the spare room of a list, into which no `Old` leads. Positions stay valid when the
buffer grows, and only what a builder has just written moves, before anything but the elements of
its list leads to it ([Lists](#lists)). So an `Old` stays intact, with all it points to, for the
whole edit.

### Copies and moves

A deep copy (`write_copy`) never reads the buffer it writes: a `&T` into a region cannot coexist
with a handle of it, and an `Old` of the same region is moved, not copied. A move (`move_elems`)
only writes the destination, and allocates nothing. `List::slide` moves a tail onto itself, and
zeroes what it leaves.

### A builder writes its place

`Emit` is safe to implement, and a region relies on what `emit` wrote. So `emit` is generic over its
slot, `S: Slot<T>`, and returns an `S::Written`, of which it knows nothing. Only `Slot::written`
gives one, a hidden `unsafe fn` that takes the slot. So a builder of the user gives its slot to
another builder, or does not return. The proof of another place has another type
(`tests/compile-fail/emit_proof_of_another_place.rs`), and a slot of the user is an `unsafe impl`.

### A panic leaves a valid value

A place is unchanged or holds the complete new value: list lengths are written after the element,
`retain` keeps unvisited elements, `set`, `replace` and `update` restore the old value.

### One provenance per edit

`Region::edit` and `new_in` store the address of the region's `Bump` in `Bump::me` (`Bump::bind`),
from the borrow of the region. Every access of the edit goes through that pointer: those of handles,
of a `Sink`, of an `Old`, and to the bytes of the storage (`Storage::bytes`). So each has the write
permission of the region's `&mut`, also in a `&self` method of a handle, and for an array, whose
bytes have no provenance but the region's. Each is a reborrow that ends with its statement, so none
invalidates a pointer that another part of the edit keeps (Tree Borrows). A handle is a reference to
a place of size zero, which has no permission of its own, and only reads `me` through it.

`me` is read only during an edit, which borrows the region, so the region does not move meanwhile.
After a move between two edits, the next one writes `me` again.

Never keep a `&mut Bump` or a `&Bump` across a call that touches the bytes or runs the code of a
storage: what grows a region takes a pointer to its `Bump`. Allocate before you take a reference
into the bytes.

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

What `unsafe` code assumes of the target, and what holds it. The root `CLAUDE.md` says how a new
assumption is written and tested. A target of 16 bits cannot run under Miri: assertions carry it.

| Assumption | Held by |
|---|---|
| A region is aligned to 8, and so is every position that a type needs | the contract of `Storage`: `Buf` allocates with that alignment, and `Word`, the element of an array and of a slice, is aligned to `ALIGN` (a `const` assertion). `fits` refuses a type more aligned. `a_region_is_aligned_to_8` in two allocators and `an_array_and_a_slice_are_aligned_to_8`, under Miri on `i686`, where a `u64` is aligned to 4 |
| An offset is 2, 4 or 8 bytes | `near::offset` |
| The integer of a distance or of a length fits `isize` | [Valid offsets](#offsets); `integers_wider_than_isize_are_invalid`, under Miri on `i686` |
| A distance fits `isize` | `limit`, which `isize::MAX` caps |
| `usize` has at least 16 bits | Rust has no narrower one |
| The bytes of an offset are the integer that `to_isize` reads | the contract of `Offset`; `contract` (`tests/width.rs`), for every offset of the tests, under Miri on `i686` and `s390x` |
| An image with offsets and numbers of a fixed byte order is the same on every machine | `tests/ir.rs`, which compares one byte for byte, under Miri on `s390x` |

No `unsafe` code depends on the byte order of the native numbers.

## Handles

```rust
#[repr(transparent)]
pub struct Place<'e, T, S>(PhantomData<(&'e mut (), T, *mut (), S)>, [()]);
// &'a mut Place<'e, T, S> == (*mut Bump<S>, position)
```

A handle is a `&'a mut` to a `Place`, or to the `#[repr(transparent)]` wrapper of one that `#[flat]`
writes. Its address is that of the region's `Bump`, and its slice length the position of the value.
It holds no address into the buffer, so it survives a growth. The references that it gives borrow
it, so they end before the next allocation ([one chain of handles](#one-chain-of-handles)). The
handle of a `Near<T>` is that of its pointee.

A getter gives a `Flat::Ref`: `&'a mut Edit<'e, T, S>`, but for a number, a `bool` or a `char` a
`Plain`, the handle by value, whose `Deref` is the value. So one star reaches it as with a `&mut`
(`*e.count() += 1`), and `Some(mut n) => *n += 1` works in a pattern. A `Plain` derefs to the value
alone, which would hide the methods that lead inside: `at` of an array, and those of the fields of a
`#[flat]` type. So these keep a `&mut` to their handle, and where they are `Copy`, two stars reach
the value (`**e.term() = ..`). They cannot have a `Plain` for that case alone: an impl for `[T; N]`
does not know whether `T` is `Copy`, nor does the macro of a type, since the impl of `Copy` can
stand apart from its derive.

`'e` is the borrow of the region that `Region::edit` takes, the same for every handle of the edit,
and `'a` the borrow of the parent handle. They are two because a moved value must outlive the borrow
of the handle that it came through, or it could not be written elsewhere.

Every handle, `Old` and `XMut` names the storage `S` of its region, so its code is made for that
storage, as that of a `Vec<T, A>` is for its allocator.

## Generated code

The docs of `flat` say what a user gets. The macro reads a struct as an enum of one variant without
a tag, so that the same code writes both.

On the type itself, `#[flat]` puts:

- The bound `Flat` on each type parameter. On the type and not on the impls alone, so that the
  derives of `core` have it: that of `Debug` reads the pointees.
- `#[derive(Pun)]`, first, so that the `#[pun(..)]` attributes of the user come after it. A derive
  and no impl of its own, since the items of `Pun` are those of `puns`, which may change them.
- `#[pun(bound(T: Pun))]` for each type parameter. The bounds that the derive would find from the
  fields go round in a circle through pointers. It names `Pun`, though `Flat` implies it, because
  the derive reads the text of a bound: a type with a parameter that it does not see as `Pun` has no
  identity in `puns`, which then checks the pointees of a recursive type nested in each other, and
  refuses valid bytes a few levels deep.

Beside the type stand `XInit`, `XPin` and `XMut`, which a user names, and the impls of `Field`,
which name the types of the fields. The rest is in a `const _`:

- **Builders.** `XInit` is the builder of a struct, and `new` returns one: both compile to the same
  code. A variant has a builder of its own, which writes the tag first. They are structs, since a
  closure cannot be generic over the slot, as `Emit::emit` is.
- **The handle of a variant with several fields** is one, with a method per field, since two handles
  cannot be live at once. It is a `Place` of a type that is not `Flat`, so it has no `set`, and the
  variant cannot change under it. `__private::Variant<I>` names it.
- **`Unpin`** is an impl with a bound on all the field types (see [The pinned
  view](#the-pinned-view)).

An attribute below `#[flat]` may change the type after the macro has read it, and a name or a macro
in the type of a field can mean something else inside the generated code. So `unsafe` code relies on
nothing that the text alone says:

- The offsets come from `offset_of!` and `variant_offset`, and `write_tag` writes the tag that the
  layout of the compiled type gives to a variant. An enum without fields is copied as its one byte
  (`copy_tag`).
- The type of each field is written once, in an `impl Field<I, K> for X` beside `X`, where it means
  what it means in `X` (`a_field_is_moved_as_the_type_that_it_has`). All `unsafe` code names it by
  that impl. The signatures and the builders write it again, and the compiler compares it there with
  what the code gives.
- A closure per variant, which nothing calls, makes the variant from fields of these types, so it
  compiles only if they are those of the compiled type. Another one borrows each field of a struct,
  which a union refuses outside `unsafe`: so they stand in a safe function.
- `project` pins each field before it builds `XPin`, so that none goes through a `DerefMut`.
- A method is called by its path, never on a value of the user: a trait of the user can give every
  type a `&self` method of the same name, which would come first. No associated type is named
  through `Self`, since a variant can have its name.
- What the code binds begins with `__` (`tests/compile-pass/names.rs`). In a pattern, the name of a
  static or of a constant means that one, and hygiene hides neither. The parameters of a constructor
  alone have the names of the fields, for who reads them.
- The field of a handle is `__place`, since a `.0` would hide the one of a tuple struct.

`test-macros` has an attribute that puts any item in place of the type, for the tests of this
(`tests/compile-fail/flat_becomes_*.rs`).

The macro reads the text of a type in two cases, where nothing else tells. A field written `T`,
`Near<T>` or `Near<T, O>`, with `T` a type parameter, takes an `impl Emit<T>`: the argument infers
`T` only where the parameter names it, and not through `Flat::Value` (E0283). An `Option<Near<T>>`
infers none from `option(Some(5))`, so the call names it, as in `X::<u32>::new(option(Some(5)))`.
And `#[flat(into)]` is refused on a field written as a pointer.

## Moving values

- `set` keeps the old bytes of the place on the stack while the new value is written, and puts them
  back if that unwinds. It copies them as bytes, to a place that does not move: a `MaybeUninit<T>`
  that moves loses the padding of `T`.
- `replace` moves the old value to fresh bytes (`detach`: its pointers are aimed again, its pointees
  stay), writes the new one, and returns an `Old` of the first. If the writing unwinds, the old
  value moves back.
- `update` does the same around a closure (`Place::swap_in`). Its `Old` lives for the borrow of the
  handle, not for `'e`. So one that leaves the closure keeps every handle of the region borrowed,
  and cannot be written into the region after the old value moved back.
- `take` of an `Option` gives the `Old` of what it holds: the pointee of a pointer, which stays
  where it is, or another value, which moves to fresh bytes as in `replace`.
- An `Old` is the `Bump` and the position of a value that left its place. Written into its own
  region it moves, and into another one it is copied, with all that it points to. It is not `Clone`,
  so [the pointees form a tree](#the-pointees-form-a-tree). It cannot be read: nothing ties it to
  the handle that allocates next, so a reference would dangle.
- The `Old` of a list comes apart into one of each element (`Elements`). They stay in the block of
  the list, which nothing writes again, since nothing leads to it, and each is given once.

## Lists

`push` writes the element into spare room, then the length. `insert`, `remove`, `swap` and `retain`
move elements within the block. `remove` moves the element to fresh bytes first, for its `Old`.

A full list whose block is the last thing in the buffer grows there, by the one element that a
`push` adds: since nothing moves, room for more would save nothing, and a storage that does not grow
is used to its last byte. Any other full list moves to a new block of twice the capacity, and its
pointer is aimed again.

A list that takes the items of an iterator (a builder, `extend`) reserves the lower bound of the
size hint. If the iterator yields less, the list keeps its spare room. If it yields more, the list
grows where it is (`List::extend`), so that a parser builds a region in one pass, whose values stand
in the order of a copy:

- What stands after the list is then only what its new elements point to. All that was being written
  before them has a lower position. So this tail moves up, by a multiple of its largest alignment,
  and the new elements are aimed again. A pointer within the tail moves with its pointee.
- An `Old` breaks this, because what it points to stays where it was: a pointer in the tail, or one
  of an element, can lead out of the tail. The `Sink` counts each `Old` with pointers that it takes
  (`Sink::moved`). Once there is one, the list moves instead, as after a `push`, and what comes
  after it then is a new tail.
- The `Sink` knows which alignments were allocated. A list that grows sets those aside that came
  before its tail (`Tail::before`), so that the `u64` of a root leaves no gap after each list of
  strings. A gap of less than `ALIGN` bytes stays where the tail itself has values of several
  alignments, or where it began before the list was full.
- The list takes as much room again as it has, or an eighth of the tail if that is more, so that a
  long tail moves few times, but at most half of the room that the region has left. It asks the
  storage for more only when that is less than a quarter of the tail. So a block that was made large
  enough beforehand stays the only one (`a_region_is_built_in_one_block`), and a list grows in a
  storage of a fixed size too.
- In the end the tail moves back over the room that was not filled, and the bytes that it leaves are
  zeroed, as [the bytes in use](#the-bytes-in-use) need.
- The list keeps the room that it had before, which can hold elements that left it, and the room of
  a move, or lists that take items in turn would move each time.

## The pinned view

[One handle](#one-chain-of-handles) is usable at a time. Where an edit only reads, writes plain data
or assigns values without pointers, `Pin` borrows several places together. A pin holds an address,
and borrows the handle, so nothing grows the buffer while it lives.

- `Near` is never `Unpin`, and a stored type is exactly when its fields are. So a `Pin<&mut T>`
  gives a `&mut T` only for data without pointers: there is [no `&mut` to a
  pointer](#no-mut-to-a-pointer). A hand-written impl of `Unpin` conflicts with that of the macro.
- `Pin::set` assigns a value held by value, which has no pointer, since [pointers live in a
  region](#pointers-live-in-a-region).
- `#[flat]` refuses a `#[pin_v2]` that it sees, since such a type cannot have that impl. One that
  another macro adds later meets the impl, and the compiler refuses the two. Once patterns that
  project a pinned value are stable, they can take the place of `project`.

## Storage

A `Storage` is the least that a region asks of memory. Its contract is its `# Safety` section. Why
it is so:

- `bytes` takes a raw pointer, so that a storage that holds its bytes inline gives them with the
  provenance of the region's `&mut` (see [One provenance per edit](#one-provenance-per-edit)). From
  a `&self` they would be read-only.
- `grow` returns nothing: the region reads from `bytes` how many there are, so it trusts no other
  answer. It is safe, so `Buf::grow` refuses a length that no `Layout` has.
- The bytes may hold anything. The region zeroes them as it uses them, up to `cap`. So a large slice
  costs nothing when a region takes it, `reserve` writes nothing, and a load zeroes nothing.
- A clone of a storage has bytes of its own, of any content, and `Region::clone` copies those in
  use. So a `Buf`, which does not know how many are in use, clones to one without a block, and the
  clone of a region asks for one block of `cap` bytes. An array is copied twice.
- The element of an array or a slice is a `MaybeUninit<Word>` and no other: a move of a
  `MaybeUninit<U>` loses the padding of `U`, and `Word` has none.

A region holds a `Bump<S>`, its facts without the type of its root: `me`, `len`, `cap`, `max` (the
limit), `loaded` (the end of the loaded image), `init`, `busy`, and the storage. It is `repr(C)`
with the storage last, so a region that a storage holds has its `Bump` at another address, by which
an `Old` knows its region. `me` is a `*const`, so a region is covariant in its storage
(`tests/compile-pass/baseline.rs`).

An allocation below `cap` calls nothing. Past it, the cold `Bump::extend` asks the storage for more
only when that holds less than the need, so nothing moves in the room that `reserve` made. It asks
for twice what the storage holds and at least 64 bytes first, then for the need alone. It zeroes as
many bytes again as stand below `cap`, from 64 to `STEP`, or more if the allocation needs them: a
block of twice the size may never be used to its end, and what is zeroed long before it is written
has left the cache.

So any storage that keeps its contract is sound. A region reads only below `len`, where it wrote
every byte but the padding that a `&mut` of the user overwrote, and the bytes are its own. They are
aligned for every stored type (`fits`), and no more than the limit, so every offset fits. A storage
that does not give the bytes makes a region panic where the heap would grow, before it takes the
bytes.

## Bytes

The compact image of a value is what a deep copy writes: the root at 0, then every pointee in the
order that the copy reaches it (depth first, fields in the order of their declaration, elements in
order), each at the next position aligned for it, with no spare room in a list and nothing after the
last. What no field holds, padding and the rest of a variant, is zero, since a copy writes the
fields alone into zeroed room. So a value has one image. It holds the layout of the target, and the
numbers and offsets in the byte order of their types. It has no header and no version.

- **`as_bytes`** borrows the bytes in use, with what edits left behind. A load may refuse them,
  since an edit can leave the pointees out of the order of a copy. `Region::new(&*r)` is a copy in
  that order, which a load takes unless a value breaks a [rule](#pointers-and-puns) or the check
  stops at its limit. `as_bytes` gives `None` once `init` is cleared: an assignment through a `&mut
  T` writes the padding of `T` as uninitialized bytes, so each function that hands out a `&mut` to a
  type that is not `PLAIN` clears it (`Place::handed`). What the region writes itself keeps the
  padding initialized.
- **A check** is `bytes::view_in`: it refuses more bytes than the limit, and leaves the rest to
  `puns::from_head`. It instantiates `fits::<T>()` and `Flat::store`, so that a load refuses at
  compile time the types that a build refuses. The store is that of the region's storage, which is
  instantiated anyway, and for `view` that of the default, or of an empty array without `alloc`.
- **The capacity of a loaded list is not trusted** (`List::read`): the check claims the elements in
  use, so the room after them can hold other values. Such a list is full, and its first push moves
  it, unless the bytes end with it. Room that it takes there and does not fill, as when an iterator
  panics, is lost.
- **`from_bytes_in`** copies first and checks the copy, so that the bytes may have any alignment.
  Its `unsafe` steps are that copy and the slice of the copied bytes. `view` has none.
- **The depth of the data** costs no recursion, and a check takes no memory from its caller. Any
  number of pointees may wait for theirs (`a_check_takes_any_number_of_pointees_that_wait`): `puns`
  nests a loop of its own for those that do not fit in its frame, and `puns::Error::Limit` says at
  which bounds it stops.
- **Elements of which every bit pattern is a value** are not walked, so a large table of numbers is
  ready at once.

`tests/corpus.rs` corrupts every image of a corpus in many ways, and compares with recorded results
which bytes the loaders take as a compact image. What they accept beyond those it does not see.

## Internals

`bump.rs` holds the bytes of a region, `Bump`, and what writes to them, `Sink`. `flat.rs` holds what
can be stored, `Flat`, with the copies and the moves, `emit.rs` the builders, and `list.rs` the block
of a list and how it grows. `edit.rs` holds the handles, `near.rs` the pointer and its offsets,
`aim.rs` what `puns` knows of a pointee, `storage.rs`, `region.rs` and `bytes.rs` what their names
say.

What a build of a region runs is `#[inline]` in the first four, but for the cold paths. The compiler
puts the generic code of each module in a codegen unit of its own, and without the mark a build of a
region takes a tenth longer.

- **A copy** (`write_copy`) copies a `PLAIN` value as bytes and calls `Flat::store` on others: each
  field at its offset, and for a pointer the pointee, then the offset. It does not write padding,
  which so keeps what the buffer held: zeros in new room, the old bytes under a `set`.
- **A move** (`move_elems`, `relocate`, `detach`) copies the bytes at once and aims the pointers
  again where they are now (`Flat::shift`). `insert` and `swap` turn the bytes in place, since a
  value kept aside would lose its padding.
- A pointer relative to itself is resolved from a `&self`: valid under Tree Borrows, not under
  Stacked Borrows. No pointer is made from an integer.

The tests of a region run in two storages: `tests/common/integration.rs` is included by
`integration` (the heap) and `user_alloc` (an allocator that moves each block that grows). `width`
runs its tests for every width and for the offsets of `puns::num`, and reaches the limit cheaply
with `i16`. `layouts` holds what the crate takes from `puns`. `compile_fail` holds what the types
enforce. The `miri` job of `ci.yml` says what runs under Miri, and on which target.

## What is not here, and why

- **Several live handles that can grow the buffer.** A growth may move the buffer, under a reference
  that another handle gave. So handles grow one at a time, the pinned view borrows several places
  without growing, and a value moves between places through an `Old`.
- **A swap of two pins.** They do not say whether they are in the same region, and a pointer cannot
  be aimed across regions.
- **A way from a pin back to a handle.** A pin has an address and no position.
- **A handle or an `Old` on another thread.** Send the `&mut Region` and edit there, or the `&mut
  [T]` of plain data.
- **Reuse of the bytes that an edit left behind.** An `Old` relies on them ([an edit only
  appends](#an-edit-only-appends)). Compact with `Region::new(&*region)`.
- **An array of builders for a `[T; N]`.** `Emit<[T; N]>` for every `[E; N]` with `E: Emit<T>` would
  overlap with the `Emit` of the value itself, where `E` is `T`. A tuple of the builders writes it.
- **`dyn` storage.** Who wants to choose at run time writes a storage that does.
- **An edit of a borrowed buffer that already holds an image.** An assignment through a `&mut` to a
  type with padding writes uninitialized bytes, which the caller would find in his `&mut [u8]`.
  `from_bytes_in` makes a copy to edit, and `view` reads in place.
- **`to_bytes`.** `as_bytes` borrows, and `Region::new(&*r)` copies. One method for both would need
  a `Cow`, and so `alloc`.
- **`view` as a method of `Region`.** A view makes no region and needs no storage.
- **`#[non_exhaustive]` on `Error`.** Its two cases are every way in which a loader fails, and a
  caller can handle each.
- **A copy without recursion.** It goes one call deeper with each level of nesting, as the `Clone`
  of a `Box` does.
- **An offset as wide as `isize`.** The bytes would change with the target, and `i64` reaches as
  far. An unsigned one cannot aim backward, which a pointer may after a move. A cargo feature for
  the default width would make two crates of one build disagree.
- **A default width in inference.** Rust has no default for a type parameter in an expression, so a
  region whose root is a bare pointer names its type, as in `Region::<Near<[u32]>>::new(..)`.
