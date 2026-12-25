# nearest

[![CI](https://github.com/uael/nearest/workflows/CI/badge.svg)](https://github.com/uael/nearest/actions)
[![docs.rs](https://img.shields.io/docsrs/nearest)](https://docs.rs/nearest)
[![crates.io](https://img.shields.io/crates/v/nearest)](https://crates.io/crates/nearest)
[![license](https://img.shields.io/crates/l/nearest)](#license)

**Trees of Rust values in one buffer. Clone is `memcpy`.**

A `Region<T>` holds a whole tree of structs, enums, lists and strings in one block of memory. Its
pointers are distances instead of addresses, so a clone is one `memcpy`, and the bytes can go to a
file and be used from there without parsing. You read the tree through a `&T` and edit it in place,
and the borrow checker refuses an edit that would leave a reference dangling.

Here is a function as a compiler holds it, with 10,000 instructions. `#[flat]` makes its types
storable, and each `Near` is a pointer in the region:

```rust
use nearest::{Near, Region, flat};

#[flat]
struct Func { name: Near<str>, blocks: Near<[Block]> }

#[flat]
struct Block { id: u32, insts: Near<[Inst]> }

#[flat]
struct Inst { op: u8, args: Near<[u32]> }

// Build it: 100 blocks of 100 instructions, with three arguments each.
let inst = |i: u32| Inst::new(i as u8, [i, i + 1, i + 2]);
let block = |id| Block::new(id, Near::from_iter((0..100).map(inst)));
let mut func = Region::new(Func::new("bench", Near::from_iter((0..100).map(block))));

// Clone it.
let copy = func.clone();

// Change every instruction.
for block in func.edit().blocks().pin().iter_pin_mut() {
  for inst in block.project().insts.iter_pin_mut() {
    *inst.project().op += 1;
  }
}

// Read every argument.
let insts = func.blocks.iter().flat_map(|block| block.insts.iter());
let sum = insts.map(|inst| inst.args.iter().map(|&arg| u64::from(arg)).sum::<u64>()).sum::<u64>();

assert_eq!((sum, func.blocks[0].insts[9].op, copy.blocks[0].insts[9].op), (1_515_000, 10, 9));
```

And here is what each step costs, beside the same steps on the same types made of `Vec`s, such as
`struct Inst { op: u8, args: Vec<u32> }`:

| | `Region` | `Vec`s |
|---|---|---|
| Build it and drop it | 25 µs | 394 µs |
| Clone it and drop the clone | 5.9 µs | 417 µs |
| Change every instruction | 2.3 µs | 5.7 µs |
| Read every argument | 22.5 µs | 20.2 µs |
| Memory, as built | 424 KB in 1 allocation | 645 KB in 10,102 allocations |
| Memory of a clone | 286 KB in 1 allocation | 645 KB in 10,102 allocations |

A list or a string takes 4 bytes in its struct, where a `Vec` takes 24, and no block of its own on
the heap. So an instruction is 8 bytes here instead of 32. [The numbers](#the-numbers) says how
these were measured, and [When to use `nearest`](#when-to-use-nearest) what one buffer costs.

- [What it's good for](#what-its-good-for)
- [Overview](#overview)
  - [Rewriting a tree](#rewriting-a-tree)
  - [Borrowing several fields at once](#borrowing-several-fields-at-once)
  - [Saving and loading](#saving-and-loading)
  - [More from one buffer](#more-from-one-buffer)
  - [Going further](#going-further)
- [When to use `nearest`](#when-to-use-nearest)
- [The numbers](#the-numbers)
- [Safety and testing](#safety-and-testing)
- [License](#license)

## What it's good for

- Going back is cheap. A compiler can copy a function before a pass and drop the result if it's
  worse, and an editor can keep a copy from before each edit. The copy takes 6 µs for the function
  above, and 417 µs with `Vec`s. [`passes.rs`][passes] and [`inline.rs`][inline] are such passes.
- A file can be used where it is. [`view`][view] checks it and returns a `&T` into it, with nothing
  parsed, copied or allocated: 4.2 MB with a million numbers and 10,000 names take 67 µs.
  [`index.rs`][index] maps a search index, and processes that map the same file share its memory.
  It also puts the index in the executable, with `include_bytes!` and an alignment of 8.
- The format isn't tied to Rust. [`index.c`][index c] reads the same index in 31 lines of C.
- A parser writes the final tree while it reads the text, with no other tree before it:
  [`json.rs`][json] does.
- Copies of the same value have the same bytes, so a tree, or any part of one, can be hashed or be
  the key of a cache.
- It works without a heap. [`gatt.rs`][gatt] keeps the attributes of a Bluetooth device in an array
  of 160 bytes, with pointers of 2 bytes, and saves them to flash as they are.
- Depth is no problem for a clone or a drop. A chain of a million nodes is one block, where the same
  chain of `Box`es overflows the stack when it's dropped.

## Overview

The pointers of a [`Region<T>`][Region] are [`Near<T>`][Near]s: 4 bytes that hold the distance from
the pointer to its pointee. A region dereferences to a `&T`, and a `Near` works like a `Box`:

```rust
use nearest::{Near, Region, flat};

#[flat]
struct Block { id: u32, insts: Near<[Inst]>, next: Option<Near<Block>> }

#[flat]
struct Inst { op: u8, args: Near<[u32]> }

// `#[flat]` generates the constructors. They take the contents of a list or a string directly. A
// tuple is a list whose elements are built in different ways.
let mut region = Region::new(Block::new(0, (Inst::new(1, [10, 20, 30]), Inst::new(2, ())), None));
assert_eq!(region.insts[0].args[1], 20);

// `edit` returns a handle, with a method for each field.
let block = region.edit();
*block.id() = 7;
block.insts().at(0).args()[1] = 21;
block.insts().retain(|inst| inst.op != 2);
block.insts().push(Inst::new(9, [1, 2])).args().push(3);
assert_eq!(region.insts[1].args[..], [1, 2, 3]);

// One allocation and one `memcpy`, whatever the region holds.
let copy = region.clone();
assert_eq!(copy.insts[0].args[..], [10, 21, 30]);
```

An edit can grow the buffer, and growing can move it. The borrow checker keeps this safe: a handle
borrows the one it came from, and a reference into the buffer borrows its handle, so you can't hold
one across an edit. [`Edit`][Edit] shows what each kind of handle does.

```sh
cargo add nearest
```

`nearest` is a `no_std` crate that depends on [`puns`][puns] alone, beside its own macro. It needs
Rust 1.100 or later, the first with a stable `Allocator`.

### Rewriting a tree

`replace` returns the old value, like `mem::replace`. Write that value anywhere else in the region
and it moves there with everything it points to, however large, so rewriting a tree takes a few
ordinary statements:

```rust
use nearest::{Edit, Near, Region, flat};

#[flat]
#[derive(Debug, PartialEq)]
enum Expr { Lit(i64), Neg(Near<Expr>), Add(Near<Expr>, Near<Expr>) }

/// Rewrites `--x` to `x`, from the leaves up.
fn simplify(e: &mut Edit<Expr>) {
  // On an enum, `as_mut` returns the handles of the fields of its variant.
  match e.as_mut() {
    ExprMut::Lit(_) => {}
    ExprMut::Neg(x) => simplify(x),
    ExprMut::Add(sum) => {
      simplify(sum._0());
      simplify(sum._1());
    }
  }
  if let ExprMut::Neg(x) = e.as_mut() && let ExprMut::Neg(y) = x.as_mut() {
    let inner = y.replace(Expr::Lit(0));
    e.set(inner);
  }
}

// `1 + --2` becomes `1 + 2`.
let mut region = Region::new(Expr::add(Expr::Lit(1), Expr::neg(Expr::neg(Expr::Lit(2)))));
simplify(region.edit());
assert_eq!(*region, *Region::new(Expr::add(Expr::Lit(1), Expr::Lit(2))));

// `update` builds the new value from the old one: `-(1 + 2)`.
region.edit().update(Expr::neg);
assert!(matches!(&*region, Expr::Neg(sum) if matches!(**sum, Expr::Add(..))));
```

An edit frees nothing. What a region no longer reaches stays in its buffer until you compact it:
`Region::new(&*region)` copies what the region still reaches into a new one.

### Borrowing several fields at once

Only one handle is usable at a time, because any handle can grow the buffer. An edit that only
changes plain data doesn't, so [`pin`][pin] lends you as many places as you like:

```rust
use core::pin::Pin;
use nearest::{Near, Region, flat};

#[flat]
struct Node { weight: u32, kids: Near<[Node]> }

/// Adds to each weight those of the nodes below it.
fn total(node: Pin<&mut Node>) -> u32 {
  // `#[flat]` generates `project`, which borrows all the fields.
  let NodePin { mut weight, kids } = node.project();
  for kid in kids.iter_pin_mut() {
    *weight += total(kid);
  }
  *weight
}

let leaf = Node::new(3, ());
let mut region = Region::new(Node::new(1, (Node::new(2, [leaf]), Node::new(4, ()))));
assert_eq!(total(region.edit().pin()), 10);
assert_eq!((region.weight, region.kids[0].weight), (10, 5));
```

Pinned values can go to other threads too, so several threads can change the plain data of one
region at once. They can't grow it.

### Saving and loading

A region is saved as its bytes. [`view`][view] reads them where they are, such as in a memory-mapped
file, if they start at a multiple of 8. [`Region::from_bytes`][from_bytes] copies them from any
address into a region that you can edit. Both check the bytes first, so a `bool` that is 2, text
that isn't UTF-8 or a pointer that leads out of the file is an error. A number that was changed
isn't, so add a checksum if you need one.

```rust
use nearest::{Near, Region, flat, puns::num::{i32le, u16le, u32le}};

// These pointers and numbers are little-endian on every machine, so every machine reads the file.
#[flat]
struct Font { name: Near<str, i32le>, glyphs: Near<[Glyph], i32le> }

#[flat]
struct Glyph { code: u32le, width: u16le, bold: bool }

let glyph = Glyph::new(u32le::new(65), u16le::new(600), false);
let font = Region::new(Font::new("Mono", [glyph]));
let file: Vec<u8> = font.as_bytes().unwrap().to_vec();

let mut font = Region::<Font>::from_bytes(&file).unwrap();
assert_eq!((&*font.name, font.glyphs[0].width.get()), ("Mono", 600));

// The last byte is `bold`, and 2 is not a `bool`.
let mut corrupted = file.clone();
*corrupted.last_mut().unwrap() = 2;
assert!(Region::<Font>::from_bytes(&corrupted).is_err());

// Save a compact copy of a region that you edited.
font.edit().name().set("Mono Bold");
let file = Region::new(&*font).as_bytes().unwrap().to_vec();
assert_eq!(&*Region::<Font>::from_bytes(&file).unwrap().name, "Mono Bold");
```

[`Region::as_bytes`][as_bytes] says when a region has bytes to save, and why an edited one is
copied first. The bytes hold no version number. A new version of a type reads an old file if the
file is a valid value of it, so an enum can get new variants at its end: [`view`][view] gives the
conditions.

### More from one buffer

A clone is cheap enough to keep for undo, and any part of a tree can become a region of its own:

```rust
use nearest::{Near, Region, flat};

#[flat]
struct Module { funcs: Near<[Func]> }

#[flat]
struct Func { id: u32, code: Near<[u32]> }

let funcs = (0..4).map(|id| Func::new(id, [3, 1, 2]));
let mut module = Region::new(Module::new(Near::from_iter(funcs)));

// To undo an edit, keep a clone from before it.
let before = module.clone();
module.edit().funcs().at(0).code().push(4);
module = before;
assert_eq!(module.funcs[0].code[..], [3, 1, 2]);

// Copy one function out, edit it there and put it back.
let mut func: Region<Func> = Region::new(&module.funcs[2]);
func.edit().code().push(4);
module.edit().funcs().at(2).set(&*func);
assert_eq!(module.funcs[2].code[..], [3, 1, 2, 4]);

// Compact copies of the same value have the same bytes, whatever edits made it: a key for a cache.
let key = |func: &Func| Region::new(func).as_bytes().unwrap().to_vec();
assert_eq!(key(&module.funcs[2]), key(&Region::new(Func::new(2, [3, 1, 2, 4]))));
```

### Going further

- [`#[flat]`][flat] makes a struct or an enum storable. Its page lists what it generates.
- [`Near<T>`][Near] is a pointer, `Near<[T]>` a list and `Near<str>` a string.
  [`Near::from_iter`][from_iter] takes the items of any iterator, so a parser builds a region in one
  pass.
- `Option<T>` holds any stored type, and [`option`][option] builds one that holds a pointer. An
  `Option<Near<T>>` is the size of a `Near<T>`.
- [`Offset`][Offset] is the integer that a `Near` holds. The default `i32` reaches 2 GiB, `i16`
  makes pointers of 2 bytes and `i64` pointers of 8. With the offsets and the numbers of a fixed
  byte order, the bytes are the same on every machine.
- [`Edit<T>`][Edit] is the handle of a place that holds a `T`, and [`Old<T>`][Old] a value that left
  its place.
- [`Storage`][Storage] is the memory of a region: a block of any allocator, an array on the stack,
  or a slice of your own. Without the default feature `alloc`, `nearest` needs no allocator.
- [`Flat`][Flat trait], [`Emit<T>`][Emit] and [`Handle<T>`][Handle] are the traits for generic code:
  what can be stored, what can be written as a `T`, and what every handle does. Implement `Emit` for
  a builder of your own, such as a parser of a nested format: [`json.rs`][json] does.
- The rules of a file format go on its types, and loading checks them: a magic number is a field
  `u32lec<0x3152_4950>`, a version has `#[pun(valid(1))]`, and `#[pun(assert(first <= last))]` holds
  between two fields. [`#[flat]`][flat] has the rules, and [`ir.rs`][ir] declares a
  whole format so.
- The feature `serde` makes a region `Serialize` and `Deserialize`, as its bytes.

The [examples] are longer programs. Beside [those above](#what-its-good-for), [`expr.rs`][expr]
simplifies expressions, and [`ir.rs`][ir] loads the code of a small language from a file and runs it
in place.

## When to use `nearest`

`nearest` fits a tree of values that you copy or save as a whole, and rewrite in between. When you
mostly read one saved format, look at [`rkyv`][rkyv] too, which has more types, such as hash maps.
When you need an arena and no copies of it, look at [`bumpalo`][bumpalo].

One buffer has its price:

- Each value has one pointer to it. For a graph, keep the nodes in a list and store their indices,
  as [`inline.rs`][inline] does.
- An edit frees nothing until you compact the region, which takes 38 µs for the function above.
- An edit that takes many lists apart isn't faster than with `Vec`s. To split each block of that
  function and add a copy of another one, `inline` in [the benchmarks][bench], takes 32 µs with
  both, and 12 µs with `Vec`s in mimalloc.
- A stored type owns no other memory and has no destructor, so a `String`, a `Vec` or a reference
  can't be stored ([`Flat`][Flat trait]).
- A region holds at most what its pointers reach, almost 2 GiB by default.

## The numbers

The times are from Linux on an Intel Xeon Platinum 8573C, with the allocator of glibc, in December
2026. [`region.rs`][bench] measures them, on both sides, with
`cargo bench --bench region -- "beside vecs|table of 1M|bump every op"`, and
[`memory.rs`][memory] counts the memory. Loading the region of the table from bytes takes 30 µs,
with its check. Changing every instruction through its handle, without `pin`, takes 12 µs.

A faster allocator helps the `Vec`s. With mimalloc they take 55 µs to build and 80 µs to clone, and
the region takes 35 µs and 6.1 µs.

An AMD EPYC 7763 with glibc builds the region in 33 µs and the `Vec`s in 326 µs, and clones them in
7.1 µs and 343 µs.

## Safety and testing

A crate that uses `nearest`, `#[flat]` included, can keep `#![forbid(unsafe_code)]`. Inside,
`nearest` is `unsafe` code. Its [specification][spec] states each invariant that this code relies on
and what upholds it. The tests run under Miri, on 32-bit and big-endian targets as well. If you find
a soundness bug, please [open an issue][issues].

## License

Licensed under either of [Apache License, Version 2.0][apache] or [MIT license][mit] at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
`nearest` by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any
additional terms or conditions.

[Region]: https://docs.rs/nearest/latest/nearest/struct.Region.html
[Near]: https://docs.rs/nearest/latest/nearest/struct.Near.html
[Edit]: https://docs.rs/nearest/latest/nearest/type.Edit.html
[Old]: https://docs.rs/nearest/latest/nearest/struct.Old.html
[pin]: https://docs.rs/nearest/latest/nearest/struct.Place.html#method.pin
[view]: https://docs.rs/nearest/latest/nearest/fn.view.html
[from_iter]: https://docs.rs/nearest/latest/nearest/struct.Near.html#method.from_iter
[from_bytes]: https://docs.rs/nearest/latest/nearest/struct.Region.html#method.from_bytes
[as_bytes]: https://docs.rs/nearest/latest/nearest/struct.Region.html#method.as_bytes
[flat]: https://docs.rs/nearest/latest/nearest/attr.flat.html
[Offset]: https://docs.rs/nearest/latest/nearest/trait.Offset.html
[Storage]: https://docs.rs/nearest/latest/nearest/trait.Storage.html
[Flat trait]: https://docs.rs/nearest/latest/nearest/trait.Flat.html
[Emit]: https://docs.rs/nearest/latest/nearest/trait.Emit.html
[option]: https://docs.rs/nearest/latest/nearest/fn.option.html
[Handle]: https://docs.rs/nearest/latest/nearest/trait.Handle.html
[puns]: https://docs.rs/puns
[examples]: https://github.com/uael/nearest/tree/main/nearest/examples
[expr]: https://github.com/uael/nearest/blob/main/nearest/examples/expr.rs
[passes]: https://github.com/uael/nearest/blob/main/nearest/examples/passes.rs
[inline]: https://github.com/uael/nearest/blob/main/nearest/examples/inline.rs
[ir]: https://github.com/uael/nearest/blob/main/nearest/examples/ir.rs
[gatt]: https://github.com/uael/nearest/blob/main/nearest/examples/gatt.rs
[json]: https://github.com/uael/nearest/blob/main/nearest/examples/json.rs
[index]: https://github.com/uael/nearest/blob/main/nearest/examples/index.rs
[index c]: https://github.com/uael/nearest/blob/main/nearest/examples/index.c
[bench]: https://github.com/uael/nearest/blob/main/nearest/benches/region.rs
[memory]: https://github.com/uael/nearest/blob/main/nearest/tests/memory.rs
[spec]: https://github.com/uael/nearest/blob/main/nearest/CLAUDE.md
[issues]: https://github.com/uael/nearest/issues
[apache]: https://github.com/uael/nearest/blob/main/LICENSE-APACHE
[mit]: https://github.com/uael/nearest/blob/main/LICENSE-MIT
[rkyv]: https://crates.io/crates/rkyv
[bumpalo]: https://crates.io/crates/bumpalo
