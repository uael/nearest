# nearest

[![CI](https://github.com/uael/nearest/workflows/CI/badge.svg)](https://github.com/uael/nearest/actions)
[![docs.rs](https://img.shields.io/docsrs/nearest)](https://docs.rs/nearest)
[![crates.io](https://img.shields.io/crates/v/nearest)](https://crates.io/crates/nearest)
[![license](https://img.shields.io/crates/l/nearest)](#license)

**Self-relative pointers in one buffer. Clone is `memcpy`.**

- [Overview](#overview)
  - [Rewriting a tree](#rewriting-a-tree)
  - [Borrowing several fields at once](#borrowing-several-fields-at-once)
  - [Saving and loading](#saving-and-loading)
  - [Going further](#going-further)
- [When to use `nearest`](#when-to-use-nearest)
- [Safety and testing](#safety-and-testing)
- [License](#license)

## Overview

A [`Region<T>`][Region] keeps a `T` and everything it points to in one buffer. Its pointers are
[`Near<T>`][Near]s: 4 bytes that hold the distance from the pointer to its pointee, instead of an
address. The bytes mean the same wherever the buffer is, so cloning a region is one `memcpy`, and
its bytes can be written to a file and read back without parsing. Reading is plain Rust, since a
region dereferences to a `&T` and a `Near` works like a `Box`:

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

### Saving and loading

A region is saved as its bytes. [`view`][view] reads them where they are, such as in a memory-mapped
file, and [`Region::from_bytes`][from_bytes] copies them into a region that you can edit. Both check
every value and every pointer first, and give an error for bytes that are not valid. They hold no
checksum, so a number that turned into another one goes unnoticed:

```rust
use nearest::{Near, Region, flat, puns::num::{i32le, u16le, u32le}};

// With these pointers and numbers, which are little-endian on every machine, so is the file.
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
copied first. The check is the one of [`puns`][puns]. It looks at values, not at a version number,
so a new version of a type reads the old files whose values it still has. An enum can get new
variants at its end: [`view`][view] says when its old files still load.

### Going further

- [`#[flat]`][flat] makes a struct or an enum storable. Its page lists what it generates.
- [`Near<T>`][Near] is a pointer, `Near<[T]>` a list and `Near<str>` a string. An
  `Option<Near<T>>` is the size of a `Near<T>`, and [`option`][option] builds one.
  [`Near::from_iter`][from_iter] takes the items of any iterator, so a parser builds a region in one
  pass.
- [`Offset`][Offset] is the integer that a `Near` holds. The default `i32` reaches 2 GiB, `i16`
  makes pointers of 2 bytes and `i64` pointers of 8. With the offsets and the numbers of a fixed
  byte order, the bytes are the same on every machine.
- [`Edit<T>`][Edit] is the handle of a place that holds a `T`, and [`Old<T>`][Old] a value that left
  its place.
- [`Storage`][Storage] is the memory of a region: a block of any allocator, an array on the stack,
  or a slice of your own. Without the default feature `alloc`, `nearest` needs no allocator.
- [`Flat`][Flat trait], [`Emit<T>`][Emit] and [`Handle<T>`][Handle] are the traits for generic code:
  what can be stored, what can be written as a `T`, and what every handle does. Implement `Emit` for a
  builder of your own, such as the parser of a language whose values stand in one another.
- The feature `serde` makes a region `Serialize` and `Deserialize`, as its bytes.

The repository has six longer [examples]: [`expr.rs`][expr] simplifies expressions,
[`passes.rs`][passes] folds constants and removes dead code in a small compiler,
[`inline.rs`][inline] puts the body of a function in place of a call to it, in a graph of blocks,
[`ir.rs`][ir] loads the code of a small language from a file and runs it in place,
[`json.rs`][json] parses JSON in one pass, and [`gatt.rs`][gatt] keeps the attributes of a Bluetooth
device in an array, without a heap.

## When to use `nearest`

`nearest` fits a tree of values that you copy or save as a whole, and rewrite in between: the code
of a function in a compiler, a document, or an index that a program maps into memory. When you
mostly read one saved format, look at [`rkyv`][rkyv] too, which has more types, such as hash maps.
When you need an arena and no copies of it, look at [`bumpalo`][bumpalo].

This is what a function of 10,000 instructions costs, with three arguments each, beside the same one
made of `Vec`s:

| | `Region` | `Vec`s |
|---|---|---|
| Build and drop it | 21 µs | 285 µs |
| Clone it and drop the clone | 2.2 µs | 316 µs |
| Read every argument | 10.7 µs | 9.3 µs |
| Change every instruction | 1.6 µs | 3.0 µs |

It takes 26 µs to compact the region, and 18 µs to load it from bytes with every check. These are
times on Linux, with the allocator of glibc and an AMD EPYC 9V45, in December 2026.
`cargo bench --bench region -- "beside vecs"` measures them.

Some limits come with one buffer:

- Each value has one pointer to it. For a graph, keep the nodes in a list and store their indices.
- An edit frees nothing until you compact the region.
- A stored type owns no other memory and has no destructor, so a `String`, a `Vec` or a reference
  can't be stored ([`Flat`][Flat trait]).
- A region holds at most what its pointers reach, almost 2 GiB by default.

## Safety and testing

`nearest` is built on `unsafe` code so that yours doesn't have to be: a crate that uses it,
`#[flat]` included, can keep `#![forbid(unsafe_code)]`. The [specification][spec] states each
invariant that this code relies on and what upholds it. The tests run under Miri, on 32-bit and
big-endian targets as well. If you find a soundness bug, please [open an issue][issues].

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
[spec]: https://github.com/uael/nearest/blob/main/nearest/CLAUDE.md
[issues]: https://github.com/uael/nearest/issues
[apache]: https://github.com/uael/nearest/blob/main/LICENSE-APACHE
[mit]: https://github.com/uael/nearest/blob/main/LICENSE-MIT
[rkyv]: https://crates.io/crates/rkyv
[bumpalo]: https://crates.io/crates/bumpalo
