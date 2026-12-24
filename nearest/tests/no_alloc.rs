//! Arrays and slices need no heap: these tests also run with the library built without
//! `alloc`, `cargo test -p nearest --no-default-features --test no_alloc`.

use core::{mem::MaybeUninit, pin::Pin};

use nearest::{Error, Near, Region, Word, flat};

/// `n` bytes of any content, as words.
fn words(n: usize) -> Vec<MaybeUninit<Word>> {
  vec![MaybeUninit::uninit(); n / size_of::<Word>()]
}

#[flat]
#[derive(Debug, PartialEq)]
struct Msg {
  id: u32,
  body: Near<str>,
  tags: Near<[u16]>,
}

#[flat]
#[derive(Debug, PartialEq)]
enum Expr {
  Lit(i64),
  Add(Near<Expr>, Near<Expr>),
}

#[test]
fn build_edit_move_and_load() {
  let mut r = Region::new_in(Msg::new(1, "hi", [1, 2]), [MaybeUninit::<Word>::uninit(); 16]);
  let m = r.edit();
  m.body().set("hello");
  m.tags().push(3);
  let mut pinned: Pin<&mut Msg> = m.pin();
  let MsgPin { id, .. } = pinned.as_mut().project();
  *id.get_mut() = 2;
  let moved = r;
  assert_eq!((moved.id, &*moved.body, &moved.tags[..]), (2, "hello", &[1, 2, 3][..]));
  let mut other = words(128);
  let copy = Region::new_in(&*moved, &mut other[..]);
  let image = copy.as_bytes().unwrap();
  assert_eq!(nearest::view::<Msg>(image), Ok(&*moved));
  let mut small = words(64);
  let loaded = Region::<Msg, _>::from_bytes_in(image, &mut small[..]);
  assert_eq!(*loaded.unwrap(), *moved);
  // A valid image larger than the buffer is an error, not a panic.
  let tiny = [MaybeUninit::<Word>::uninit(); 4];
  assert_eq!(Region::<Msg, _>::from_bytes_in(image, tiny).err(), Some(Error::Alloc));
  let build = std::panic::AssertUnwindSafe(|| {
    let _ = Region::new_in(&*moved, tiny);
  });
  assert!(std::panic::catch_unwind(build).is_err());
}

/// A list at the end of a storage that does not grow takes all of it.
#[test]
fn a_list_fills_the_storage() {
  let mut r = Region::<Near<[u8], i16>, _>::new_in((), [MaybeUninit::<Word>::uninit(); 4]);
  let bytes = 4 * size_of::<Word>();
  let room = u8::try_from(bytes - 3 * size_of::<i16>()).unwrap();
  for i in 0..room {
    r.edit().push(i);
  }
  assert_eq!(r.byte_len(), bytes);
  let more = std::panic::AssertUnwindSafe(|| {
    r.edit().push(room);
  });
  assert!(std::panic::catch_unwind(more).is_err());
  assert!(r.iter().copied().eq(0..room));
}

/// As aligned as a stored type may be, on every target: more than a `u64` on `i686`.
#[flat]
#[repr(C, align(8))]
#[derive(Debug, PartialEq, Clone, Copy)]
struct Aligned(u64);

#[flat]
#[derive(Debug, PartialEq)]
struct Table {
  id: u8,
  one: Near<Aligned>,
  more: Near<[Aligned]>,
}

/// Every reference into an array and into a slice is aligned, which Miri checks.
#[test]
fn an_array_and_a_slice_are_aligned_to_8() {
  for id in 0..8 {
    let table = Table::new(id, Aligned(1), [Aligned(2), Aligned(3)]);
    let array = Region::new_in(table, [MaybeUninit::<Word>::uninit(); 8]);
    let mut buffer = words(64);
    let slice = Region::new_in(&*array, &mut buffer[..]);
    for bytes in [array.as_bytes().unwrap(), slice.as_bytes().unwrap()] {
      assert!(bytes.as_ptr().addr().is_multiple_of(8));
      let read = nearest::view::<Table>(bytes).unwrap();
      assert_eq!(
        (read.id, *read.one, &read.more[..]),
        (id, Aligned(1), &[Aligned(2), Aligned(3)][..])
      );
    }
  }
}

/// Under Miri everything below is eight times smaller: the same paths, in seconds rather than
/// minutes (the time that Miri reports is not the one that passes).
const SCALE: usize = if cfg!(miri) { 8 } else { 1 };

/// The buffer of the deep sums, and so their largest image.
const SIZE: usize = (1 << 14) / SCALE;

/// The terms of a deep sum: its image nearly fills `SIZE`.
const DEPTH: usize = 500 / SCALE;

/// A left-deep sum of `depth` terms, copied into `bytes`: checking it keeps about `depth` pointers
/// waiting.
fn sum(depth: usize, bytes: &mut [MaybeUninit<Word>]) -> Region<Expr, &mut [MaybeUninit<Word>]> {
  // Each term leaves the sum it wraps behind: four times the image is room enough.
  let mut room = words(4 * SIZE);
  let mut r = Region::new_in(Expr::Lit(0), &mut room[..]);
  for i in 1..=depth {
    r.edit().update(|old| Expr::add(old, Expr::Lit(i64::try_from(i).unwrap())));
  }
  Region::new_in(&*r, bytes)
}

/// Checking takes no memory from the caller, and does not recurse with the depth of the data: a
/// deep sum, which keeps about `DEPTH` pointers waiting, is checked within the frames of the check.
#[test]
fn checking_takes_no_memory_from_the_caller() {
  let mut bytes = words(SIZE);
  let deep = sum(DEPTH, &mut bytes);
  let image = deep.as_bytes().unwrap();
  assert!(image.len() > SIZE / 2);
  assert_eq!(nearest::view::<Expr>(image), Ok(&*deep));
  let mut again = words(SIZE);
  assert_eq!(*Region::<Expr, _>::from_bytes_in(image, &mut again[..]).unwrap(), *deep);
  let cut = &image[..image.len() - 16];
  assert!(matches!(nearest::view::<Expr>(cut), Err(Error::Invalid(_))));
  let mut again = words(SIZE);
  assert!(matches!(Region::<Expr, _>::from_bytes_in(cut, &mut again[..]), Err(Error::Invalid(_))));
}
