//! A search index in a file: one program writes it, and others read it where it is, mapped into
//! memory or held in the executable.
//!
//! Nothing is parsed and nothing is copied. A search reads the words that it compares, however long
//! the file is. Its numbers and pointers are little-endian on every machine, and so is the file.
//! `index.c` reads the same file, without a library.

use std::{
  collections::{BTreeMap, BTreeSet},
  env,
  error::Error,
  fs, process,
};

use memmap2::Mmap;
use nearest::{
  Near, Region, flat,
  puns::num::{i32le, u32le},
  view,
};

/// The words of a text, in their order.
#[flat]
#[derive(Debug, PartialEq)]
struct Index {
  words: Near<[Word], i32le>,
}

/// A word, and the numbers of the lines that hold it.
#[flat]
#[derive(Debug, PartialEq)]
struct Word {
  text: Near<str, i32le>,
  lines: Near<[u32le], i32le>,
}

impl Index {
  fn of(text: &str) -> Region<Self> {
    let mut words = BTreeMap::<_, BTreeSet<_>>::new();
    for (line, number) in text.lines().zip(1..) {
      for word in line.split_whitespace() {
        words.entry(word).or_default().insert(number);
      }
    }
    let words = words
      .into_iter()
      .map(|(word, lines)| Word::new(word, Near::from_iter(lines.into_iter().map(u32le::new))));
    Region::new(Self::new(Near::from_iter(words)))
  }

  /// The lines that hold `word`.
  fn find(&self, word: &str) -> Vec<u32> {
    let found = self.words.binary_search_by(|entry| (*entry.text).cmp(word));
    found.map_or(vec![], |at| self.words[at].lines.iter().map(|line| line.get()).collect())
  }
}

const TEXT: &str = "\
the bytes of a region
mean the same at any address
so a file of them is a value";

/// Bytes at a multiple of 8, as a region has them, where `include_bytes!` alone may have any
/// address.
#[repr(C, align(8))]
struct Aligned<B: ?Sized>(B);

/// The index of `TEXT`, in the executable.
static BUILT_IN: &Aligned<[u8]> = &Aligned(*include_bytes!("index.bin"));

fn main() -> Result<(), Box<dyn Error>> {
  let index = Index::of(TEXT);
  let path = env::temp_dir().join(format!("nearest-index-{}.bin", process::id()));
  fs::write(&path, index.as_bytes().expect("a region that no edit changed"))?;

  // The system reads the pages of the file that a search touches, and shares them between the
  // programs that map it.
  let file = fs::File::open(&path)?;
  // SAFETY: nothing changes the file, which is this process's own.
  let map = unsafe { Mmap::map(&file)? };
  let mapped: &Index = view(&map)?;
  assert_eq!(mapped.find("of"), [1, 3]);
  assert_eq!(mapped.find("address"), [2]);
  assert_eq!(mapped.find("pointer"), [0; 0]);

  // `'static`, and ready when the program starts.
  let built_in: &'static Index = view(&BUILT_IN.0)?;
  assert_eq!(built_in, mapped, "`index.bin` is not of this text: copy {} there", path.display());

  println!(
    "{} words in {} bytes: \"a\" is on lines {:?}",
    mapped.words.len(),
    map.len(),
    mapped.find("a")
  );
  fs::remove_file(path)?;
  Ok(())
}
