//! A JSON document, parsed in one pass.
//!
//! A value of JSON holds values, so the parser of one calls itself. Here it is a builder,
//! [`Value`]: the region writes it where the value belongs, and it reads the text then. So nothing is
//! kept beside the region, but for a string with escapes, and the document is as compact as a copy.
//!
//! ```sh
//! cargo run --example json
//! ```

use std::{borrow::Cow, cell::Cell, error::Error, fmt, iter};

use nearest::{Emit, Near, Region, Slot, flat, view};

#[flat]
#[derive(Debug, PartialEq)]
enum Json {
  Null,
  Bool(bool),
  Number(f64),
  String(Near<str>),
  Array(Near<[Json]>),
  Object(Near<[Member]>),
}

#[flat]
#[derive(Debug, PartialEq)]
struct Member {
  key: Near<str>,
  value: Json,
}

impl Json {
  /// The value of the first member called `key`, if this is an object that has one.
  fn get(&self, key: &str) -> Option<&Self> {
    let Self::Object(members) = self else { return None };
    members.iter().find(|m| *m.key == *key).map(|m| &m.value)
  }
}

/// How many values can stand in one another: each one takes a call of the parser.
const DEPTH: u32 = 32;

/// Parses a text that holds one value.
fn parse(text: &str) -> Result<Region<Json>, Invalid> {
  let input = Input { text, at: Cell::new(0), invalid: Cell::new(None) };
  let doc = Region::new(Value { input: &input, depth: DEPTH });
  input.expect(input.skip_space().is_empty());
  input.invalid.get().map_or(Ok(doc), Err)
}

/// The text is not JSON, or its values stand in one another more than [`DEPTH`] times.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Invalid {
  at: usize,
}

impl fmt::Display for Invalid {
  fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
    write!(f, "invalid JSON at byte {}", self.at)
  }
}

impl Error for Invalid {}

/// The text, and the position that it is read at. The builders of a list and of its items are alive
/// at once, so they share it, and what changes is in a `Cell`.
struct Input<'t> {
  text: &'t str,
  at: Cell<usize>,
  invalid: Cell<Option<Invalid>>,
}

impl<'t> Input<'t> {
  fn rest(&self) -> &'t str {
    &self.text[self.at.get()..]
  }

  fn skip(&self, n: usize) {
    self.at.update(|at| at + n);
  }

  fn skip_space(&self) -> &'t str {
    let rest = self.rest();
    self.skip(rest.len() - rest.trim_start_matches([' ', '\n', '\r', '\t']).len());
    self.rest()
  }

  /// Skips `token`, if it is next.
  fn take(&self, token: &str) -> bool {
    let is = self.rest().starts_with(token);
    self.skip(if is { token.len() } else { 0 });
    is
  }

  /// The same, after white space.
  fn token(&self, token: &str) -> bool {
    self.skip_space();
    self.take(token)
  }

  /// Keeps the first position where the text was not valid, and ends it there, which ends each list.
  fn expect(&self, valid: bool) {
    if !valid {
      let at = self.at.replace(self.text.len());
      if self.invalid.get().is_none() {
        self.invalid.set(Some(Invalid { at }));
      }
    }
  }

  /// Calls `item` for each item of a list, up to `close`.
  fn items<T>(&self, close: &str, item: impl Fn() -> T) -> impl Iterator<Item = T> {
    let mut first = true;
    iter::from_fn(move || {
      let ends = self.token(close);
      self.expect(ends || first || self.token(","));
      first = false;
      (!ends && self.invalid.get().is_none()).then(&item)
    })
  }

  fn digits(&self) -> bool {
    let n = self.rest().bytes().take_while(u8::is_ascii_digit).count();
    self.skip(n);
    n > 0
  }

  /// A number. The `parse` of an `f64` takes more than JSON has, such as `.5` and `inf`.
  fn number(&self) -> f64 {
    let from = self.at.get();
    self.take("-");
    self.expect(self.take("0") || self.digits());
    self.expect(!self.take(".") || self.digits());
    if self.take("e") || self.take("E") {
      let _sign = self.take("-") || self.take("+");
      self.expect(self.digits());
    }
    self.text[from..self.at.get()].parse().unwrap_or(f64::NAN)
  }

  /// A string, after its first quote: a part of the text, unless it has escapes.
  fn string(&self) -> Str<'t> {
    let mut text = Cow::Borrowed("");
    loop {
      let rest = self.rest();
      let end = rest.find(|c| matches!(c, '"' | '\\') || c < ' ').unwrap_or(rest.len());
      text += &rest[..end];
      self.skip(end);
      if self.take("\\") {
        let c = self.escape();
        self.expect(c.is_some());
        text.to_mut().extend(c);
      } else {
        self.expect(self.take("\""));
        return Str(text);
      }
    }
  }

  /// The character of an escape, after its backslash.
  fn escape(&self) -> Option<char> {
    let c = self.rest().chars().next()?;
    self.skip(c.len_utf8());
    Some(match c {
      '"' | '\\' | '/' => c,
      'b' => '\x08',
      'f' => '\x0c',
      'n' => '\n',
      'r' => '\r',
      't' => '\t',
      'u' => {
        let first = self.hex()?;
        // A character past `ffff` is written as two halves.
        let half = (0xd800..0xdc00).contains(&first) && self.take("\\u");
        let second = if half { Some(self.hex()?) } else { None };
        char::decode_utf16(iter::once(first).chain(second)).next()?.ok()?
      }
      _ => return None,
    })
  }

  fn hex(&self) -> Option<u16> {
    let digits = self.rest().get(..4).filter(|d| d.bytes().all(|b| b.is_ascii_hexdigit()))?;
    self.skip(4);
    u16::from_str_radix(digits, 16).ok()
  }
}

/// A string, read before the region writes it. As a builder of its own it can be one that owns its
/// text, which a `&str` cannot.
struct Str<'t>(Cow<'t, str>);

impl Emit<Near<str>> for Str<'_> {
  fn emit<S: Slot<Near<str>>>(self, slot: S) -> S::Written {
    (&*self.0).emit(slot)
  }
}

/// The next value of the text, read when the region writes it. `depth` more can stand in it.
struct Value<'i, 't> {
  input: &'i Input<'t>,
  depth: u32,
}

impl Emit<Json> for Value<'_, '_> {
  fn emit<S: Slot<Json>>(self, slot: S) -> S::Written {
    let Self { input, depth } = self;
    let inner = || Value { input, depth: depth - 1 };
    match input.skip_space().bytes().next() {
      Some(b'"') => {
        input.skip(1);
        Json::string(input.string()).emit(slot)
      }
      Some(b'[') if depth > 0 => {
        input.skip(1);
        Json::array(Near::from_iter(input.items("]", inner))).emit(slot)
      }
      Some(b'{') if depth > 0 => {
        input.skip(1);
        let member = || {
          input.expect(input.token("\""));
          let key = input.string();
          input.expect(input.token(":"));
          Member::new(key, inner())
        };
        Json::object(Near::from_iter(input.items("}", member))).emit(slot)
      }
      Some(b'-' | b'0'..=b'9') => Json::Number(input.number()).emit(slot),
      _ if input.take("true") => Json::Bool(true).emit(slot),
      _ if input.take("false") => Json::Bool(false).emit(slot),
      _ => {
        input.expect(input.take("null"));
        Json::Null.emit(slot)
      }
    }
  }
}

fn main() -> Result<(), Box<dyn Error>> {
  let text = r#"{
    "name": "L\u0061\u006dp \u2b50", "price": 49.5, "sold": false, "parent": null,
    "sizes": [[10, 20], [], [12, 24, 36]],
    "tags": ["desk", "a \"b\" \ud83d\udca1"]
  }"#;
  let mut doc = parse(text)?;
  assert_eq!(doc.get("name"), Some(&*Region::new(Json::string("Lamp ⭐"))));
  assert_eq!(doc.get("tags"), Some(&*parse(r#"["desk", "a \"b\" 💡"]"#)?));
  assert_eq!(doc.get("price"), Some(&Json::Number(49.5)));

  // Each value stands after the one that leads to it: the bytes load as they are, without a copy.
  let bytes = doc.as_bytes().ok_or("a value has padding")?;
  assert_eq!(view::<Json>(bytes)?, &*doc);
  assert_eq!(bytes.len(), Region::new(&*doc).byte_len());

  // An edit takes a text too.
  if let JsonMut::Object(members) = doc.edit().as_mut() {
    let extra = parse(r#"{"stock": {"paris": 3}}"#)?;
    let Json::Object(extra) = &*extra else { unreachable!() };
    members.retain(|m| *m.key != *"parent");
    members.extend(extra.iter());
  }
  let stock = doc.get("stock").and_then(|stock| stock.get("paris"));
  assert_eq!((stock, doc.get("parent")), (Some(&Json::Number(3.0)), None));

  for (text, at) in [
    ("", 0),
    ("[1,]", 3),
    ("[1 2]", 3),
    ("{\"a\" 1}", 5),
    ("01", 1),
    ("1.", 2),
    ("\"\\x\"", 3),
    ("\"\\u+041\"", 3),
    ("\"\\ud83d\"", 7),
    ("\"\t\"", 1),
    ("[", 1),
    ("tru", 0),
    ("1 2", 2),
  ] {
    assert_eq!(parse(text).err(), Some(Invalid { at }), "{text}");
  }
  let deep = |n: u32| "[".repeat(n as usize) + &"]".repeat(n as usize);
  assert!(parse(&deep(DEPTH)).is_ok() && parse(&deep(DEPTH + 1)).is_err());
  println!("{} bytes of JSON in {} bytes", text.len(), doc.byte_len());
  Ok(())
}
