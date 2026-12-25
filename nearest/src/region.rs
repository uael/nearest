#[cfg(feature = "alloc")]
use alloc::alloc::Global;
#[cfg(feature = "serde")]
use alloc::vec::Vec;
use core::{fmt, marker::PhantomData, ops::Deref, slice};

#[cfg(feature = "alloc")]
use crate::Buf;
use crate::{
  Emit, Error, Flat, Storage,
  bump::{Bump, Sink},
  emit::Blank,
  flat::{fits, limit},
};

/// A value and everything it points to, in one buffer.
///
/// It dereferences to the `T`, which is at byte 0. [`edit`](Self::edit) changes it in place,
/// `clone` copies it with one `memcpy`, and [`as_bytes`](Self::as_bytes) and
/// [`from_bytes`](Self::from_bytes) save and load it.
///
/// The bytes are those of the [`Storage`] `S`, by default a block of the global allocator, which
/// grows as the region needs. [`new_in`](Self::new_in) and [`from_bytes_in`](Self::from_bytes_in)
/// make a region in another storage, such as an array on the stack. A region holds at most what the
/// pointers of its root reach, almost 2 GiB by default (see [`Offset`](crate::Offset#width)).
///
/// # The `serde` feature
///
/// With the feature `serde`, a region is `Serialize` and `Deserialize`, as its bytes. It writes
/// them with `serialize_bytes`: those of [`as_bytes`](Self::as_bytes) if they load back, or else
/// those of a copy, and it gives an error if these do not load either. The bytes of an edited
/// region can still hold what the edits left behind, such as a text that was replaced: serialize
/// `Region::new(&*region)` to leave it out. The feature turns on `alloc`, because the copy, and a
/// sequence of bytes that is read, need the heap. Reading checks the bytes as
/// [`from_bytes_in`](Self::from_bytes_in) does, in any storage with a `Default`, and an [`Error`]
/// becomes the error of the format. A format without bytes, such as JSON, gets a sequence of
/// numbers.
///
/// The bytes have the layout of the target, and its byte order unless the types fix one (see
/// [`Offset`](crate::Offset#byte-order)). The compiler chooses the layout of an `Option`, except
/// that of a pointer or of a `NonZero`, and another version of Rust may change it.
///
/// ```
/// # #[cfg(feature = "serde")] {
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// #[derive(Debug, PartialEq)]
/// struct Msg { id: u32, body: Near<str> }
///
/// let r = Region::new(Msg::new(1, "hi"));
/// let json = serde_json::to_string(&r).unwrap();
/// let back: Region<Msg> = serde_json::from_str(&json).unwrap();
/// assert_eq!(back, r);
/// // Bytes that are not a `Msg` are an error of the format.
/// assert!(serde_json::from_str::<Region<Msg>>("[1, 2, 3]").is_err());
/// # }
/// ```
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// #[derive(Debug, PartialEq)]
/// struct Tree { value: u32, children: Near<[Tree]> }
///
/// let r = Region::new(Tree::new(1, [Tree::new(2, ()), Tree::new(3, ())]));
/// let copy = r.clone();
/// assert_eq!(copy.children.iter().map(|c| c.value).sum::<u32>(), 5);
/// assert_eq!(copy, r);
/// ```
pub struct Region<
  T,
  #[cfg(feature = "alloc")] S: Storage = Buf<Global>,
  #[cfg(not(feature = "alloc"))] S: Storage,
> {
  bump: Bump<S>,
  _t: PhantomData<T>,
}

#[cfg(feature = "alloc")]
impl<T: Flat> Region<T> {
  /// Builds a region that holds `value`, on the heap.
  ///
  /// `value` is anything that can be written as a `T` (see [`Emit`](crate::Emit)), such as a value,
  /// or what a constructor of a `#[flat]` type returns. A `&T` is copied with everything it points
  /// to, and nothing else, so `Region::new(&*region)` compacts a region. Such a copy goes one call
  /// deeper with each pointer on its way, as the `Clone` of a `Box` does, so very deep data can
  /// overflow the stack. [`clone`](Self::clone) copies all bytes at once, at any depth.
  ///
  /// # Panics
  ///
  /// If the value needs more bytes than the pointers of a `T` reach (see
  /// [`Offset`](crate::Offset#width)), or than the allocator gives.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// enum Expr { Lit(i64), Add(Near<Expr>, Near<Expr>) }
  ///
  /// let mut r = Region::new(Expr::add(Expr::Lit(1), Expr::Lit(2)));
  /// assert!(matches!(&*r, Expr::Add(a, _) if matches!(**a, Expr::Lit(1))));
  /// // The copy leaves out the sum, which nothing reaches any more.
  /// r.edit().set(Expr::Lit(3));
  /// let compact = Region::new(&*r);
  /// assert!(matches!(&*compact, Expr::Lit(3)));
  /// assert!(compact.byte_len() < r.byte_len());
  /// ```
  pub fn new(value: impl Emit<T>) -> Self {
    Self::new_in(value, Buf::new(Global))
  }

  /// Loads a region from the bytes of one, on the heap.
  ///
  /// This is [`from_bytes_in`](Self::from_bytes_in) with the global allocator.
  ///
  /// # Errors
  ///
  /// As for [`from_bytes_in`](Self::from_bytes_in).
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
  /// let bytes = r.as_bytes().unwrap();
  /// let back = Region::<Msg>::from_bytes(bytes)?;
  /// assert_eq!((back.id, &*back.body), (1, "hi"));
  /// assert!(Region::<Msg>::from_bytes(&bytes[..bytes.len() - 1]).is_err());
  /// # Ok::<(), nearest::Error>(())
  /// ```
  pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
    Self::from_bytes_in(bytes, Buf::new(Global))
  }
}

impl<T: Flat, S: Storage> Region<T, S> {
  /// Builds a region that holds `value`, in `storage`.
  ///
  /// This is [`new`](Region::new) for any [`Storage`]. The region zeroes the bytes of the storage
  /// as it uses them, whatever they held.
  ///
  /// # Panics
  ///
  /// If the value needs more bytes than the pointers of a `T` reach, or than the storage gives.
  ///
  /// # Examples
  ///
  /// ```
  /// use core::mem::MaybeUninit;
  ///
  /// use nearest::{Near, Region, Word, flat};
  ///
  /// #[flat]
  /// struct Msg { id: u8, body: Near<str> }
  ///
  /// // 64 bytes in the region, on the stack.
  /// let mut r = Region::new_in(Msg::new(1, "hi"), [MaybeUninit::<Word>::uninit(); 8]);
  /// r.edit().body().set("hello");
  /// assert_eq!(&*r.body, "hello");
  /// ```
  pub fn new_in(value: impl Emit<T>, storage: S) -> Self {
    fits::<T>();
    let mut r = Self { bump: Bump::new(storage, limit::<T>()), _t: PhantomData };
    // SAFETY: the region is live during the call, and only reached through the sink.
    let mut sink = unsafe { Sink::new(r.bump.bind()) };
    let at = sink.alloc(size_of::<T>(), align_of::<T>(), 0);
    // SAFETY: `at` was just allocated for a `T`.
    unsafe { value.emit(Blank::new(&mut sink, at)) };
    r
  }

  /// Returns the handle of the root, to change the region in place.
  ///
  /// [`Edit`](crate::Edit) says what handles do. The region stays borrowed for the whole edit,
  /// which is the `'e` of every handle and of every [`Old`](crate::Old).
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Block { id: u32, insts: Near<[u8]>, name: Near<str> }
  ///
  /// let mut r = Region::new(Block::new(0, [1, 2, 3], "b0"));
  /// let b = r.edit();
  /// *b.id() = 7;
  /// b.insts().retain(|x| *x != 2);
  /// b.insts().push(4);
  /// b.name().set("entry");
  /// assert_eq!((r.id, &r.insts[..], &*r.name), (7, &[1, 3, 4][..], "entry"));
  /// ```
  pub fn edit(&mut self) -> T::Ref<'_, '_, S> {
    fits::<T>();
    let me = self.bump.bind();
    // SAFETY: the root is a `T` at byte 0, the region is borrowed for the edit, and every access
    // of the edit goes through `me`.
    T::reference(unsafe { T::edit(me, 0) })
  }

  /// Makes room for at least `bytes` more bytes.
  ///
  /// The storage does not grow again until the region uses more than that.
  ///
  /// # Panics
  ///
  /// If the region would exceed what the pointers of its root reach, or if the storage does not
  /// give the bytes.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Log { entries: Near<[u64]> }
  ///
  /// let mut r = Region::new(Log::new(()));
  /// r.reserve(4096);
  /// for i in 0..100 {
  ///   r.edit().entries().push(i);
  /// }
  /// assert_eq!(r.entries.len(), 100);
  /// ```
  pub fn reserve(&mut self, bytes: usize) {
    let end = self.bump.len().saturating_add(bytes);
    // SAFETY: the region is borrowed for the call, and nothing else borrows it.
    unsafe { Bump::grow(&raw mut self.bump, end, end) };
  }

  /// Returns the bytes in use, or `None` if some of them may be uninitialized.
  ///
  /// They hold the value, what it points to, and what edits left behind. Nothing is copied.
  ///
  /// To save a region that was edited, save a copy, `Region::new(&*region)`. It always has bytes,
  /// without what edits left behind, and they load back unless a value breaks a rule of its type
  /// (see [`flat`](macro@crate::flat#rules)) or the check stops at its limit (see
  /// [`view`](crate::view#errors)). Those of the edited region itself may not, for two reasons:
  ///
  /// - They are `None` after an edit gave out a `&mut` that reaches padding: `*e.field() = ..` for
  ///   a type with padding, such as an `Option<u32>`, a list of such a type as a slice, or a
  ///   [pinned view](crate::Place::pin) of a type with padding or pointers. An assignment through
  ///   it can leave the padding uninitialized, while [`set`](crate::Handle::set) writes it.
  /// - A loader wants the pointees in the order in which a copy writes them, and an edit can put
  ///   one out of this order. [`view`](crate::view) tells whether the bytes load.
  ///
  /// Copies of the same value have the same bytes, whatever edits made it, so these can stand for
  /// the value as the key of a cache, or be hashed.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Msg { id: u8, body: Near<str> }
  ///
  /// let mut r = Region::new(Msg::new(1, "hi"));
  /// let image = r.as_bytes().unwrap();
  /// assert_eq!(&*nearest::view::<Msg>(image)?.body, "hi"); // aligned as a region is
  /// r.edit().body().set("hello");
  /// let edited = r.as_bytes().unwrap(); // the old text is still there
  /// assert_eq!(&*nearest::view::<Msg>(edited)?.body, "hello");
  /// let copy = Region::new(&*r);
  /// assert!(copy.byte_len() < r.byte_len());
  /// assert_eq!(&*Region::<Msg>::from_bytes(copy.as_bytes().unwrap())?.body, "hello");
  /// # Ok::<(), nearest::Error>(())
  /// ```
  #[must_use]
  pub fn as_bytes(&self) -> Option<&[u8]> {
    // SAFETY: the bytes in use are in the block, initialized while `init` holds.
    self.bump.init.then(|| unsafe { slice::from_raw_parts(self.bump.base(), self.bump.len()) })
  }

  /// Loads a region from the bytes of one, in `storage`.
  ///
  /// The bytes are copied into the storage, from any address, and checked there as
  /// [`view`](crate::view) checks them. Nothing is rearranged, and edits append after them. The
  /// first element that is added to a loaded list moves the list to a new block, unless the bytes
  /// end with the list, because those after its elements may belong to another value.
  /// [`as_bytes`](Self::as_bytes) says which regions have bytes that load.
  ///
  /// # Errors
  ///
  /// - [`Error::Invalid`] with [`puns::Error::Size`] if `bytes` is shorter than a `T`, or longer
  ///   than what the pointers of a `T` reach. The storage is not asked for anything then.
  /// - [`Error::Alloc`] if the storage does not give the bytes.
  /// - [`Error::Invalid`] with what the check found, as [`view`](crate::view#errors) says.
  ///
  /// # Examples
  ///
  /// ```
  /// use core::mem::MaybeUninit;
  ///
  /// use nearest::{Near, Region, Word, flat};
  ///
  /// #[flat]
  /// struct Msg { id: u8, body: Near<str> }
  ///
  /// let saved = Region::new(Msg::new(1, "hi"));
  /// let bytes = saved.as_bytes().unwrap();
  ///
  /// // 64 bytes on the stack, which leaves room for edits.
  /// let storage = [MaybeUninit::<Word>::uninit(); 8];
  /// let mut msg = Region::<Msg, _>::from_bytes_in(bytes, storage)?;
  /// msg.edit().body().set("hello");
  /// assert_eq!((msg.id, &*msg.body), (1, "hello"));
  /// # Ok::<(), nearest::Error>(())
  /// ```
  pub fn from_bytes_in(bytes: &[u8], storage: S) -> Result<Self, Error> {
    fits::<T>();
    if bytes.len() < size_of::<T>() || bytes.len() > limit::<T>() {
      return Err(Error::Invalid(puns::Error::Size));
    }
    // SAFETY: `bytes` is not in a new block, and within the limit.
    let bump = unsafe { Bump::copy_of(storage, limit::<T>(), bytes.as_ptr(), bytes.len()) };
    let r = Self { bump: bump.ok_or(Error::Alloc)?, _t: PhantomData };
    // SAFETY: the bytes in use are the copy, initialized.
    let image = unsafe { slice::from_raw_parts(r.bump.base(), r.bump.len()) };
    crate::bytes::view_in::<T, S>(image)?;
    Ok(r)
  }

  /// Loads a region from bytes that are known to be valid, in `storage`.
  ///
  /// This is [`from_bytes_in`](Self::from_bytes_in) without the check: the bytes are copied, and
  /// none of them is looked at.
  ///
  /// # Panics
  ///
  /// If the storage does not give the bytes.
  ///
  /// # Safety
  ///
  /// [`from_bytes_in`](Self::from_bytes_in) must accept `bytes` as a `T`, in this build. Reading
  /// and editing the region rely on all that it checks.
  ///
  /// Bytes that it accepted are such bytes, and so are those that [`view`](crate::view) accepted at
  /// an address that is a multiple of 8, in every build in which `T` and all that it points to have
  /// the same layout, byte order, rules and limits. Those that [`as_bytes`](Self::as_bytes) returns
  /// may not be, as it says.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Buf, Near, Region, flat};
  ///
  /// #[flat]
  /// struct Msg { id: u8, body: Near<str> }
  ///
  /// let r = Region::new(Msg::new(1, "hi"));
  /// let bytes = r.as_bytes().unwrap();
  /// assert!(nearest::view::<Msg>(bytes).is_ok());
  /// // SAFETY: `view` accepted the bytes, in this build, and a region is aligned to 8.
  /// let back = unsafe { Region::<Msg>::from_bytes_unchecked_in(bytes, Buf::default()) };
  /// assert_eq!((back.id, &*back.body), (1, "hi"));
  /// ```
  #[must_use]
  pub unsafe fn from_bytes_unchecked_in(bytes: &[u8], storage: S) -> Self {
    fits::<T>();
    assert!(bytes.len() <= limit::<T>(), "region exceeds what its pointers reach");
    // SAFETY: `bytes` is not in a new block, and within the limit.
    let bump = unsafe { Bump::copy_of(storage, limit::<T>(), bytes.as_ptr(), bytes.len()) };
    Self { bump: bump.expect("region exceeds what its storage gives"), _t: PhantomData }
  }
}

impl<T, S: Storage> Region<T, S> {
  /// Returns how many bytes are in use, with those that edits left behind.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::Region;
  ///
  /// assert_eq!(Region::new(1u32).byte_len(), 4);
  /// ```
  #[must_use]
  pub const fn byte_len(&self) -> usize {
    self.bump.len()
  }
}

impl<T, S: Storage> Deref for Region<T, S> {
  type Target = T;
  fn deref(&self) -> &T {
    // SAFETY: a region holds a `T` at byte 0 of its block, aligned to 8, so for `T`, which is
    // not more aligned (`fits`, on every way into a region). The region upholds what `puns`
    // requires of unsafe code that gives a reference to a value that holds an `InPlace` ("Values
    // made by unsafe code" in `puns::InPlace`): every `Near` of the value leads to a valid
    // pointee in the block, which its writers put there, and which is not written while the
    // region is borrowed, and the reference has the provenance of the block.
    unsafe { &*self.bump.base().cast() }
  }
}

/// Copies the bytes in use into a clone of the storage, with one `memcpy`.
///
/// For a [`Buf`](crate::Buf) this is one allocation, which can have some room for the next edits,
/// but not what [`reserve`](Region::reserve) asked for: ask it of the clone. An array is copied
/// before that, since its clone has bytes of its own. A borrowed slice has no clone:
/// `Region::new_in(&*region, storage)` copies a region into any storage, and only what is
/// reachable.
///
/// # Panics
///
/// If the clone of the storage does not give the bytes.
impl<T, S: Storage + Clone> Clone for Region<T, S> {
  fn clone(&self) -> Self {
    Self { bump: self.bump.clone(), _t: PhantomData }
  }
}

impl<T: fmt::Debug, S: Storage> fmt::Debug for Region<T, S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    (**self).fmt(f)
  }
}

/// Shows the value.
///
/// # Examples
///
/// ```
/// use nearest::Region;
///
/// assert_eq!(Region::new(7u32).to_string(), "7");
/// ```
impl<T: fmt::Display, S: Storage> fmt::Display for Region<T, S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&**self, f)
  }
}

impl<T: PartialEq, S: Storage> PartialEq for Region<T, S> {
  fn eq(&self, other: &Self) -> bool {
    **self == **other
  }
}

impl<T: Eq, S: Storage> Eq for Region<T, S> {}

// Nothing pinned outlives a borrow of the region, and its pointers are relative, so its bytes may
// move with it.
impl<T, S: Storage + Unpin> Unpin for Region<T, S> {}

/// Writes the bytes of the region, as [the `serde` feature](Region#the-serde-feature) says.
#[cfg(feature = "serde")]
impl<T: Flat, S: Storage> ::serde::Serialize for Region<T, S> {
  fn serialize<Z: ::serde::Serializer>(&self, serializer: Z) -> Result<Z::Ok, Z::Error> {
    if let Some(bytes) = self.as_bytes()
      && crate::bytes::view_in::<T, S>(bytes).is_ok()
    {
      return serializer.serialize_bytes(bytes);
    }
    // A copy has its pointees in the order of a copy, and no `&mut` wrote its padding.
    let copy = Region::<T>::new(&**self);
    let bytes = copy.as_bytes().expect("every byte of a copy is initialized");
    if let Err(error) = crate::bytes::view_in::<T, Buf<Global>>(bytes) {
      return Err(::serde::ser::Error::custom(error));
    }
    serializer.serialize_bytes(bytes)
  }
}

/// Loads a region from its bytes, as [the `serde` feature](Region#the-serde-feature) says.
///
/// The format may give the bytes borrowed or owned, or as a sequence of `u8`.
#[cfg(feature = "serde")]
impl<'de, T: Flat, S: Storage + Default> ::serde::Deserialize<'de> for Region<T, S> {
  fn deserialize<D: ::serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    use ::serde::de::{self, SeqAccess, Visitor};

    /// Builds the region from what the format gives.
    struct Bytes<T, S>(PhantomData<(T, S)>);

    impl<'de, T: Flat, S: Storage + Default> Visitor<'de> for Bytes<T, S> {
      type Value = Region<T, S>;

      fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the bytes of a region")
      }

      fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
        Region::from_bytes_in(bytes, S::default()).map_err(E::custom)
      }

      fn visit_seq<Q: SeqAccess<'de>>(self, mut seq: Q) -> Result<Self::Value, Q::Error> {
        // The hint comes from the input: trust it only so far.
        let mut bytes = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1 << 16));
        while let Some(byte) = seq.next_element::<u8>()? {
          bytes.push(byte);
        }
        self.visit_bytes(&bytes)
      }
    }

    deserializer.deserialize_bytes(Bytes(PhantomData))
  }
}

const _: () = {
  #[cfg(feature = "alloc")]
  const fn send_sync_unpin<T: Send + Sync + Unpin>() {}
  const fn send_unpin<T: Send + Unpin>() {}
  #[cfg(feature = "alloc")]
  send_sync_unpin::<Region<u64>>();
  #[cfg(feature = "alloc")]
  send_sync_unpin::<Region<crate::Near<[u64]>>>();
  send_unpin::<Region<crate::Near<[u64]>, &'static mut [core::mem::MaybeUninit<crate::Word>]>>();
};
