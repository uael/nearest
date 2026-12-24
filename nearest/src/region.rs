#[cfg(feature = "alloc")]
use alloc::alloc::Global;
#[cfg(feature = "serde")]
use alloc::vec::Vec;
use core::{fmt, marker::PhantomData, ops::Deref, slice};

#[cfg(feature = "alloc")]
use crate::Buf;
use crate::{
  Emit, Error, Flat, Storage,
  flat::{Bump, Sink, fits, limit},
};

/// One buffer holding a `T` at byte 0 and everything it points to.
///
/// Reading is plain `&T` through [`Deref`]; [`Clone`] is one `memcpy`; [`edit`](Self::edit)
/// changes it in place; [`as_bytes`](Self::as_bytes) and [`from_bytes`](Self::from_bytes) save
/// and load it.
///
/// The bytes are those of the [`Storage`] `S`, aligned to 8 bytes on every target: by default,
/// with `alloc`, a block of the global allocator, [`Buf<Global>`](crate::Buf); an array or a
/// slice of yours holds them without a heap. They grow as needed, up to the limit of `T` (2 GiB
/// with the default pointers; see [`Offset`](crate::Offset)), and a growth that the storage
/// refuses panics. A region in another storage is built with [`new_in`](Self::new_in) or loaded
/// with [`from_bytes_in`](Self::from_bytes_in); everything else is the same for all.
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
  /// A new region holding `value`, on the heap: a value, a copy (`&T`, from any region), an
  /// `Old` or a builder.
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// enum Expr { Lit(i64), Add(Near<Expr>, Near<Expr>) }
  ///
  /// let r = Region::new(Expr::add(Expr::Lit(1), Expr::Lit(2)));
  /// assert!(matches!(&*r, Expr::Add(a, _) if matches!(**a, Expr::Lit(1))));
  /// // A copy into a new region keeps only what is reachable.
  /// let compact = Region::new(&*r);
  /// assert_eq!(compact.byte_len(), r.byte_len());
  /// ```
  pub fn new(value: impl Emit<T>) -> Self {
    Self::new_in(value, Buf::new(Global))
  }

  /// The region whose image is `bytes`, on the heap: [`from_bytes_in`](Self::from_bytes_in)
  /// with the global allocator.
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
  ///
  /// # Errors
  /// As for [`from_bytes_in`](Self::from_bytes_in).
  pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
    Self::from_bytes_in(bytes, Buf::new(Global))
  }
}

impl<T: Flat, S: Storage> Region<T, S> {
  /// A new region holding `value`, in `storage`: [`new`](Region::new) for any storage. The
  /// region zeroes the bytes of the storage as it uses them.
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
  ///
  /// # Panics
  /// If the storage does not give the bytes.
  pub fn new_in(value: impl Emit<T>, storage: S) -> Self {
    fits::<T>();
    let mut r = Self { bump: Bump::new(storage, limit::<T>()), _t: PhantomData };
    // SAFETY: the region is live during the call, and only reached through the sink.
    let mut sink = unsafe { Sink::new(r.bump.bind()) };
    let at = sink.alloc(size_of::<T>(), align_of::<T>());
    // SAFETY: `at` was just allocated for a `T`.
    unsafe { value.emit(&mut sink, at) };
    r
  }

  /// The handle of the root, for edits in place. `'e`, the borrow of the region, is the edit:
  /// handles and moved values ([`Old`](crate::Old)) of the edit live at most that long.
  ///
  /// Every field has a method of the same name that returns its handle; plain data comes as a
  /// [`Plain`](crate::Plain), which reads and writes as a `&mut` does.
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

  /// Makes room for `bytes` more bytes: the storage does not grow until the region holds more.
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
  ///
  /// # Panics
  /// If the region would exceed its limit, or the storage does not give the bytes.
  pub fn reserve(&mut self, bytes: usize) {
    let end = self.bump.len().saturating_add(bytes);
    // SAFETY: the region is borrowed for the call, and nothing else borrows it.
    unsafe { Bump::grow(&raw mut self.bump, end, end) };
  }

  /// The bytes in use, borrowed: the value, what it reaches, and what edits left behind. `None` if
  /// some of them may not be initialized: after an edit handed out a `&mut` that can reach padding
  /// (a value of a type with padding (`*e.field() = ..`), a list of them as a slice, or a pinned
  /// view of a type with padding or pointers), since an assignment through it writes the padding as
  /// uninitialized bytes. It allocates nothing.
  ///
  /// The bytes load back as a region if [`view`](crate::view) accepts them: if their pointees are
  /// in the order of a copy (see [`from_bytes_in`](Self::from_bytes_in)), and its check does not
  /// stop at its limit. Edits may move pointees out of that order, and so does a list built from
  /// an iterator that yields more than its size hint, which moves after the pointees of its first
  /// elements as it grows. A copy, `Region::new(&*r)` (or `new_in`), has the bytes in that order,
  /// without what edits left behind.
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

  /// The region whose image is `bytes`, which may have any alignment, in `storage`: the
  /// bytes are copied as they are, to an address aligned as a region is, then checked there as
  /// [`view`](crate::view) checks them. Nothing is rearranged: edits append after the image. The
  /// check of `puns` requires the pointees in the order of a copy, so that each is reached by
  /// one pointer, which the edits of a region rely on: what [`as_bytes`](Self::as_bytes)
  /// returns for a copy, `Region::new(&*r)`, with gaps that no pointer reaches too. Bytes whose
  /// pointees are shared, or out of that order, are refused, as `view` refuses them: save a copy,
  /// which is in that order.
  ///
  /// # Errors
  /// In this order: [`Error::Invalid`] with [`puns::Error::Size`] for fewer bytes than a `T` or
  /// more than the limit of `T`, [`Error::Alloc`] if the storage does not give the bytes for
  /// them, and [`Error::Invalid`] with what `puns` found if the copy is not the image of a valid
  /// `T` in the order of a copy, or with [`puns::Error::Limit`] where its check stops, as
  /// [`view`](crate::view#errors) says.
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

  /// The region whose bytes are a copy of `bytes`, in `storage`, which are trusted, or
  /// that the caller checked itself: nothing is checked, and nothing is copied but the bytes.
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
  /// // SAFETY: `from_bytes_in` accepts the bytes that `view` accepts, in this build.
  /// let back = unsafe { Region::<Msg>::from_bytes_unchecked_in(bytes, Buf::default()) };
  /// assert_eq!((back.id, &*back.body), (1, "hi"));
  /// ```
  ///
  /// # Safety
  /// In this build, [`from_bytes_in`](Self::from_bytes_in) would accept `bytes`: every offset
  /// and length is an `O` that `from_isize` makes (see [`Offset`](crate::Offset)), and the
  /// pointees are in the order of a copy, so each is reached by one pointer only, and overlaps no
  /// other value: the bytes are a tree, which the edits of a region rely on. Bytes that
  /// `from_bytes_in` or [`view`](crate::view) accepted are such bytes in every build with the
  /// same layout of `T`. The bytes of [`as_bytes`](Self::as_bytes) may not be: see there.
  ///
  /// # Panics
  /// If the storage does not give the bytes for them.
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
  /// Bytes in use, including those no longer reachable after edits.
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

/// A copy of the bytes in use, in a clone of the storage: one `memcpy`.
///
/// For a [`Buf`](crate::Buf), that is one block, with the room that the region had for its next
/// edits, but not the one that [`reserve`](Region::reserve) made. `Region::new_in(&*r, storage)` is
/// a copy of what is reachable only.
///
/// # Panics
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

/// Shows the value, as the value does.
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

/// With the `serde` feature: a region is its bytes, written with `serialize_bytes`: those of
/// [`as_bytes`](Region::as_bytes) if they load back as the region, or else those of a copy. If the
/// copy does not load either, where the check of [`view`](crate::view#errors) stops at its limit,
/// it is a custom error of the serializer. Like any image, they hold the layout of the target, and
/// distances and lengths in the byte order of their [`Offset`] (native-endian for `i16`, `i32`,
/// `i64`).
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// #[derive(Debug, PartialEq)]
/// struct Msg { id: u32, body: Near<str> }
///
/// let mut r = Region::new(Msg::new(1, "hi"));
/// r.edit().body().set("hello");
/// let json = serde_json::to_string(&r)?;
/// let back: Region<Msg> = serde_json::from_str(&json)?;
/// assert_eq!(back, r);
/// # Ok::<(), serde_json::Error>(())
/// ```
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

/// With the `serde` feature: a region from its bytes, checked as
/// [`from_bytes`](Region::from_bytes) checks them; an [`Error`] is a custom error of the
/// deserializer. Bytes are accepted borrowed, owned, or as a sequence of `u8` (as JSON writes
/// them).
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
