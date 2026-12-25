use core::{
  iter::StepBy,
  marker::PhantomData,
  mem::{self, MaybeUninit},
  ops::{Deref, DerefMut, Range},
  pin::Pin,
  ptr, slice,
};

use crate::{
  Emit, Flat, Near, Offset, Slot, Storage,
  bump::{Bump, Sink},
  emit::{Blank, option},
  flat::{AsSelf, bring, detach, fits, move_elems, relocate, some_offset, swap, write_copy},
  list::List,
};

/// The handle of a place that holds plain data, an array, a list, a string or an optional value.
///
/// It is the [`Edit<'e, T>`](crate::Edit) of these, during the edit `'e` of a region of the storage
/// `S`. `#[flat]` generates the handle of its own types.
///
/// Every place has [`set`](Self::set), [`replace`](Self::replace), [`update`](Self::update) and
/// [`pin`](Self::pin). What it reads as, and its other methods, depend on what it holds:
///
/// | It holds | It reads as | Its other methods |
/// |---|---|---|
/// | plain data, as [`Flat`](crate::Flat) lists it: a number, a `bool`, a `char`, a `NonZero` | the value, which it also writes | |
/// | `Near<[T], O>` | `[T]`, which it also writes if `T` is plain data | `push`, `extend`, `insert`, `remove`, `swap`, `truncate`, `retain`, `at`, `try_at` |
/// | `Near<str, O>` | `str` | |
/// | `[T; N]` | the array, which it also writes if `T` is plain data | `at` |
/// | `Option<T>` | the `Option`, which it also writes if `T` is plain data | `as_mut`, `insert`, `take` |
///
/// # Panics
///
/// An edit panics, and leaves the value as it was, when it needs more bytes than the pointers of
/// the root reach (see [`Offset`](crate::Offset#width)), or than the storage gives. A value that
/// leaves its place needs bytes of its own, so `replace`, `update` and `remove` can panic too. The
/// bytes that the edit took before it panicked stay in use.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Block { id: u32, insts: Near<[u32]>, name: Near<str>, next: Option<Near<Block>> }
///
/// let mut r = Region::new(Block::new(0, [3, 1], "b0", None));
/// let b = r.edit();
/// *b.id() += 1;
/// b.insts().push(2);
/// b.insts().sort(); // a `&mut [u32]`
/// assert_eq!(b.name().len(), 2); // a `&str`
/// b.name().set("entry");
/// b.next().insert(Block::new(9, (), "exit", None));
/// assert_eq!((r.id, &r.insts[..], &*r.name), (1, &[1, 2, 3][..], "entry"));
/// assert_eq!(r.next.as_ref().map(|next| next.id), Some(9));
/// ```
// A `&'a mut Place<'e, T, S>` is a fat reference whose address is the region's `Bump` and whose
// length is the position of a `T` in it. It never holds an address inside the bytes, so it stays
// valid when they grow.
//
// It is neither `Send` nor `Sync` (the `*mut ()`), and so is every handle: an edit stays on one
// thread. An `Old` reads its region without borrowing a handle, so a handle on another thread
// could grow the bytes under it.
#[repr(transparent)]
pub struct Place<
  'e,
  T,
  #[cfg(feature = "alloc")] S = crate::Buf<alloc::alloc::Global>,
  #[cfg(not(feature = "alloc"))] S,
>(PhantomData<(&'e mut (), T, *mut (), S)>, [()]);

impl<'e, T, S> Place<'e, T, S> {
  /// The handle of the `T` at `at`.
  ///
  /// # Safety
  /// As for [`Flat::edit`].
  #[doc(hidden)]
  pub const unsafe fn new<'a>(buf: *mut Bump<S>, at: usize) -> &'a mut Self
  where
    'e: 'a,
  {
    // SAFETY: `Place` is zero-sized, so any address is valid for it; the length carries `at`.
    unsafe { &mut *(ptr::slice_from_raw_parts_mut(buf.cast::<()>(), at) as *mut Self) }
  }

  /// The position of the `T` in the bytes.
  const fn position(&self) -> usize {
    self.1.len()
  }

  /// Notes that a `&mut` that reaches a `U` is handed out: unless `U` is plain data without
  /// padding, an assignment through it writes its padding as uninitialized bytes, so the bytes
  /// in use may no longer all be initialized (`Bump::init`).
  fn handed<U: Flat>(&self) {
    if !U::PLAIN {
      // SAFETY: a handle's buffer is live, and this access ends with the statement.
      unsafe { (*self.buf()).init = false }
    }
  }

  /// The `me` of the region's `Bump`, read through this handle. Every method reads it once and
  /// reaches the region only through it.
  const fn buf(&self) -> *mut Bump<S> {
    let buf: *const Bump<S> = ptr::from_ref(self).cast();
    // SAFETY: a handle's address is the `Bump` of a region being edited.
    unsafe { (*buf).me.cast_mut() }
  }
}

impl<'e, T, S: Storage + 'e> Place<'e, T, S> {
  /// The handle of the `U` that is `off` bytes into the `T`.
  ///
  /// # Safety
  /// A `U` is at that offset whenever the `T` is valid.
  #[doc(hidden)]
  pub unsafe fn field<U: Flat>(this: &mut Self, off: usize) -> &mut U::Edit<'e, S> {
    // SAFETY: per the caller; the field is reached only through the returned handle, which
    // borrows this one.
    unsafe { U::edit(this.buf(), this.position() + off) }
  }
}

impl<'e, T: Flat, S: Storage + 'e> Place<'e, T, S> {
  /// The `T`. A function, so that it hides no method of what the handle reads as.
  #[doc(hidden)]
  #[must_use]
  pub fn value(this: &Self) -> &T {
    // SAFETY: a handle designates a valid `T` in a live region, and borrows it.
    unsafe { &*Bump::ptr(this.buf()).add(this.position()).cast::<T>() }
  }

  /// The `T`, for writing.
  ///
  /// # Safety
  /// No safe code gets a `&mut T` out of it unless `T` has no pointers.
  unsafe fn reach(&mut self) -> &mut T {
    // SAFETY: as for `value`.
    unsafe { &mut *Bump::ptr(self.buf()).add(self.position()).cast::<T>() }
  }

  /// The `T`, which has no pointers since it is `Copy`.
  #[doc(hidden)]
  pub fn value_mut(this: &mut Self) -> &mut T
  where
    T: Copy,
  {
    this.handed::<T>();
    // SAFETY: a `Copy` type has no `Near`, so assigning to it is sound.
    unsafe { this.reach() }
  }

  /// Returns the value pinned: a view in which several places are borrowed at once.
  ///
  /// It reads them, writes plain data, and with `Pin::set` a value that holds no pointer, such as
  /// `None`. Nothing can be pushed or built through it, so the buffer does not grow meanwhile.
  ///
  /// From a pinned value, `project`, which `#[flat]` generates, returns the fields of a type,
  /// [`Near::as_pin_mut`] the pointee of a pointer, [`Near::iter_pin_mut`] the elements of a list,
  /// and `Option::as_pin_mut` what an `Option` holds.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Node { id: u32, kids: Near<[Node]> }
  ///
  /// let mut r = Region::new(Node::new(0, [Node::new(1, ()), Node::new(2, ())]));
  /// let kids = r.edit().kids().pin();
  /// let mut ids: Vec<_> = kids.iter_pin_mut().map(|kid| kid.project().id).collect();
  /// ids.swap(0, 1); // all are borrowed together
  /// *ids[0] += 10;
  /// assert_eq!((r.kids[0].id, r.kids[1].id), (1, 12));
  /// ```
  pub fn pin(&mut self) -> Pin<&mut T> {
    self.handed::<T>();
    // SAFETY: the value stays where it is while the handle is borrowed, so nothing grows the
    // buffer, and pinned it gives a `&mut` only to what is `Unpin`, which has no pointers.
    unsafe { Pin::new_unchecked(self.reach()) }
  }

  /// Writes `value` over the value, like `*place = value`.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat, option};
  ///
  /// #[flat]
  /// struct Func { name: Near<str>, args: Near<[u32]>, next: Option<Near<Func>> }
  ///
  /// let mut r = Region::new(Func::new("f", [1, 2], None));
  /// let f = r.edit();
  /// f.name().set("main");
  /// f.args().set(Near::from_iter(5..8));
  /// f.next().set(option(Some(Func::new("g", (), None))));
  /// assert_eq!((&*r.name, &r.args[..]), ("main", &[5, 6, 7][..]));
  /// assert_eq!(r.next.as_ref().map(|next| &*next.name), Some("g"));
  /// ```
  // The old bytes wait on the stack and come back if writing unwinds. They are copied as bytes into
  // `old`, which does not move until they are back: a `MaybeUninit<T>` that moves loses those of
  // the padding.
  pub fn set(&mut self, value: impl Emit<T>) {
    /// Puts the old bytes back.
    struct Restore<T, S: Storage> {
      buf: *mut Bump<S>,
      at: usize,
      old: MaybeUninit<T>,
    }
    impl<T, S: Storage> Drop for Restore<T, S> {
      fn drop(&mut self) {
        // SAFETY: the place still holds a `T`'s room; the old bytes are a valid `T` there.
        unsafe {
          let place = Bump::ptr(self.buf).add(self.at);
          ptr::copy_nonoverlapping(self.old.as_ptr().cast::<u8>(), place, size_of::<T>());
        }
      }
    }
    fits::<T>();
    let (buf, at) = (self.buf(), self.position());
    let mut restore = Restore { buf, at, old: MaybeUninit::<T>::uninit() };
    // SAFETY: the place holds a `T`, whose bytes `old` has room for.
    unsafe {
      let old = restore.old.as_mut_ptr().cast::<u8>();
      ptr::copy_nonoverlapping(Bump::ptr(buf).add(at), old, size_of::<T>());
    }
    // SAFETY: `at` holds a `T`, which the new one replaces.
    unsafe { value.emit(Blank::new(&mut Sink::new(buf), at)) };
    mem::forget(restore);
  }

  /// Writes `value` over the value and returns the old one, like `mem::replace`.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Pair { a: Near<[u32]>, b: Near<[u32]> }
  ///
  /// let mut r = Region::new(Pair::new([1, 2], [3]));
  /// let p = r.edit();
  /// let a = p.a().replace(());   // the whole list moves out
  /// let b = p.b().replace(a);    // and into `b`
  /// p.a().set(b);
  /// assert_eq!((&r.a[..], &r.b[..]), (&[3][..], &[1, 2][..]));
  /// ```
  pub fn replace(&mut self, value: impl Emit<T>) -> Old<'e, T, S> {
    let (buf, at) = self.swap_in(|_, _| value);
    Old { buf, at, _e: PhantomData }
  }

  /// Replaces the value by what `f` builds from the old one.
  ///
  /// The old value moves into the new one, without a placeholder in between, which
  /// [`replace`](Self::replace) needs. If `f` panics, the old value is back in its place.
  ///
  /// # Compile-time errors
  ///
  /// The old value is used once at most:
  ///
  /// ```compile_fail
  /// # use nearest::{Near, Region, flat};
  /// # #[flat]
  /// # enum Expr { Lit(i64), Add(Near<Expr>, Near<Expr>) }
  /// let mut r = Region::new(Expr::Lit(1));
  /// r.edit().update(|old| Expr::add(old, old));
  /// ```
  ///
  /// The handle is borrowed while the closure runs:
  ///
  /// ```compile_fail
  /// # use nearest::{Near, Region, flat};
  /// # #[flat]
  /// # enum Expr { Lit(i64), Neg(Near<Expr>) }
  /// let mut r = Region::new(Expr::Lit(1));
  /// let e = r.edit();
  /// e.update(|old| {
  ///   e.set(Expr::Lit(2));
  ///   Expr::neg(old)
  /// });
  /// ```
  ///
  /// It stays borrowed for as long as the old value is kept:
  ///
  /// ```compile_fail
  /// # use nearest::{Near, Region, flat};
  /// # #[flat]
  /// # enum Expr { Lit(i64), Neg(Near<Expr>) }
  /// let mut r = Region::new(Expr::neg(Expr::Lit(1)));
  /// let e = r.edit();
  /// let mut stash = None;
  /// e.update(|old| {
  ///   stash = Some(old);
  ///   Expr::Lit(2)
  /// });
  /// e.set(Expr::Lit(3));
  /// drop(stash);
  /// ```
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Tree { id: u32, kids: Near<[Tree]> }
  ///
  /// let mut r = Region::new(Tree::new(0, [Tree::new(1, ()), Tree::new(2, ())]));
  /// // The children go under a new child, without a copy.
  /// r.edit().kids().update(|old| [Tree::new(9, old)]);
  /// assert_eq!((r.kids.len(), r.kids[0].id, r.kids[0].kids.len()), (1, 9, 2));
  /// ```
  // The `Old` lives as long as the borrow of this handle: kept past the call, it freezes every
  // handle of the region, so it can only move into what `f` returns, and anywhere else it is a
  // copy.
  pub fn update<'a, E: Emit<T>>(&'a mut self, f: impl FnOnce(Old<'a, T, S>) -> E) {
    self.swap_in(|buf, at| f(Old { buf, at, _e: PhantomData }));
  }

  /// Moves the old `T` to fresh bytes, writes over it what `f` makes given where the old one
  /// went, and returns that place: the buffer and the position, for exactly one `Old`. If `f`
  /// or the writing unwinds, the old value moves back.
  #[expect(clippy::needless_pass_by_ref_mut, reason = "it writes the place, through the buffer")]
  fn swap_in<E: Emit<T>>(
    &mut self,
    f: impl FnOnce(*mut Bump<S>, usize) -> E,
  ) -> (*mut Bump<S>, usize) {
    /// Moves the old value back.
    struct Restore<T: Flat, S: Storage> {
      buf: *mut Bump<S>,
      at: usize,
      kept: usize,
      _t: PhantomData<T>,
    }
    impl<T: Flat, S: Storage> Drop for Restore<T, S> {
      fn drop(&mut self) {
        // SAFETY: the old value is intact at `kept`: moves only write their destination.
        unsafe { relocate::<T, S>(self.buf, self.kept, self.at) }
      }
    }
    fits::<T>();
    let (buf, at) = (self.buf(), self.position());
    // SAFETY: a `T` is at `at`.
    let kept = unsafe { detach::<T, S>(buf, at) };
    let restore = Restore::<T, S> { buf, at, kept, _t: PhantomData };
    let value = f(buf, kept);
    // SAFETY: `at` holds a `T`; the old value is no longer reachable from it.
    unsafe { value.emit(Blank::new(&mut Sink::new(buf), at)) };
    mem::forget(restore);
    (buf, kept)
  }
}

/// What every handle does, for code that is generic over the stored type.
///
/// [`Edit<'e, T>`](crate::Edit) implements it, and so does what the methods of a handle return for
/// the places in it. Every handle also has these three methods as its own, so other code does not
/// need the trait.
///
/// # Examples
///
/// ```
/// use nearest::{Edit, Emit, Flat, Handle, Near, Region, flat, option};
///
/// /// Writes `value` over the place, whatever it holds. `T::Value` is what the handle writes: for
/// /// a pointer that of its pointee, and for every other type the type itself.
/// fn reset<T: Flat>(place: &mut Edit<'_, T>, value: impl Emit<T::Value>) {
///   place.set(value);
/// }
///
/// #[flat]
/// struct Node { value: u32, next: Option<Near<Node>> }
///
/// let mut r = Region::new(Node::new(1, option(Some(Node::new(2, None)))));
/// let n = r.edit();
/// reset::<Option<Near<Node>>>(n.next(), None);
/// reset::<Node>(n, Node::new(3, None));
/// assert_eq!((r.value, r.next.is_none()), (3, true));
/// ```
pub trait Handle<
  'e,
  T: Flat,
  #[cfg(feature = "alloc")] S: Storage + 'e = crate::Buf<alloc::alloc::Global>,
  #[cfg(not(feature = "alloc"))] S: Storage + 'e,
>
{
  /// The place, whose methods the others call. A function, so that it hides no method of what the
  /// handle reads as.
  #[doc(hidden)]
  fn place(this: &mut Self) -> &mut Place<'e, T, S>;

  /// Writes `value` over the value, like `*place = value`.
  fn set(&mut self, value: impl Emit<T>) {
    Self::place(self).set(value);
  }

  /// Writes `value` over the value and returns the old one, like `mem::replace`.
  fn replace(&mut self, value: impl Emit<T>) -> Old<'e, T, S> {
    Self::place(self).replace(value)
  }

  /// Replaces the value by what `f` builds from the old one, as [`Place::update`] does.
  fn update<'a, E: Emit<T>>(&'a mut self, f: impl FnOnce(Old<'a, T, S>) -> E)
  where
    'e: 'a,
  {
    Self::place(self).update(f);
  }
}

impl<'e, T: Flat, S: Storage + 'e> Handle<'e, T, S> for Place<'e, T, S> {
  fn place(this: &mut Self) -> &mut Self {
    this
  }
}

impl<'e, T: Flat, S: Storage + 'e, H: ?Sized + Handle<'e, T, S>> Handle<'e, T, S> for &mut H {
  fn place(this: &mut Self) -> &mut Place<'e, T, S> {
    H::place(this)
  }
}

/// Plain data, arrays and optional values read as they are.
impl<'e, T: AsSelf, S: Storage + 'e> Deref for Place<'e, T, S> {
  type Target = T;
  fn deref(&self) -> &T {
    Self::value(self)
  }
}

impl<'e, T: AsSelf + Copy, S: Storage + 'e> DerefMut for Place<'e, T, S> {
  fn deref_mut(&mut self) -> &mut T {
    Self::value_mut(self)
  }
}

/// The handle of a number, a `bool` or a `char`, which reads and writes as the value does.
///
/// The methods of a handle return it by value for such a place, so that one star reaches the value,
/// as in `*e.count() += 1`. Bound by a pattern, it is mutable if the binding is, as in `Some(mut n)
/// => *n += 1`. It has `set`, `replace` and `update` like every handle, and [`edit`](Self::edit)
/// returns its [`Place`].
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Counter { count: u32, names: Near<[Near<str>]> }
///
/// let mut r = Region::new(Counter::new(1, ()));
/// let c = r.edit();
/// *c.count() += 1;
/// let n = *c.count();
/// c.count().set(n * 10);
/// assert_eq!(r.count, 20);
/// ```
pub struct Plain<
  'a,
  'e,
  T,
  #[cfg(feature = "alloc")] S = crate::Buf<alloc::alloc::Global>,
  #[cfg(not(feature = "alloc"))] S,
>(&'a mut Place<'e, T, S>);

impl<'a, 'e, T: Flat + Copy, S: Storage + 'e> Plain<'a, 'e, T, S> {
  pub(crate) const fn new(edit: &'a mut Place<'e, T, S>) -> Self {
    Self(edit)
  }

  /// Writes `value` over the value, like `*place = value`.
  pub fn set(&mut self, value: impl Emit<T>) {
    self.0.set(value);
  }

  /// Writes `value` over the value and returns the old one, like `mem::replace`.
  pub fn replace(&mut self, value: impl Emit<T>) -> Old<'e, T, S> {
    self.0.replace(value)
  }

  /// Replaces the value by what `f` builds from the old one, as [`Place::update`] does.
  pub fn update<'b, E: Emit<T>>(&'b mut self, f: impl FnOnce(Old<'b, T, S>) -> E) {
    self.0.update(f);
  }

  /// Returns the handle as a `&mut Edit<'e, T, S>`, the form of the handles of other values.
  #[must_use]
  pub const fn edit(self) -> &'a mut Place<'e, T, S> {
    self.0
  }
}

impl<'e, T: Flat + Copy, S: Storage + 'e> Handle<'e, T, S> for Plain<'_, 'e, T, S> {
  fn place(this: &mut Self) -> &mut Place<'e, T, S> {
    this.0
  }
}

impl<'e, T: Flat + Copy, S: Storage + 'e> Deref for Plain<'_, 'e, T, S> {
  type Target = T;
  fn deref(&self) -> &T {
    Place::value(self.0)
  }
}

impl<'e, T: Flat + Copy, S: Storage + 'e> DerefMut for Plain<'_, 'e, T, S> {
  fn deref_mut(&mut self) -> &mut T {
    Place::value_mut(self.0)
  }
}

/// A value that left its place, during the edit `'e`.
///
/// `replace`, `remove` of a list and `take` of an optional value return it, and `update` gives it
/// to its closure. It can only be written somewhere, once at most. In the region that it left, it
/// moves there at the same cost whatever it points to. In another region, such as one that
/// [`Region::new`](crate::Region::new) builds, it is copied. If it is dropped, its bytes stay in
/// the region until you compact it.
///
/// That of a list comes apart: `into_iter` gives an `Old` of each element.
///
/// It keeps the region borrowed, and stays on the thread of the edit, like the handles.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// enum Expr { Lit(i64), Neg(Near<Expr>) }
///
/// let mut r = Region::new(Expr::Lit(3));
/// let e = r.edit();
/// let old = e.replace(Expr::Lit(0)); // like `mem::replace`
/// e.set(Expr::neg(old));              // wrap: the old value moves under the new one
/// assert!(matches!(&*r, Expr::Neg(e) if matches!(**e, Expr::Lit(3))));
/// ```
pub struct Old<
  'e,
  T,
  #[cfg(feature = "alloc")] S = crate::Buf<alloc::alloc::Global>,
  #[cfg(not(feature = "alloc"))] S,
> {
  /// The `me` of its region.
  buf: *mut Bump<S>,
  at: usize,
  _e: PhantomData<(&'e mut (), T)>,
}

// In its own region the value moves: its bytes are copied with re-aimed pointers, and
// nothing else owns its pointees, since the value left its place. Anywhere else it is a deep copy
// from its own region, which is borrowed for `'e` and where an edit only appends, so that nothing
// writes over it. The sink is of its own region if it is at the address of that region's `Bump`,
// which no other `Bump` shares. While the copy runs the code of the other storage, `hold` keeps the
// bytes that it reads where they are.
impl<T: Flat, S: Storage> Emit<T> for Old<'_, T, S> {
  fn emit<Z: Slot<T>>(self, mut slot: Z) -> Z::Written {
    // SAFETY: see above. The place is allocated for a `T`, and `buf` is live while `'_` is.
    unsafe {
      let (sink, at) = slot.open();
      if ptr::addr_eq(self.buf, sink.buf()) {
        relocate::<T, _>(sink.buf(), self.at, at);
        sink.moved += usize::from(const { T::LAYOUT.holds_eager_aims() });
      } else {
        let _held = Bump::hold(self.buf);
        write_copy(&*Bump::ptr(self.buf).add(self.at).cast::<T>(), sink, at);
      }
      slot.written()
    }
  }
}

/// The elements of a list that left its place, each an `Old` of its own.
///
/// None moves before it is written, so a list is split, or joined to another one, without a `Vec`
/// beside the region.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Func { blocks: Near<[Block]> }
/// #[flat]
/// struct Block { insts: Near<[Near<str>]> }
///
/// let mut r = Region::new(Func::new([Block::new(["load", "add", "store"])]));
/// let blocks = r.edit().blocks();
/// // Splits the block after its first instruction.
/// let mut insts = blocks.at(0).insts().replace(()).into_iter();
/// blocks.at(0).insts().set(Near::from_iter(insts.by_ref().take(1)));
/// blocks.push(Block::new(Near::from_iter(insts)));
/// assert_eq!((r.blocks[0].insts.len(), r.blocks[1].insts.len()), (1, 2));
///
/// // Joins the two again.
/// let blocks = r.edit().blocks();
/// let insts = blocks.at(1).insts().replace(());
/// blocks.at(0).insts().extend(insts);
/// blocks.truncate(1);
/// assert_eq!(&*r.blocks[0].insts[2], "store");
/// ```
impl<'e, T: Flat, O: Offset, S: Storage> IntoIterator for Old<'e, Near<[T], O>, S> {
  type Item = Old<'e, T, S>;
  type IntoIter = Elements<'e, T, S>;

  fn into_iter(self) -> Elements<'e, T, S> {
    // SAFETY: `at` holds a list, whose bytes stay as they are during `'e`, since it left its place.
    // `hold` refuses to read them while the storage of the region runs its own code to grow.
    let list = unsafe {
      let _held = Bump::hold(self.buf);
      List::<O>::read(self.buf, self.at)
    };
    let at = (list.elem::<T>(0)..list.elem::<T>(list.len)).step_by(size_of::<T>());
    Elements { buf: self.buf, at, _e: PhantomData }
  }
}

/// The iterator of an `Old` of a list. It owns the elements that it did not give yet.
pub struct Elements<'e, T, S> {
  buf: *mut Bump<S>,
  at: StepBy<Range<usize>>,
  _e: PhantomData<(&'e mut (), T)>,
}

impl<'e, T, S> Elements<'e, T, S> {
  /// The element at `at`.
  ///
  /// # Safety
  /// `at` is what `self.at` gave, and no other `Old` is made of it: each element is one value.
  const unsafe fn old(&self, at: usize) -> Old<'e, T, S> {
    Old { buf: self.buf, at, _e: PhantomData }
  }
}

impl<'e, T, S> Iterator for Elements<'e, T, S> {
  type Item = Old<'e, T, S>;

  fn next(&mut self) -> Option<Old<'e, T, S>> {
    // SAFETY: the range gives each position once.
    self.at.next().map(|at| unsafe { self.old(at) })
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    self.at.size_hint()
  }
}

impl<T, S> DoubleEndedIterator for Elements<'_, T, S> {
  fn next_back(&mut self) -> Option<Self::Item> {
    // SAFETY: as in `next`, and the two ends give no position twice.
    self.at.next_back().map(|at| unsafe { self.old(at) })
  }
}

impl<T, S> ExactSizeIterator for Elements<'_, T, S> {}

/// The operations of a list.
///
/// A full list grows where it is if nothing stands after it in the region, as when one list is
/// built at a time. Any other one moves to a new block with twice the room, for at least 4
/// elements, and its old block stays in the region until you compact it. The other operations move
/// elements within the block.
///
/// To split a list, or to join it to another one, take it with `replace(())`: its [`Old`] is an
/// iterator of its elements.
impl<'e, T: Flat, O: Offset, S: Storage + 'e> Place<'e, Near<[T], O>, S> {
  /// The buffer, and the list as it is now.
  fn list(&self) -> (*mut Bump<S>, List<O>) {
    let buf = self.buf();
    // SAFETY: the handle designates a `Near<[T]>`.
    (buf, unsafe { List::read(buf, self.position()) })
  }

  /// Writes `value` into the spare room after the elements, growing the list if it is full.
  fn stage(&mut self, value: impl Emit<T>) -> (*mut Bump<S>, List<O>) {
    let (buf, mut list) = self.list();
    // SAFETY: `buf` is the edit's `me`.
    let mut sink = unsafe { Sink::new(buf) };
    // SAFETY: `list` is the list the handle points to; if it moved, the handle's pointer is
    // aimed at the new block, which has all the elements.
    unsafe {
      if list.reserve::<T, S>(&mut sink, 1) {
        sink.link::<O>(self.position(), list.head);
      }
    }
    // SAFETY: element `len` is spare room; the length is written only once it is complete.
    unsafe { value.emit(Blank::new(&mut sink, list.elem::<T>(list.len))) };
    (buf, list)
  }

  /// Writes the length `len`.
  ///
  /// # Safety
  /// The first `len` elements of `list` are valid.
  unsafe fn set_len(buf: *mut Bump<S>, list: &List<O>, len: usize) {
    // SAFETY: per the caller.
    unsafe { Sink::new(buf).write_len::<O>(list.head, len) }
  }

  /// Appends `value` and returns the handle of the new element.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Inst { op: u8, args: Near<[u32]> }
  /// #[flat]
  /// struct Block { insts: Near<[Inst]> }
  ///
  /// let mut r = Region::new(Block::new(()));
  /// r.edit().insts().push(Inst::new(1, ())).args().push(10);
  /// assert_eq!((r.insts[0].op, &r.insts[0].args[..]), (1, &[10][..]));
  /// ```
  pub fn push(&mut self, value: impl Emit<T>) -> T::Ref<'_, 'e, S> {
    let (buf, list) = self.stage(value);
    let at = list.elem::<T>(list.len);
    // SAFETY: the element is complete; the new handle borrows this one.
    unsafe {
      Self::set_len(buf, &list, list.len + 1);
      T::reference(T::edit(buf, at))
    }
  }

  /// Inserts `value` at `index` and returns the handle of the new element.
  ///
  /// The later elements move up.
  ///
  /// # Panics
  ///
  /// If `index > len`.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Names { names: Near<[Near<str>]> }
  ///
  /// let mut r = Region::new(Names::new(("a", "c")));
  /// r.edit().names().insert(1, "b");
  /// assert_eq!(r.names.iter().map(|s| &**s).collect::<Vec<_>>(), ["a", "b", "c"]);
  /// ```
  pub fn insert(&mut self, index: usize, value: impl Emit<T>) -> T::Ref<'_, 'e, S> {
    let len = self.len();
    assert!(index <= len, "insertion index (is {index}) should be <= len (is {len})");
    let (buf, list) = self.stage(value);
    let at = list.elem::<T>(index);
    // SAFETY: the new element is complete after the last one; it moves to `index`, before those
    // from there on, and only then is the length written. Moves cannot panic.
    unsafe {
      bring::<T, S>(buf, at, len - index);
      Self::set_len(buf, &list, len + 1);
      T::reference(T::edit(buf, at))
    }
  }

  /// Removes the element at `index` and returns it.
  ///
  /// The later elements move down.
  ///
  /// # Panics
  ///
  /// If `index >= len`, or if the region cannot grow by one element, which holds the one returned.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Lists { a: Near<[Near<str>]>, b: Near<[Near<str>]> }
  ///
  /// let mut r = Region::new(Lists::new(("x", "y"), ()));
  /// let lists = r.edit();
  /// let x = lists.a().remove(0); // like `Vec::remove`
  /// lists.b().push(x);           // the string moves to the other list
  /// assert_eq!((r.a.len(), &*r.b[0]), (1, "x"));
  /// ```
  pub fn remove(&mut self, index: usize) -> Old<'e, T, S> {
    let (buf, list) = self.list();
    let len = list.len;
    assert!(index < len, "removal index (is {index}) should be < len (is {len})");
    // SAFETY: the element moves out to fresh bytes; the later elements move down over its
    // slot; then the length shrinks.
    unsafe {
      let kept = detach::<T, S>(buf, list.elem::<T>(index));
      move_elems::<T, S>(buf, list.elem::<T>(index + 1), list.elem::<T>(index), len - index - 1);
      Self::set_len(buf, &list, len - 1);
      Old { buf, at: kept, _e: PhantomData }
    }
  }

  /// Swaps the elements at `a` and `b`.
  ///
  /// # Panics
  ///
  /// If `a` or `b` is out of bounds.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Names { names: Near<[Near<str>]> }
  ///
  /// let mut r = Region::new(Names::new(("a", "b")));
  /// r.edit().names().swap(0, 1);
  /// assert_eq!((&*r.names[0], &*r.names[1]), ("b", "a"));
  /// ```
  pub fn swap(&mut self, a: usize, b: usize) {
    let (buf, list) = self.list();
    let len = list.len;
    assert!(a < len && b < len, "swap indices (are {a} and {b}) should be < len (is {len})");
    if a != b {
      // SAFETY: both elements are valid, and two elements do not overlap.
      unsafe { swap::<T, S>(buf, list.elem::<T>(a), list.elem::<T>(b)) };
    }
  }

  /// Shortens the list to `len` elements, and does nothing if it has no more than that.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Stack { items: Near<[u32]> }
  ///
  /// let mut r = Region::new(Stack::new([1, 2, 3]));
  /// r.edit().items().truncate(1);
  /// assert_eq!(r.items[..], [1]);
  /// ```
  pub fn truncate(&mut self, len: usize) {
    let (buf, list) = self.list();
    if len < list.len {
      // SAFETY: the first `len` elements stay valid.
      unsafe { Self::set_len(buf, &list, len) };
    }
  }

  /// Keeps the elements for which `f` returns `true`, in their order.
  ///
  /// If `f` panics, the elements that it has not seen are kept.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Inst { op: u8, args: Near<[u32]> }
  /// #[flat]
  /// struct Block { insts: Near<[Inst]> }
  ///
  /// let mut r = Region::new(Block::new((Inst::new(1, [1]), Inst::new(2, ()), Inst::new(3, [3]))));
  /// r.edit().insts().retain(|inst| inst.op != 2);
  /// assert_eq!(r.insts.iter().map(|i| i.op).collect::<Vec<_>>(), [1, 3]);
  /// ```
  pub fn retain(&mut self, mut f: impl FnMut(&T) -> bool) {
    /// Moves the unvisited elements down and writes the length, also when `f` unwinds.
    struct Compact<T: Flat, O: Offset, S: Storage> {
      buf: *mut Bump<S>,
      list: List<O>,
      read: usize,
      write: usize,
      _t: PhantomData<T>,
    }
    impl<T: Flat, O: Offset, S: Storage> Drop for Compact<T, O, S> {
      fn drop(&mut self) {
        let Self { buf, ref list, read, write, .. } = *self;
        let rest = list.len - read;
        // SAFETY: the elements before `write` are kept, those from `read` are unvisited.
        unsafe {
          move_elems::<T, S>(buf, list.elem::<T>(read), list.elem::<T>(write), rest);
          Place::<Near<[T], O>, S>::set_len(buf, list, write + rest);
        }
      }
    }
    let (buf, list) = self.list();
    let mut g = Compact::<T, O, S> { buf, list, read: 0, write: 0, _t: PhantomData };
    while g.read < g.list.len {
      let at = g.list.elem::<T>(g.read);
      // SAFETY: a valid element; the reference ends before anything is written.
      if f(unsafe { &*Bump::ptr(buf).add(at).cast::<T>() }) {
        if g.read != g.write {
          // SAFETY: moves a kept element down over an element already moved or dropped.
          unsafe { relocate::<T, S>(buf, at, g.list.elem::<T>(g.write)) };
        }
        g.write += 1;
      }
      g.read += 1;
    }
  }

  /// Returns the handle of the element at `index`.
  ///
  /// # Panics
  ///
  /// If `index >= len`.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Inst { op: u8, args: Near<[u32]> }
  /// #[flat]
  /// struct Block { insts: Near<[Inst]> }
  ///
  /// let mut r = Region::new(Block::new([Inst::new(1, [10])]));
  /// let inst = r.edit().insts().at(0);
  /// *inst.op() = 2;
  /// inst.args().push(11);
  /// assert_eq!((r.insts[0].op, &r.insts[0].args[..]), (2, &[10, 11][..]));
  /// ```
  pub fn at(&mut self, index: usize) -> T::Ref<'_, 'e, S> {
    let len = self.len();
    self
      .try_at(index)
      .unwrap_or_else(|| panic!("index out of bounds: the len is {len} but the index is {index}"))
  }

  /// Returns the handle of the element at `index`, or `None` if the list has none there.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Names { names: Near<[Near<str>]> }
  ///
  /// let mut r = Region::new(Names::new(["a"]));
  /// let names = r.edit().names();
  /// if let Some(name) = names.try_at(0) {
  ///   name.set("b");
  /// }
  /// assert!(names.try_at(1).is_none());
  /// assert_eq!(&*r.names[0], "b");
  /// ```
  pub fn try_at(&mut self, index: usize) -> Option<T::Ref<'_, 'e, S>> {
    let (buf, list) = self.list();
    // SAFETY: a valid element; the new handle borrows this one.
    (index < list.len).then(|| unsafe { T::reference(T::edit(buf, list.elem::<T>(index))) })
  }
}

/// Appends the items of an iterator to a list.
///
/// The list grows once for as many items as the lower bound of the iterator's `size_hint` says. If
/// there are more, a list that does not stand at the end of the region moves there, and then takes
/// them as [`Near::from_iter`] does. If the iterator panics, the list keeps the elements that it
/// had.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Block { params: Near<[u32]>, names: Near<[Near<str>]> }
///
/// let mut r = Region::new(Block::new([1], ()));
/// let block = r.edit();
/// block.params().extend([2, 3]);
/// block.names().extend(["a", "b"]);
/// assert_eq!((&r.params[..], &*r.names[1]), (&[1, 2, 3][..], "b"));
/// ```
impl<'e, T: Flat, O: Offset, S: Storage + 'e, E: Emit<T>> Extend<E> for Place<'e, Near<[T], O>, S> {
  fn extend<I: IntoIterator<Item = E>>(&mut self, items: I) {
    let items = items.into_iter();
    let (buf, mut list) = self.list();
    // SAFETY: `buf` is the edit's `me`, and `list` the list the handle points to. The pointer and
    // the length are written once every element is: until then they are those of the old list,
    // whose elements stay where they are. Only the capacity is written before, once the block has
    // it.
    unsafe {
      let mut sink = Sink::new(buf);
      list.reserve::<T, S>(&mut sink, items.size_hint().0);
      list.extend(&mut sink, items);
      list.finish(&mut sink, self.position());
    }
  }
}

impl<'e, T: Flat, O: Offset, S: Storage + 'e> Deref for Place<'e, Near<[T], O>, S> {
  type Target = [T];
  fn deref(&self) -> &[T] {
    Self::value(self)
  }
}

impl<'e, T: Flat + Copy, O: Offset, S: Storage + 'e> DerefMut for Place<'e, Near<[T], O>, S> {
  fn deref_mut(&mut self) -> &mut [T] {
    self.handed::<T>();
    let (buf, list) = self.list();
    // SAFETY: the `len` elements are valid, have no pointers since `T: Copy`, and are borrowed
    // through this handle.
    unsafe { slice::from_raw_parts_mut(Bump::ptr(buf).add(list.elem::<T>(0)).cast(), list.len) }
  }
}

/// The operations of an array.
impl<'e, T: Flat, const N: usize, S: Storage + 'e> Place<'e, [T; N], S> {
  /// Returns the handle of the element at `index`.
  ///
  /// # Panics
  ///
  /// If `index >= N`.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Jump { to: u32, args: Near<[u32]> }
  /// #[flat]
  /// enum Term { Ret, Br(Jump), Brif(u32, [Jump; 2]) }
  ///
  /// let mut r = Region::new(Term::brif(7, (Jump::new(1, [5]), Jump::new(2, ()))));
  /// if let TermMut::Brif(brif) = r.edit().as_mut() {
  ///   let jumps = brif._1();
  ///   *jumps.at(0).to() += 10;
  ///   jumps.at(1).args().push(6);
  /// }
  /// let Term::Brif(_, [yes, no]) = &*r else { unreachable!() };
  /// assert_eq!((yes.to, &yes.args[..], no.to, &no.args[..]), (11, &[5][..], 2, &[6][..]));
  /// ```
  pub fn at(&mut self, index: usize) -> T::Ref<'_, 'e, S> {
    assert!(index < N, "index out of bounds: the len is {N} but the index is {index}");
    // SAFETY: every array holds an element there.
    T::reference(unsafe { Self::field::<T>(self, index * size_of::<T>()) })
  }
}

impl<'e, O: Offset, S: Storage + 'e> Deref for Place<'e, Near<str, O>, S> {
  type Target = str;
  fn deref(&self) -> &str {
    Self::value(self)
  }
}

/// The operations of an optional value.
impl<'e, T: Flat, S: Storage + 'e> Place<'e, Option<T>, S> {
  /// Returns the handle of the value, or `None` if there is none. For a pointer, it is that of its
  /// pointee.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat, option};
  ///
  /// #[flat]
  /// struct Node { value: u32, next: Option<Near<Node>> }
  ///
  /// let mut r = Region::new(Node::new(1, option(Some(Node::new(2, None)))));
  /// if let Some(next) = r.edit().next().as_mut() {
  ///   *next.value() = 20;
  ///   assert!(next.next().as_mut().is_none());
  /// }
  /// assert_eq!(r.next.as_ref().unwrap().value, 20);
  /// ```
  pub fn as_mut(&mut self) -> Option<T::Ref<'_, 'e, S>> {
    // SAFETY: a `Some` holds a `T` at that offset.
    self.is_some().then(|| T::reference(unsafe { Self::field::<T>(self, some_offset::<T>()) }))
  }

  /// Writes a `Some` whose value is written from `value` and returns the handle of that value, like
  /// [`Option::insert`].
  ///
  /// For a pointer, `value` is written as a new pointee, whose handle it returns.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat};
  ///
  /// #[flat]
  /// struct Node { value: u32, next: Option<Near<Node>> }
  ///
  /// let mut r = Region::new(Node::new(1, None));
  /// r.edit().next().insert(Node::new(2, None)).next().insert(Node::new(3, None));
  /// assert_eq!(r.next.as_ref().unwrap().next.as_ref().unwrap().value, 3);
  /// ```
  pub fn insert(&mut self, value: impl Emit<T::Value>) -> T::Ref<'_, 'e, S> {
    self.set(option::<T>(Some(value)));
    // SAFETY: the place holds a `Some` now, which holds a `T` at that offset.
    T::reference(unsafe { Self::field::<T>(self, some_offset::<T>()) })
  }

  /// Takes the value out and leaves `None`, like [`Option::take`]. For a pointer, it takes the
  /// pointee.
  ///
  /// # Examples
  ///
  /// ```
  /// use nearest::{Near, Region, flat, option};
  ///
  /// #[flat]
  /// struct Node { value: u32, next: Option<Near<Node>> }
  ///
  /// let mut r = Region::new(Node::new(1, option(Some(Node::new(2, None)))));
  /// let n = r.edit();
  /// let next = n.next().take().unwrap();
  /// n.next().insert(Node::new(3, option(Some(next)))); // put a node in front
  /// let next = r.next.as_ref().unwrap();
  /// assert_eq!((next.value, next.next.as_ref().unwrap().value), (3, 2));
  /// ```
  pub fn take(&mut self) -> Option<Old<'e, T::Value, S>> {
    self.is_some().then(|| {
      let buf = self.buf();
      let field = self.position() + some_offset::<T>();
      // SAFETY: a `Some` holds a `T` at `field`, whose handle is that of the `T::Value` at `at`: in
      // the place itself, from which it moves to fresh bytes before the place changes, or behind a
      // pointer, where nothing reaches it once the place is `None`.
      unsafe {
        let at = Handle::place(T::edit(buf, field)).position();
        let at = if at == field { detach::<T::Value, S>(buf, at) } else { at };
        None::<T>.emit(Blank::new(&mut Sink::new(buf), self.position()));
        Old { buf, at, _e: PhantomData }
      }
    })
  }
}
