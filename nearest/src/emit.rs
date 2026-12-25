//! What can be written as a value: values, copies and builders.

use core::marker::PhantomData;

use crate::{
  Flat, Near, Offset, Storage,
  bump::Sink,
  flat::{copy_str, fits_behind, some_offset, write_copy, write_slice, write_tag},
  list::List,
};

/// A place in a region that has no value yet, which [`Emit::emit`] writes.
///
/// It has one use: to be given to the `emit` of another builder, which returns its `Written`. Only
/// this crate implements it.
///
/// # Safety
/// `open` gives a position in the sink that is allocated for a `T`, and gives the same one each
/// time.
// `Written` is an associated type of a type parameter. So a builder has one way to a value of it,
// the `emit` that takes its slot, and cannot return before the place is written.
pub unsafe trait Slot<T>: Sized {
  /// The proof that the place is written, which `emit` returns.
  type Written;

  #[doc(hidden)]
  type Storage: Storage;

  /// The buffer, and the position of the place in it.
  ///
  /// # Safety
  /// Only a `T` is written at the position, and only what it points to is allocated.
  #[doc(hidden)]
  unsafe fn open(&mut self) -> (&mut Sink<Self::Storage>, usize);

  /// The proof that the place is written.
  ///
  /// # Safety
  /// A valid `T` is there. All that it points to was allocated in the sink since this slot was
  /// made, or [`Sink::moved`] counts it: a list that grows moves what its items allocated.
  #[doc(hidden)]
  unsafe fn written(self) -> Self::Written;
}

/// The [`Slot`] of a position in a sink.
pub struct Blank<'s, T, S> {
  sink: &'s mut Sink<S>,
  at: usize,
  _t: PhantomData<T>,
}

/// The proof that a [`Blank`] was written.
pub struct Written(());

impl<'s, T, S> Blank<'s, T, S> {
  /// The slot at `at`.
  ///
  /// # Safety
  /// `at` is allocated in the sink, aligned and sized for a `T`.
  #[inline]
  pub const unsafe fn new(sink: &'s mut Sink<S>, at: usize) -> Self {
    Self { sink, at, _t: PhantomData }
  }
}

// SAFETY: the position is that of `new`.
unsafe impl<T, S: Storage> Slot<T> for Blank<'_, T, S> {
  type Written = Written;
  type Storage = S;
  #[inline]
  unsafe fn open(&mut self) -> (&mut Sink<S>, usize) {
    (self.sink, self.at)
  }
  #[inline]
  unsafe fn written(self) -> Written {
    Written(())
  }
}

/// What can be written as a `T`: a value, a copy, a value that moves, or a builder.
///
/// | It writes | It is |
/// |---|---|
/// | any `T` | a `T`, a `&T`, which is copied with what it points to, or an [`Old<'_, T>`](crate::Old), which moves |
/// | `Near<T, O>` | [`Near::new(e)`](Near::new) |
/// | `Option<T>` | `None`, or [`option(o)`](option) of an `Option` of a builder |
/// | `Near<[T], O>` | an array, a tuple of up to 16 elements, `()`, a `&[T]`, or [`Near::from_iter(iter)`](Near::from_iter) |
/// | `Near<str, O>` | a `&str` |
/// | `[T; N]` | a tuple of its elements, for up to 16 |
/// | a `#[flat]` type | what its constructors return, or an `XInit { .. }` |
///
/// The elements of an array, of a tuple and of an iterator are themselves anything that can be
/// written as a `T`. Those of a tuple can be of different types.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat, option};
///
/// #[flat]
/// struct Doc { title: Near<str>, tags: Near<[u16]>, parent: Option<Near<Doc>> }
///
/// let a = Region::new(Doc::new("a", [1, 2], None));
/// let b = Region::new(Doc::new("b", &a.tags[..], option(Some(&*a))));
/// assert_eq!(b.parent.as_ref().map(|p| &*p.title), Some("a"));
/// assert_eq!(b.tags[..], [1, 2]);
/// ```
///
/// A `&T` of the region that you edit does not compile, since the edit can move its bytes. Copy the
/// value into a region of its own first:
///
/// ```
/// use nearest::{Near, Region, flat};
///
/// #[flat]
/// struct Block { insts: Near<[u32]> }
///
/// let mut blocks = Region::<Near<[Block]>>::new([Block::new([1, 2])]);
/// let copy = Region::new(&blocks[0]);
/// blocks.edit().push(&*copy).insts().push(3);
/// assert_eq!((&blocks[0].insts[..], &blocks[1].insts[..]), (&[1, 2][..], &[1, 2, 3][..]));
/// ```
///
/// # Your own builders
///
/// Implement `Emit` for a type of yours to choose what it writes when it is written. `emit` gives
/// its slot to the `emit` of the builder that it chooses, which can borrow what `emit` computes.
///
/// The arms of a `match` can so use different builders. Each has a type of its own, so a function
/// cannot return one or the other:
///
/// ```
/// use nearest::{Emit, Near, Region, Slot, flat};
///
/// #[flat]
/// enum Term { Ret, Br(u32, Near<[u32]>), Call(Near<str>) }
///
/// /// A line of a program, such as `br 1 2 3`.
/// struct Line<'a>(&'a str);
///
/// impl Emit<Term> for Line<'_> {
///   fn emit<S: Slot<Term>>(self, slot: S) -> S::Written {
///     match self.0.split_once(' ') {
///       Some(("br", args)) => {
///         let mut numbers = args.split(' ').map(|n| n.parse::<u32>().unwrap());
///         let to = numbers.next().unwrap();
///         Term::br(to, Near::from_iter(numbers)).emit(slot)
///       }
///       Some(("call", name)) => Term::call(&*name.to_lowercase()).emit(slot),
///       _ => Term::Ret.emit(slot),
///     }
///   }
/// }
///
/// let lines = "br 1 2 3\ncall Print\nret".lines().map(Line);
/// let terms = Region::<Near<[Term]>>::new(Near::from_iter(lines));
/// assert!(matches!(&terms[0], Term::Br(1, args) if args[..] == [2, 3]));
/// assert!(matches!(&terms[1], Term::Call(name) if **name == *"print"));
/// assert!(matches!(terms[2], Term::Ret));
/// ```
///
/// What nests in itself, such as a list of lists, needs one too: the type of a builder holds those
/// of the builders inside, so that of a function that calls itself would hold itself. The builders
/// of a list and of its items are alive at once, so they share the text that they read, in a
/// `Cell`:
///
/// ```
/// use core::{cell::Cell, iter};
/// use nearest::{Emit, Near, Region, Slot, flat};
///
/// #[flat]
/// #[derive(Debug, PartialEq)]
/// enum Tree { Leaf(u32), Node(Near<[Tree]>) }
///
/// /// The tree at the start of the text, such as `(1(23)4)`, whose leaves are digits.
/// struct Parse<'a>(&'a Cell<&'a str>);
///
/// impl Emit<Tree> for Parse<'_> {
///   fn emit<S: Slot<Tree>>(self, slot: S) -> S::Written {
///     let (first, rest) = self.0.get().split_at(1);
///     self.0.set(rest);
///     if first != "(" {
///       return Tree::Leaf(first.parse().unwrap()).emit(slot);
///     }
///     // Trees up to the `)`.
///     let items = iter::from_fn(|| match self.0.get().strip_prefix(')') {
///       Some(rest) => {
///         self.0.set(rest);
///         None
///       }
///       None => Some(Parse(self.0)),
///     });
///     Tree::node(Near::from_iter(items)).emit(slot)
///   }
/// }
///
/// let tree = Region::new(Parse(&Cell::new("(1(23)4)")));
/// let inner = Tree::node((Tree::Leaf(2), Tree::Leaf(3)));
/// assert_eq!(*tree, *Region::new(Tree::node((Tree::Leaf(1), inner, Tree::Leaf(4)))));
/// ```
///
/// What a parser needs to know:
///
/// - A builder reads its text when it is written, and the fields of a type are written in the order
///   of their declaration, also those of an `XInit`. Where the text has another order, read the
///   earlier part into a value first.
/// - The variant is chosen before its fields are written. A parser that learns it only after the
///   first field, as for `a + b`, looks ahead, or wraps the value during an edit with
///   [`update`](crate::Place::update).
/// - `emit` writes a value or panics. To refuse a text, keep the error beside it, end the lists,
///   and return the error in place of the region.
/// - Each level takes a call, so bound the depth of a text that you do not trust.
///
/// [`examples/json.rs`](https://github.com/uael/nearest/blob/main/nearest/examples/json.rs) shows
/// the last two.
// An error lists the types that implement the trait. It leaves out those of `do_not_recommend`: the
// builders of a private type, whose functions the notes name, and the tuples, which fill the list.
#[diagnostic::on_unimplemented(
  message = "`{Self}` cannot be written as `{T}`",
  label = "not a value, a copy or a builder of `{T}`",
  note = "for a field `Near<X>`, a constructor takes what is written as an `X`",
  note = "an optional pointer is written as `None` or `option(Some(..))`",
  note = "a list is written as an array, a tuple, a slice or `Near::from_iter(..)`",
  note = "an array whose elements have builders is written as a tuple of these"
)]
pub trait Emit<T: Flat> {
  /// Writes the value, by giving `slot` to the `emit` of another builder.
  fn emit<S: Slot<T>>(self, slot: S) -> S::Written;

  /// The value, if `emit` would only copy it. A list of a `T` that is `PLAIN` then copies its bytes
  /// without going through the sink.
  #[doc(hidden)]
  fn plain(&self) -> Option<&T> {
    None
  }
}

impl<T: Flat> Emit<T> for T {
  #[inline]
  fn emit<S: Slot<T>>(self, slot: S) -> S::Written {
    <&T as Emit<T>>::emit(&self, slot)
  }
  fn plain(&self) -> Option<&T> {
    T::PLAIN.then_some(self)
  }
}

impl<T: Flat> Emit<T> for &T {
  #[inline]
  fn emit<S: Slot<T>>(self, mut slot: S) -> S::Written {
    // SAFETY: the place is for a `T`, and a deep copy is a valid one. A `&T` into a region cannot
    // coexist with a handle of that region, so it is not in the sink's buffer.
    unsafe {
      let (sink, at) = slot.open();
      write_copy(self, sink, at);
      slot.written()
    }
  }
  fn plain(&self) -> Option<&T> {
    T::PLAIN.then_some(*self)
  }
}

/// Builder made by [`Near::new`].
pub struct New<E>(pub E);

#[diagnostic::do_not_recommend]
impl<T: Flat, O: Offset, E: Emit<T>> Emit<Near<T, O>> for New<E> {
  #[inline]
  fn emit<S: Slot<Near<T, O>>>(self, mut slot: S) -> S::Written {
    fits_behind::<T, O>();
    // SAFETY: `t` is allocated for a `T`, and the place is for a pointer to it.
    unsafe {
      let (sink, at) = slot.open();
      let t = sink.alloc(size_of::<T>(), align_of::<T>(), 0);
      self.0.emit(Blank::new(sink, t));
      sink.link::<O>(at, t);
      slot.written()
    }
  }
}

/// Builder made by [`option`].
struct Optional<E>(Option<E>);

#[diagnostic::do_not_recommend]
impl<T: Flat, E: Emit<T::Value>> Emit<Option<T>> for Optional<E> {
  #[inline]
  fn emit<S: Slot<Option<T>>>(self, mut slot: S) -> S::Written {
    let Some(value) = self.0 else { return None::<T>.emit(slot) };
    // SAFETY: the place is allocated for an `Option<T>`, which holds a `T` at that offset. The tag of
    // a `Some` is written once that value is.
    unsafe {
      let (sink, at) = slot.open();
      T::wrap(value).emit(Blank::new(sink, at + some_offset::<T>()));
      write_tag::<Option<T>, 1, _>(sink, at);
      slot.written()
    }
  }
}

/// Returns the builder of an `Option`, from an `Option` of a builder of what it holds.
///
/// For a pointer, that is a builder of its pointee, as for a field. The `Option` can be known only
/// at run time, such as what [`take`](crate::Place::take) returns. A `None`, and a `Some` that holds
/// no pointer, are written as they are.
///
/// # Examples
///
/// ```
/// use nearest::{Near, Region, flat, option};
///
/// #[flat]
/// struct Node { id: Option<u32>, tags: Option<Near<[u8]>>, next: Option<Near<Node>> }
///
/// let two = Node::new(None, None, option(Some(Node::new(Some(3), option(Some([1, 2])), None))));
/// let mut r = Region::new(Node::new(Some(1), None, option(Some(two))));
/// // Takes the second node out. What follows it, if anything, takes its place.
/// let n = r.edit();
/// let rest = n.next().as_mut().and_then(|two| two.next().take());
/// n.next().set(option(rest));
/// let next = r.next.as_ref().unwrap();
/// assert_eq!((next.id, next.tags.as_deref()), (Some(3), Some(&[1, 2][..])));
/// ```
// It is a function, and not an `Emit` for the `Option` of a builder, which would leave the type of
// a plain `None` open.
pub const fn option<T: Flat>(value: Option<impl Emit<T::Value>>) -> impl Emit<Option<T>> {
  Optional(value)
}

impl<O: Offset> Emit<Near<str, O>> for &str {
  #[inline]
  fn emit<S: Slot<Near<str, O>>>(self, mut slot: S) -> S::Written {
    // SAFETY: the place is for a pointer to the text, which this copies and links.
    unsafe {
      let (sink, at) = slot.open();
      copy_str::<O, _>(sink, at, self);
      slot.written()
    }
  }
}

impl<T: Flat, O: Offset> Emit<Near<[T], O>> for &[T] {
  #[inline]
  fn emit<S: Slot<Near<[T], O>>>(self, mut slot: S) -> S::Written {
    // SAFETY: the list has room for the elements, which are not in the sink's buffer (as for `&T`),
    // and the place is for the pointer to it.
    unsafe {
      let (sink, at) = slot.open();
      let mut list = List::<O>::new::<T, _>(sink, self.len());
      write_slice(self, sink, list.elem::<T>(0));
      list.len = self.len();
      list.finish(sink, at);
      slot.written()
    }
  }
}

/// Builder made by [`Near::from_iter`].
pub struct Seq<I>(pub I);

#[diagnostic::do_not_recommend]
impl<T: Flat, O: Offset, I: IntoIterator<Item: Emit<T>>> Emit<Near<[T], O>> for Seq<I> {
  #[inline]
  fn emit<S: Slot<Near<[T], O>>>(self, mut slot: S) -> S::Written {
    let items = self.0.into_iter();
    // SAFETY: a new block, filled by `extend`, and the place is for the pointer to it.
    unsafe {
      let (sink, at) = slot.open();
      let mut list = List::<O>::new::<T, _>(sink, items.size_hint().0);
      list.extend(sink, items);
      list.finish(sink, at);
      slot.written()
    }
  }
}

impl<T: Flat, O: Offset, E: Emit<T>, const N: usize> Emit<Near<[T], O>> for [E; N] {
  #[inline]
  fn emit<S: Slot<Near<[T], O>>>(self, mut slot: S) -> S::Written {
    // SAFETY: a new block with room for each element, and the place is for the pointer to it.
    unsafe {
      let (sink, at) = slot.open();
      let mut list = List::<O>::new::<T, _>(sink, N);
      list.fill(sink, self.into_iter());
      list.finish(sink, at);
      slot.written()
    }
  }
}

/// Implements `Emit` for tuples of every length from the given one down to `()`: as a list, and as
/// an array of that length. The page of `Emit` names them in its table and lists none of them: 32
/// impls of up to 17 parameters would hide the others.
macro_rules! tuples {
  ($($e:ident $x:ident)*) => {
    #[doc(hidden)]
    #[diagnostic::do_not_recommend]
    impl<T: Flat, O: Offset, $($e: Emit<T>),*> Emit<Near<[T], O>> for ($($e,)*) {
      #[inline]
      fn emit<S: Slot<Near<[T], O>>>(self, mut slot: S) -> S::Written {
        let ($($x,)*) = self;
        // SAFETY: a new block with room for each element, which are written in order, and the place
        // is for the pointer to it.
        unsafe {
          let (sink, at) = slot.open();
          let list = &mut List::<O>::new::<T, _>(sink, 0 $(+ { let _ = &$x; 1 })*);
          $(
            $x.emit(Blank::new(sink, list.elem::<T>(list.len)));
            list.len += 1;
          )*
          list.finish(sink, at);
          slot.written()
        }
      }
    }
    tuples!(@ $($e $x)*);
  };
  (@) => {};
  (@ $e:ident $x:ident $($f:ident $y:ident)*) => {
    #[doc(hidden)]
    #[diagnostic::do_not_recommend]
    impl<T: Flat, $e: Emit<T>, $($f: Emit<T>),*>
      Emit<[T; 1 + <[&str]>::len(&[$(stringify!($y)),*])]> for ($e, $($f,)*)
    {
      #[inline]
      fn emit<S: Slot<[T; 1 + <[&str]>::len(&[$(stringify!($y)),*])]>>(
        self,
        mut slot: S,
      ) -> S::Written {
        let ($x, $($y,)*) = self;
        // SAFETY: the elements of an array follow one another, and each is written.
        unsafe {
          let (sink, at) = slot.open();
          $x.emit(Blank::new(sink, at));
          $(
            let at = at + size_of::<T>();
            $y.emit(Blank::new(sink, at));
          )*
          slot.written()
        }
      }
    }
    tuples!($($f $y)*);
  };
}
tuples!(A a B b C c D d E e F f G g H h I i J j K k L l M m N n P p Q q);
