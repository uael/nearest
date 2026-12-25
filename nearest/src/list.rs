//! The block of a list: how it is laid out, filled and grown.

use core::{marker::PhantomData, mem, ptr};

use crate::{
  Emit, Flat, Offset, Storage,
  bump::{ALIGN, Bump, Sink, aim, align_up, distance, read_len},
  emit::Blank,
  flat::{fits_behind, move_elems, shift},
};

/// A list block `[cap][len][elements]` in a buffer, its lengths `O`s: `head` is the position
/// of `len`, and `len` and `cap` are the values in use. What makes room writes the capacity, and
/// `finish` the length.
pub struct List<O> {
  pub head: usize,
  pub len: usize,
  pub cap: usize,
  _o: PhantomData<O>,
}

/// What stands after a list that takes items, from `at` to the end of the buffer: what its elements
/// from `first` on point to, and nothing else, as long as [`Sink::moved`] is `moved`.
#[derive(Clone, Copy)]
struct Tail {
  first: usize,
  at: usize,
  /// The `moved` of the sink when the tail was empty.
  moved: usize,
  /// The alignments that the sink had when the tail was empty, set aside while the list grows: they
  /// do not count for what moves the tail.
  before: usize,
}

impl Tail {
  /// How many bytes it has. Plain elements point to nothing, so there it has none.
  ///
  /// # Safety
  /// It stands after a list of `T`s in the sink's buffer.
  #[inline]
  unsafe fn len<T: Flat, S: Storage>(self, sink: &Sink<S>) -> usize {
    // SAFETY: the sink's buffer is live.
    if T::PLAIN { 0 } else { unsafe { (*sink.buf()).len() - self.at } }
  }
}

impl<O: Offset> List<O> {
  /// A new block with room for `cap` elements, its header `[cap][0]`. The elements are aligned
  /// for `T` and for `O`, and the header takes the two `O`s before them.
  #[inline]
  pub fn new<T: Flat, S: Storage>(sink: &mut Sink<S>, cap: usize) -> Self {
    fits_behind::<T, O>();
    let header = 2 * size_of::<O>();
    let bytes = size_of::<T>().saturating_mul(cap).saturating_add(header);
    let align = align_of::<T>().max(size_of::<O>());
    let start = sink.alloc(bytes, align, header);
    // SAFETY: the header was just allocated, and `cap` fits an `O` because the block is within the
    // region.
    unsafe { sink.write_len::<O>(start, cap) };
    Self { head: start + size_of::<O>(), len: 0, cap, _o: PhantomData }
  }

  /// The list the pointer at `at` points to.
  ///
  /// The capacity of a block in the image that the region was loaded from is not trusted: the
  /// check of the image claims the elements in use only, so the room after them may hold other
  /// values. Such a list is full: it moves on its first push, or grows where it is if the bytes
  /// end with it. The room of a block after the image was made by the region.
  ///
  /// # Safety
  /// `at` holds a `Near<[T], O>` in `buf`.
  #[inline]
  pub unsafe fn read<S: Storage>(buf: *mut Bump<S>, at: usize) -> Self {
    // SAFETY: the pointer leads to a list header.
    unsafe {
      let head = aim::<O, _>(buf, at);
      let len = read_len::<O, _>(buf, head);
      let cap =
        if head < (*buf).loaded { len } else { read_len::<O, _>(buf, head - size_of::<O>()) };
      Self { head, len, cap, _o: PhantomData }
    }
  }

  /// Position of element `i`.
  #[inline]
  pub const fn elem<T>(&self, i: usize) -> usize {
    self.head + size_of::<O>() + i * size_of::<T>()
  }

  /// Makes room for `more` elements. A list at the end of the buffer grows where it is, by what it
  /// lacks. Any other one moves to a new block of twice the capacity at least, whose header gets
  /// the length; the old block becomes garbage. Returns whether the list moved.
  ///
  /// # Safety
  /// `self` is a block of `T`s in the sink's buffer whose first `len` elements are valid.
  #[inline]
  pub unsafe fn reserve<T: Flat, S: Storage>(&mut self, sink: &mut Sink<S>, more: usize) -> bool {
    let lacks = more.saturating_sub(self.cap - self.len);
    if lacks == 0 {
      return false;
    }
    // SAFETY: the sink's buffer is live; each access ends with its statement. The new bytes are
    // those after the block, where the elements are aligned as in it, and the capacity fits an `O`
    // because the block is within the region.
    unsafe {
      if self.elem::<T>(self.cap) == (*sink.buf()).len() {
        Bump::alloc(sink.buf(), lacks.saturating_mul(size_of::<T>()), 1, 0);
        self.cap += lacks;
        sink.write_len::<O>(self.head - size_of::<O>(), self.cap);
        return false;
      }
      self.move_block::<T, S>(sink, more);
    }
    true
  }

  /// Moves the list to a new block, with room for `more` elements.
  ///
  /// # Safety
  /// As for [`reserve`](Self::reserve).
  #[cold]
  unsafe fn move_block<T: Flat, S: Storage>(&mut self, sink: &mut Sink<S>, more: usize) {
    let cap = (self.cap * 2).max(self.len.saturating_add(more)).max(4);
    let new = Self::new::<T, _>(sink, cap);
    // SAFETY: per the caller, and the new block has room for the elements.
    unsafe {
      move_elems::<T, _>(sink.buf(), self.elem::<T>(0), new.elem::<T>(0), self.len);
      sink.write_len::<O>(new.head, self.len);
    }
    (self.head, self.cap) = (new.head, cap);
  }

  /// Appends the items. A full list with nothing after it but what the items so far point to grows
  /// where it is ([`open`](Self::open)), and in the end gives back the room that it did not fill.
  /// So the values stand in the order of a copy, however many items there are. A gap of less than
  /// [`ALIGN`] bytes can stay after the list, where its elements point to several alignments or the
  /// first of what they point to stood there before the list was full. Any other full list moves,
  /// and keeps its room then, as after a `push`: else lists that take items in turn would move each
  /// time.
  ///
  /// # Safety
  /// As for [`reserve`](Self::reserve).
  #[inline]
  pub unsafe fn extend<T: Flat, S: Storage>(
    &mut self,
    sink: &mut Sink<S>,
    mut items: impl Iterator<Item: Emit<T>>,
  ) {
    let tail = self.tail::<T, _>(sink);
    // SAFETY: per the caller; the items wrote what stands after the list.
    unsafe {
      self.fill(sink, items.by_ref());
      if self.len == self.cap
        && let Some(item) = items.next()
      {
        self.outgrow(sink, item, items, tail);
      }
    }
  }

  /// The rest of [`extend`](Self::extend), once the list is full and has one more `item`. It stands
  /// apart, so that a list whose iterator knows its length runs none of it.
  ///
  /// # Safety
  /// As for [`reserve`](Self::reserve), and `tail` is what stands after the list.
  #[inline]
  unsafe fn outgrow<T: Flat, S: Storage, E: Emit<T>>(
    &mut self,
    sink: &mut Sink<S>,
    mut item: E,
    mut items: impl Iterator<Item = E>,
    mut tail: Option<Tail>,
  ) {
    // The room that the list keeps: what it had before, or what its last move made.
    let mut cap = self.cap;
    loop {
      // SAFETY: per the caller; the items wrote what stands after the list, since none of them
      // moved here. Then element `len` is within the room.
      unsafe {
        if let Some(tail) = tail.as_mut().filter(|tail| tail.moved == sink.moved) {
          self.open::<T, _>(sink, tail);
        } else {
          self.move_block::<T, _>(sink, 1);
          cap = self.cap;
          tail = self.tail::<T, _>(sink);
        }
        item.emit(Blank::new(sink, self.elem::<T>(self.len)));
        self.len += 1;
        self.fill(sink, items.by_ref());
      }
      if self.len < self.cap {
        break;
      }
      let Some(next) = items.next() else { break };
      item = next;
    }
    if self.cap > cap
      && let Some(tail) = tail.filter(|tail| tail.moved == sink.moved)
    {
      // SAFETY: per the caller; the items wrote the tail.
      unsafe { self.close::<T, _>(sink, tail, cap) };
    }
  }

  /// Fills the room of the list with items, as long as there are any, in one internal iteration
  /// with no check for growth.
  ///
  /// # Safety
  /// As for [`reserve`](Self::reserve).
  #[inline]
  pub unsafe fn fill<T: Flat, S: Storage>(
    &mut self,
    sink: &mut Sink<S>,
    items: impl Iterator<Item: Emit<T>>,
  ) {
    // Plain values are written straight through `base`. They point to nothing, so nothing grows the
    // buffer meanwhile, and the iterator itself cannot reach it.
    let mut at = self.elem::<T>(self.len);
    let mut n = 0;
    // SAFETY: the sink's buffer is live.
    let base = unsafe { Bump::ptr(sink.buf()) };
    items.take(self.cap - self.len).for_each(|item| {
      // SAFETY: `at` is an element of the room, sized for a `T`.
      unsafe {
        if T::PLAIN
          && let Some(v) = item.plain()
        {
          ptr::copy_nonoverlapping(ptr::from_ref(v).cast::<u8>(), base.add(at), size_of::<T>());
        } else {
          item.emit(Blank::new(sink, at));
        }
      }
      at += size_of::<T>();
      n += 1;
    });
    self.len += n;
  }

  /// What stands after the list, if that is nothing yet.
  #[inline]
  fn tail<T, S: Storage>(&self, sink: &Sink<S>) -> Option<Tail> {
    let at = self.elem::<T>(self.cap);
    // SAFETY: the sink's buffer is live.
    let end = unsafe { (*sink.buf()).len() };
    (at == end).then_some(Tail { first: self.len, at, moved: sink.moved, before: 0 })
  }

  /// Makes room for one more element at least, where the list is: moves up what stands after it.
  ///
  /// It takes as much room again as the list has, that of 16 elements, or an eighth of what moves,
  /// whichever is most, so that a long list moves it few times. But it takes no more than half of
  /// the room that is there, since what the elements point to needs some too, and asks the storage
  /// only when that room is less than a quarter of what moves: a block that was made beforehand is
  /// used up first.
  ///
  /// # Safety
  /// As for [`reserve`](Self::reserve), and `tail` is what stands after the list.
  #[inline]
  unsafe fn open<T: Flat, S: Storage>(&mut self, sink: &mut Sink<S>, tail: &mut Tail) {
    let size = size_of::<T>();
    // SAFETY: the sink's buffer is live, and each access ends with its statement. The tail moves
    // within the bytes that it had and the new ones.
    unsafe {
      let after = tail.len::<T, _>(sink);
      let more = self.cap.max(16).saturating_mul(size).max(after / 8);
      let room = Bump::ahead(sink.buf(), after / 4);
      let more = more.min(room / 2).max(size);
      let to = if after == 0 {
        // What the next elements point to begins here, at a multiple of `ALIGN` if there is room,
        // so that no gap is left before it in the end, unless values of several alignments stand
        // there.
        tail.before |= mem::take(&mut sink.aligned);
        align_up(tail.at + more, ALIGN).min(tail.at + room.max(size))
      } else {
        tail.at + align_up(more, sink.unit())
      };
      Bump::alloc(sink.buf(), to - tail.at, 1, 0);
      *tail = self.slide::<T, _>(sink, *tail, to, after);
    }
  }

  /// Gives back the room that the list did not fill, but for that of `cap` elements.
  ///
  /// # Safety
  /// As for [`open`](Self::open).
  #[inline]
  unsafe fn close<T: Flat, S: Storage>(&mut self, sink: &mut Sink<S>, tail: Tail, cap: usize) {
    let end = self.elem::<T>(self.len.max(cap));
    // SAFETY: per the caller. What stands from `end` to the tail is the room to give back.
    unsafe {
      let after = tail.len::<T, _>(sink);
      let unit = if after == 0 { 1 } else { sink.unit() };
      let to = tail.at - ((tail.at - end) & !(unit - 1));
      if to < tail.at {
        self.slide::<T, _>(sink, tail, to, after);
        Bump::truncate(sink.buf(), to + after);
      }
    }
    // They count for the tail of a list around this one.
    sink.aligned |= tail.before;
  }

  /// Moves the tail, `after` bytes, to `to`, and ends the room of the list there. The bytes that it
  /// leaves are zero again. Returns the tail as it is then.
  ///
  /// # Safety
  /// As for [`open`](Self::open), and `to` is a position after the elements, where the bytes up to
  /// the end of the tail are allocated. It is a multiple of `sink.unit()` away from `tail.at`,
  /// unless the tail is empty.
  #[inline]
  unsafe fn slide<T: Flat, S: Storage>(
    &mut self,
    sink: &mut Sink<S>,
    tail: Tail,
    to: usize,
    after: usize,
  ) -> Tail {
    let Tail { first, at, .. } = tail;
    let left = after.min(at.abs_diff(to));
    // SAFETY: per the caller. Pointers within the tail move with their pointees, and those of the
    // elements from `first` on lead into it.
    unsafe {
      if after > 0 {
        let base = Bump::ptr(sink.buf());
        ptr::copy(base.add(at), base.add(to), after);
        base.add(if to > at { at } else { at + after - left }).write_bytes(0, left);
        shift::<T, _>(sink.buf(), self.elem::<T>(first), self.len - first, distance(at, to));
      }
      self.cap = (to - self.elem::<T>(0)) / size_of::<T>();
      sink.write_len::<O>(self.head - size_of::<O>(), self.cap);
    }
    Tail { at: to, ..tail }
  }

  /// Writes the length of the list, and links `at` to it. Its capacity is in the header already:
  /// what makes room writes it, and that of a loaded list is never read.
  ///
  /// # Safety
  /// `self` is a block of `T`s in the sink's buffer whose first `len` elements are valid, and
  /// `at` holds a `Near<[T], O>` there.
  #[inline]
  pub unsafe fn finish<S: Storage>(&self, sink: &mut Sink<S>, at: usize) {
    // SAFETY: per the caller.
    unsafe {
      sink.write_len::<O>(self.head, self.len);
      sink.link::<O>(at, self.head);
    }
  }
}
