//! The proof that a place is written belongs to that place alone.
use std::cell::Cell;

use nearest::{Emit, Slot};

/// Writes its value, and keeps the proof for a place that it does not write.
struct Keep<'k, W>(&'k Cell<Option<W>>);

impl<W> Emit<u32> for Keep<'_, W> {
  fn emit<S: Slot<u32>>(self, slot: S) -> S::Written {
    self.0.set(Some(1_u32.emit(slot)));
    panic!("kept")
  }
}

/// Returns a proof that it was given.
struct Forge<W>(W);

impl<W> Emit<u32> for Forge<W> {
  fn emit<S: Slot<u32>>(self, _: S) -> S::Written {
    self.0
  }
}

fn main() {}
