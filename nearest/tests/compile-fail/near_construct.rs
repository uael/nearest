//! A `Near` has no constructor.
use nearest::Near;

fn main() {
  let _ = Near::<u32> { off: loop {}, _t: std::marker::PhantomData };
}
