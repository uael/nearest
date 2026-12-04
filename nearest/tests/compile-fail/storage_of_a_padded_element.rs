//! An array of `MaybeUninit<U>` is a storage only for `U` = `Word`: a move keeps only the bytes
//! of `U` that are not padding, so the bytes of a region in an array of a padded `U` would not
//! move with it.
use core::mem::MaybeUninit;

use nearest::Region;

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct Padded(u8);

fn main() {
  let _ = Region::new_in(1u32, [MaybeUninit::<Padded>::uninit(); 8]);
}
