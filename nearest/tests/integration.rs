//! The integration tests, with every region in the global allocator; `user_alloc.rs` runs them
//! again with an allocator written there.
#![expect(clippy::many_single_char_names, reason = "short names for regions and models")]

/// The allocator of every region: the global one.
type Store = nearest::Buf<std::alloc::Global>;

include!("common/integration.rs");

// ---------------------------------------------------------------------------------------------
// The global allocator

/// The block does not move until the region holds more than was reserved.
#[test]
fn reserve_makes_room_up_front() {
  let mut r = nearest::Region::new(Lst::<u32>::new([0]));
  r.reserve(4096);
  let root = std::ptr::from_ref(&*r);
  for i in 1..200 {
    r.edit().items().push(i);
  }
  assert!(r.byte_len() <= 4096 && std::ptr::eq(std::ptr::from_ref(&*r), root));
  assert!(r.items.iter().copied().eq(0..200));
}

mod every {
  use nearest::{Near, flat};

  /// Methods for every type, with names that the handles have.
  pub trait Every {
    fn set<V>(&self, _: V) {}
    fn update<V>(&self, _: V) {}
  }
  impl<T: ?Sized> Every for T {}

  #[flat]
  pub struct Named {
    pub id: u32,
    pub name: Near<str>,
  }
}

/// The code that `#[flat]` writes calls the methods of `nearest`, also where a trait gives those
/// names to every type.
#[test]
fn a_trait_takes_no_call_of_the_generated_code() {
  use every::{Every, Named};
  ().set(0);
  ().update(0);
  let mut r = region(Named::new(1, "one"));
  r.edit().set(Named::new(2, "two"));
  let set = (r.id, r.name.to_string());
  r.edit().update(|_| Named::new(3, "three"));
  assert_eq!([set, (r.id, r.name.to_string())], [(2, "two".into()), (3, "three".into())]);
}
