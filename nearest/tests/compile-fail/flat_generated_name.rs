//! A type of a field means the same in the code that `#[flat]` generates as where it is written:
//! here it names a type that has the name of a generated one, with another size.
use nearest::{Buf, flat};
use std::{alloc::Global, marker::PhantomData};

struct __NearestBuildA<T, U>(PhantomData<(T, U)>);
struct __NearestEdit<T>(PhantomData<T>);

#[flat]
enum Builder {
  A(u32, [u8; 1 + size_of::<__NearestBuildA<[u8; 800], u32>>()]),
  B,
}

#[flat]
struct Handle {
  id: u32,
  words: [u8; size_of::<&__NearestEdit<Buf<Global>>>() / size_of::<usize>()],
}

fn main() {}
