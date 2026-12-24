//! What another macro can do to a type that `#[flat]` has read, for the tests of `nearest`.

use proc_macro::TokenStream;

/// Puts its argument in place of the item below it.
#[proc_macro_attribute]
pub fn becomes(item: TokenStream, _: TokenStream) -> TokenStream {
  item
}
