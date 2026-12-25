//! The `#[flat]` attribute of the [`nearest`](https://docs.rs/nearest) crate, re-exported as
//! `nearest::flat`. Use it from there.

use std::mem;

use proc_macro2::{Delimiter, Group, Ident, Literal, Span, TokenStream, TokenTree};
use quote::{ToTokens, format_ident, quote, quote_spanned};
use syn::{
  Attribute, Data, DeriveInput, Error, Fields, GenericArgument, GenericParam, LitStr, Member,
  PathArguments, Token, Type, Visibility, WherePredicate, ext::IdentExt, meta::ParseNestedMeta,
  parse::Parser, parse_macro_input, parse_quote, punctuated::Punctuated, spanned::Spanned,
};

/// Makes a struct or enum storable in a `nearest` region. See `nearest::flat`.
#[proc_macro_attribute]
pub fn flat(
  attr: proc_macro::TokenStream,
  item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
  let item = parse_macro_input!(item as DeriveInput);
  let code = Flat::read(attr.into(), item).map(|flat| flat.expand());
  code.unwrap_or_else(Error::into_compile_error).into()
}

/// A type marked `#[flat]`, as it is read.
struct Flat {
  /// The type as the user gets it: without `#[flat(..)]`, with the bounds and the attributes that
  /// the rest needs.
  item: DeriveInput,
  /// `X<T>`: the type where `Self` is another one.
  this: TokenStream,
  /// Its variants. A struct is one, without a name.
  variants: Vec<Variant>,
}

/// A variant of an enum, or a struct. Below its tag stand its fields, in columns, as `quote`
/// repeats them.
#[derive(Default)]
struct Variant {
  name: Option<Ident>,
  index: usize,
  /// What the docs call it: `X::V`, or a `X`.
  title: String,
  /// Its constructor, if it has fields.
  ctor: Option<Ident>,
  /// The statement that writes its tag at `at`: nothing for a struct.
  tag: TokenStream,
  /// What its fields stand between, if it is written with braces or parentheses.
  form: Option<Delimiter>,

  members: Vec<Member>,
  vis: Vec<Visibility>,
  /// The type of each field, as it is written in the type.
  types: Vec<Type>,
  /// The same without `Self`, for the signatures that the user reads.
  shown: Vec<TokenStream>,
  /// The same by its home, `<X as Field<I, K>>::Type`, for the code that relies on it.
  ///
  /// The type of a field is written once, in an `impl Field<I, K> for X` beside the type, where it
  /// means what it means in the type. Written again it could mean another type: a name that this
  /// macro gives to an item too, or a macro whose second answer differs.
  homes: Vec<TokenStream>,
  /// Where the field is, in the type that the compiler has.
  offsets: Vec<TokenStream>,
  /// The field in a pattern: `__f0`, `__f1`, ..
  binds: Vec<Ident>,
  /// The parameter of the constructor.
  args: Vec<Ident>,
  /// The type parameter of the builder: `__F0`, `__F1`, ..
  params: Vec<Ident>,
  /// What the constructor takes for the field, a bound.
  takes: Vec<TokenStream>,
  /// What a builder writes for the field, from its `binds`.
  writes: Vec<TokenStream>,
  /// The `Ref` of the field, from a handle whose `__place` is that of the value.
  refs: Vec<TokenStream>,
}

impl Flat {
  /// Reads the type, and refuses one that a region cannot hold.
  fn read(attr: TokenStream, mut item: DeriveInput) -> syn::Result<Self> {
    let mut args = Args::default();
    syn::meta::parser(read_args(&mut args, Place::Type)).parse2(attr)?;
    let rename = take_args(&mut item.attrs, Place::Type, args)?.rename;
    // A type marked `#[pin_v2]` cannot have the bounded `Unpin` impl written below, which a pinned
    // value of a type that holds a pointer needs. One that another macro adds after this one runs
    // meets the impl instead, and the compiler rejects the two.
    if let Some(a) = item.attrs.iter().find(|a| a.path().is_ident("pin_v2")) {
      let msg = "a `#[flat]` type cannot be `#[pin_v2]`: it is `Unpin` exactly when its fields \
                 are, by an impl that such a type cannot have";
      return Err(Error::new_spanned(a, msg));
    }
    if let Some(l) = item.generics.lifetimes().next() {
      return Err(Error::new_spanned(l, "`#[flat]` types are `'static`: no lifetime parameters"));
    }
    // Every type parameter is `Flat`, added to the bounds that the user wrote on it. On the type,
    // so that every impl has the bound, those that the derives of `core` write too (`Debug` reads
    // the pointees, whose types need a layout), and the user does not write it.
    for param in item.generics.type_params_mut() {
      param.bounds.push(parse_quote!(::nearest::Flat));
    }
    let params: Vec<Ident> = item.generics.type_params().map(|p| p.ident.clone()).collect();
    let (ident, args) = (&item.ident, item.generics.split_for_impl().1);
    let this = quote!(#ident #args);
    let variants = match &mut item.data {
      Data::Union(u) => {
        return Err(Error::new(u.union_token.span, "`#[flat]` does not support unions"));
      }
      Data::Struct(s) => {
        let ctor = constructor(&s.fields, rename, format_ident!("new"), &mut vec![])?;
        let v = Variant { title: format!("a `{ident}`"), ctor, ..Variant::default() };
        vec![v.with_fields(&mut s.fields, &this, &params)?]
      }
      Data::Enum(e) => {
        if let Some(v) = e.variants.iter().nth(256) {
          return Err(Error::new_spanned(v, "`#[flat]` enums have at most 256 variants"));
        }
        if let Some(name) = rename {
          let msg = "an enum has a constructor for each variant: write `rename` there";
          return Err(Error::new_spanned(name, msg));
        }
        if e.variants.is_empty() {
          return Err(Error::new_spanned(ident, "`#[flat]` enums need at least one variant"));
        }
        let fieldless = e.variants.iter().all(|v| v.fields.is_empty());
        let mut ctors = vec![];
        let variant = |(index, v): (usize, &mut syn::Variant)| {
          let rename = take_args(&mut v.attrs, Place::Variant, Args::default())?.rename;
          if let Some((eq, expr)) = &v.discriminant {
            let msg = "`#[flat]` numbers variants in order";
            return Err(Error::new_spanned(quote!(#eq #expr), msg));
          }
          let ctor = constructor(&v.fields, rename, snake(&v.ident), &mut ctors)?;
          let name = &v.ident;
          // Without fields, the tag that the compiler gives to the name of the variant.
          let tag = if fieldless {
            quote!(Self::#name {} as ::core::primitive::u8)
          } else {
            Literal::u8_suffixed(index as u8).to_token_stream()
          };
          let tag = quote! {
            ::nearest::Emit::<::core::primitive::u8>::emit(
              #tag,
              ::nearest::__private::Blank::new(__sink, __at),
            );
          };
          let (title, name) = (format!("`{ident}::{name}`"), Some(name.clone()));
          let read = Variant { name, index, title, ctor, tag, ..Variant::default() };
          read.with_fields(&mut v.fields, &this, &params)
        };
        e.variants.iter_mut().enumerate().map(variant).collect::<syn::Result<_>>()?
      }
    };
    let is_enum = matches!(item.data, Data::Enum(_));
    if !has_repr(&item.attrs, is_enum)? {
      let repr = if is_enum { parse_quote!(#[repr(u8)]) } else { parse_quote!(#[repr(C)]) };
      item.attrs.insert(0, repr);
    }
    // The type is a `Pun` type: its layout and its valid values, for `puns` (the crate that
    // `nearest` re-exports), which checks loaded bytes, reads a value as another type, and reads
    // the `#[pun(..)]` attributes of the user. First, so that those come after the derive. Bounded
    // by the bounds of the type, and by nothing that the derive would find from the fields: through
    // pointers, the bounds of types that hold each other would go round in a circle. Each type
    // parameter is bounded by `Pun` by name, though `Flat` implies it, since the derive reads the
    // text of a bound: a type with a parameter that it does not see as `Pun` has no identity.
    // `puns` does not know then that a pointer leads to the same type, checks the pointees nested
    // in each other, and refuses valid bytes a few levels deep. `puns` takes `bound` only where
    // there are bounds to write: an enum without fields has no type parameter.
    let bound = (!params.is_empty()).then(|| quote!(, bound(#(#params: ::nearest::puns::Pun),*)));
    item.attrs.insert(0, parse_quote!(#[pun(crate = ::nearest::puns #bound)]));
    item.attrs.insert(0, parse_quote!(#[derive(::nearest::puns::Pun)]));
    Ok(Self { item, this, variants })
  }

  /// The generated code: the type and the types beside it that the user names, then the rest, in an
  /// anonymous constant.
  fn expand(&self) -> TokenStream {
    let Self { item, this, variants } = self;
    let (params, _, wheres) = self.item.generics.split_for_impl();
    let homes = variants.iter().map(|v| {
      let (i, ks, types) = (v.index, 0..v.types.len(), &v.types);
      quote!(#(
        #[doc(hidden)]
        impl #params ::nearest::__private::Field<#i, #ks> for #this #wheres { type Type = #types; }
      )*)
    });
    let (builders, ctors): (TokenStream, TokenStream) =
      variants.iter().filter_map(|v| self.builder(v)).unzip();
    // `XInit`, the builder of a struct, is for the user. Those of an enum are not.
    let (init, builders) =
      if self.is_enum() { (None, Some(builders)) } else { (Some(builders), None) };
    let (pin, project) = self.pinned().unzip();
    let [view, getters, handles] = self.getters();
    let (unpin, flat, handle) = (self.unpin(), self.flat_impl(), self.handle(&getters));
    quote! {
      #item
      #view
      #pin
      #init
      #(#homes)*
      const _: () = {
        #unpin
        #builders
        #flat
        impl #params #this #wheres {
          #ctors
          #project
        }
        #handle
        #handles
      };
    }
  }

  /// The parameters, the arguments and the `where` clause of the type, with more parameters and
  /// more bounds.
  fn generics(&self, params: &TokenStream, bounds: &TokenStream) -> [TokenStream; 3] {
    let mut generics = self.item.generics.clone();
    let params: Punctuated<GenericParam, Token![,]> = parse_quote!(#params);
    let bounds: Punctuated<WherePredicate, Token![,]> = parse_quote!(#bounds);
    generics.params.extend(params);
    generics.make_where_clause().predicates.extend(bounds);
    let (params, args, wheres) = generics.split_for_impl();
    [params.to_token_stream(), args.to_token_stream(), wheres.to_token_stream()]
  }

  /// Those of its handle: `'e` is the edit, and the last parameter the storage of the region.
  fn handle_generics(&self, bounds: &TokenStream) -> [TokenStream; 3] {
    self.generics(&quote!('e, __NearestStorage: ::nearest::Storage + 'e), bounds)
  }

  const fn is_enum(&self) -> bool {
    matches!(self.item.data, Data::Enum(_))
  }

  fn has_fields(&self) -> bool {
    self.variants.iter().any(|v| !v.members.is_empty())
  }

  /// What the compiler must say of the type before anything of it is written or edited.
  fn check(&self) -> TokenStream {
    let (this, n) = (&self.this, self.variants.len());
    let tags = match (self.is_enum(), self.has_fields()) {
      (false, _) => None,
      (true, false) => Some(quote!(::nearest::__private::byte_tag::<#this>();)),
      (true, true) => Some(quote!(::nearest::__private::numbered::<#this, #n>();)),
    };
    quote!(::nearest::__private::fits::<#this>(); #tags)
  }

  /// The builder of a variant with fields, a struct of the builders of its fields, and the
  /// constructor, which returns it. That of a struct is `XInit`.
  fn builder(&self, v: &Variant) -> Option<(TokenStream, TokenStream)> {
    let Self { item: DeriveInput { vis, ident, .. }, this, .. } = self;
    let Variant { title, tag, members, homes, offsets, binds, args, params, takes, writes, .. } = v;
    let (ctor, check) = (v.ctor.as_ref()?, self.check());
    let name = v.name.as_ref();
    // As arguments, from which `format_ident` takes the `r#`: it does not from `{ident}`.
    let name =
      name.map_or_else(|| format_ident!("{}Init", ident), |v| format_ident!("__NearestBuild{}", v));
    let doc = format!(
      "The fields of {title}, as builders, by name and in any order: written as \
       `{ident}::{ctor}` writes them."
    );
    // A user cannot name the builder of a variant, so a compiler error does not suggest it.
    let (sees, doc, hide) = if self.is_enum() {
      (&Visibility::Inherited, None, Some(quote!(#[diagnostic::do_not_recommend])))
    } else {
      (vis, Some(quote!(#[doc = #doc])), None)
    };
    let head = quote!(#doc #sees struct #name<#(#params),*>);
    let decl = v.declare(&head, Some(&quote!()), &vec![sees; members.len()], params, "");
    let [impl_params, _, wheres] = self.generics(&quote!(#(#params: #takes),*), &quote!());
    // SAFETY: the caller allocated `at` for an `X`: the tag, then every field at its offset.
    let builder = quote! {
      #decl
      #hide
      impl #impl_params ::nearest::Emit<#this> for #name<#(#params),*> #wheres {
        fn emit<__NearestSlot: ::nearest::Slot<#this>>(
          self,
          mut __slot: __NearestSlot,
        ) -> __NearestSlot::Written {
          #check
          let Self { #(#members: #binds),* } = self;
          unsafe {
            let (__sink, __at) = ::nearest::Slot::open(&mut __slot);
            #tag
            #(::nearest::Emit::<#homes>::emit(
              #writes,
              ::nearest::__private::Blank::new(__sink, __at + #offsets),
            );)*
            ::nearest::Slot::written(__slot)
          }
        }
      }
    };
    let doc = format!("Builds {title} from its fields, in declaration order.");
    // One parameter per field is the point of a constructor.
    let lint = (args.len() > 7).then(|| quote!(#[allow(clippy::too_many_arguments)]));
    let ctor = quote! {
      #[doc = #doc]
      #lint
      #vis const fn #ctor(#(#args: impl #takes),*) -> impl ::nearest::Emit<Self> {
        #check
        #name { #(#members: #args),* }
      }
    };
    Some((builder, ctor))
  }

  /// `XPin`, the fields of a pinned value, pinned, and `project`, which returns it.
  fn pinned(&self) -> Option<(TokenStream, TokenStream)> {
    if !self.has_fields() {
      return None;
    }
    let Self { item: DeriveInput { vis, ident, .. }, variants, .. } = self;
    let name = format_ident!("{}Pin", ident);
    let [params, args, wheres] = self.generics(&quote!('a), &quote!());
    let pins = |v: &Variant| -> Vec<_> {
      v.shown.iter().map(|ty| quote!(::core::pin::Pin<&'a mut #ty>)).collect()
    };
    let decl = if self.is_enum() {
      let doc = format!(
        "The variant of a pinned `{ident}`, with its fields pinned. Returned by `project`."
      );
      let variants = variants.iter().map(|v| {
        let (doc, name) = (format!("{}.", v.title), &v.name);
        v.declare(&quote!(#[doc = #doc] #name), None, &v.vis, &pins(v), ", pinned")
      });
      quote!(#[doc = #doc] #vis enum #name #params #wheres { #(#variants),* })
    } else {
      let doc = format!("The fields of a pinned `{ident}`, pinned. Returned by `project`.");
      let (v, head) = (&variants[0], quote!(#[doc = #doc] #vis struct #name #params));
      v.declare(&head, Some(&wheres), &v.vis, &pins(v), ", pinned")
    };
    let arms = variants.iter().map(|v| {
      let (Variant { members, binds, .. }, from, to) = (v, v.path(&quote!(Self)), v.path(&name));
      quote! {
        #from { #(#members: #binds),* } => {
          #(let #binds = ::core::pin::Pin::new_unchecked(#binds);)*
          #to { #(#members: #binds),* }
        }
      }
    });
    // SAFETY: the fields of a pinned value are pinned, and nothing moves out of them.
    let project = quote! {
      /// The fields of a pinned value, pinned, all at once.
      #vis const fn project<'a>(self: ::core::pin::Pin<&'a mut Self>) -> #name #args {
        unsafe {
          match ::core::pin::Pin::get_unchecked_mut(self) { #(#arms)* }
        }
      }
    };
    Some((decl, project))
  }

  /// `Unpin` for the type exactly when its fields are, since a pinned value must keep its pointers.
  /// A bound on all the fields says so, and makes any impl written by hand a conflict.
  fn unpin(&self) -> TokenStream {
    let homes = self.variants.iter().flat_map(|v| &v.homes);
    let [params, args, wheres] = self.generics(&quote!('a), &quote!());
    let unpin = quote!(__NearestFields #args: ::core::marker::Unpin);
    let (this, [_, _, all_unpin]) = (&self.this, self.generics(&quote!('a), &unpin));
    quote! {
      #[allow(dead_code)]
      struct __NearestFields #params (::core::marker::PhantomData<&'a ()>, #(#homes),*) #wheres;
      impl #params ::core::marker::Unpin for #this #all_unpin {}
    }
  }

  /// `unsafe impl Flat`.
  fn flat_impl(&self) -> TokenStream {
    let (this, variants, check) = (&self.this, &self.variants, self.check());
    let (params, _, wheres) = self.item.generics.split_for_impl();
    let handle = {
      let [_, args, _] = self.handle_generics(&quote!());
      quote!(__NearestEdit #args)
    };
    let homes = variants.iter().flat_map(|v| &v.homes);
    // SAFETY: as for the builders, from the fields of a value.
    let store = variants.iter().map(|v| {
      let (Variant { tag, members, binds, offsets, .. }, path) = (v, v.path(&quote!(Self)));
      quote! {
        #path { #(#members: #binds),* } => {
          #tag
          #(::nearest::Flat::store(#binds, __sink, __at + #offsets);)*
        }
      }
    });
    // SAFETY: the caller has a valid `X` at `at`. The variant is read there by its name, so it is
    // one of the type that the compiler has.
    let shift = variants.iter().map(|v| {
      let (Variant { homes, offsets, .. }, path) = (v, v.path(&quote!(Self)));
      quote! {
        #path { .. } => {
          #(<#homes as ::nearest::Flat>::shift(__base, __at + #offsets, __d);)*
        }
      }
    });
    quote! {
      unsafe impl #params ::nearest::Flat for #this #wheres {
        type Edit<'e, __NearestStorage: ::nearest::Storage + 'e> = #handle;
        type Value = Self;
        fn wrap(__value: impl ::nearest::Emit<Self>) -> impl ::nearest::Emit<Self> {
          __value
        }
        type Ref<'a, 'e: 'a, __NearestStorage: ::nearest::Storage + 'e> = &'a mut #handle;
        fn reference<'a, 'e: 'a, __NearestStorage: ::nearest::Storage + 'e>(
          __edit: &'a mut #handle,
        ) -> &'a mut #handle {
          __edit
        }
        const REACH: ::core::primitive::u64 =
          ::nearest::__private::reach(&[#(<#homes as ::nearest::Flat>::REACH),*]);
        unsafe fn edit<'a, 'e: 'a, __NearestStorage: ::nearest::Storage + 'e>(
          __buf: *mut ::nearest::__private::Bump<__NearestStorage>,
          __at: ::core::primitive::usize,
        ) -> &'a mut #handle {
          #check
          // SAFETY: per the caller. The handle is a `repr(transparent)` `Place`, so a reference to
          // one is a reference to the other, with the same position as its slice length.
          unsafe {
            &mut *(::core::ptr::from_mut(
              ::nearest::Place::<'e, Self, __NearestStorage>::new(__buf, __at)
            ) as *mut #handle)
          }
        }
        unsafe fn store<__NearestStorage: ::nearest::Storage>(
          &self,
          __sink: &mut ::nearest::__private::Sink<__NearestStorage>,
          __at: ::core::primitive::usize,
        ) {
          #check
          unsafe {
            match self { #(#store)* }
          }
        }
        unsafe fn shift(
          __base: *mut ::core::primitive::u8,
          __at: ::core::primitive::usize,
          __d: ::core::primitive::isize,
        ) {
          unsafe {
            match *__base.add(__at).cast::<Self>() { #(#shift)* }
          }
        }
      }
    }
  }

  /// What gives the handles of the fields: `XMut`, for an enum, the methods of the handle of the
  /// type, and the handle of each variant with several fields. A struct has a method per field, and
  /// an enum `as_mut`, which returns an `XMut`.
  fn getters(&self) -> [TokenStream; 3] {
    let Self { item: DeriveInput { vis, ident, .. }, this, variants } = self;
    if !self.is_enum() || !self.has_fields() {
      let methods = variants.iter().map(|v| v.getters(&v.vis)).collect();
      return [quote!(), methods, quote!()];
    }
    let (params, _, wheres) = self.item.generics.split_for_impl();
    let [handle_params, handle_args, handle_wheres] = self.handle_generics(&quote!());
    let view = format_ident!("{}Mut", ident);
    let mut handles = quote!();
    let (variants, arms): (Vec<_>, Vec<_>) = (variants.iter())
      .filter_map(|v| {
        let Variant { index, title, shown, refs, .. } = v;
        let name = v.name.as_ref()?;
        let (holds, value) = match (&shown[..], &refs[..]) {
          ([], _) => (quote!(), quote!()),
          ([ty], [r]) => {
            (quote!((<#ty as ::nearest::Flat>::Ref<'a, 'e, __NearestStorage>)), quote!((#r)))
          }
          // Two handles cannot be live at once: one handle has a method per field. It is a `Place`
          // of a type that is not `Flat`, so even code that can reach its field gets no `set` or
          // `replace` that could change the variant under it. `Variant` names it for the user.
          _ => {
            let handle = format_ident!("__NearestEdit{}", name);
            let (doc, getters) =
              (format!("The fields of {title}."), v.getters(&vec![vis; refs.len()]));
            handles.extend(quote! {
              #[doc = #doc]
              #[repr(transparent)]
              #vis struct #handle #handle_params #handle_wheres {
                __place: ::nearest::Place<'e, ::core::marker::PhantomData<#this>, __NearestStorage>,
              }
              impl #params ::nearest::__private::Variant<#index> for #this #wheres {
                type Edit<'e, __NearestStorage: ::nearest::Storage + 'e> = #handle #handle_args;
              }
              impl #handle_params #handle #handle_args #handle_wheres { #getters }
            });
            let named = quote!(<#this as ::nearest::__private::Variant<#index>>);
            (
              quote!((&'a mut #named::Edit<'e, __NearestStorage>)),
              // SAFETY: the `match` found this variant, which cannot change while the handle
              // borrows this one. Both are a `repr(transparent)` `Place`, so a reference to one is
              // a reference to the other, with the same position as its slice length.
              quote!((unsafe {
                &mut *(::core::ptr::from_mut(&mut self.__place) as *mut #handle #handle_args)
              })),
            )
          }
        };
        let doc = format!("{title}.");
        Some((
          quote!(#[doc = #doc] #name #holds),
          quote!(#ident::#name { .. } => #view::#name #value),
        ))
      })
      .unzip();
    let of_view = quote!('a, 'e: 'a, __NearestStorage: ::nearest::Storage + 'e);
    let [params, args, wheres] = self.generics(&of_view, &quote!());
    let doc = format!(
      "The variant of a `{ident}` in a region, holding the handles of its fields. Returned by \
       `as_mut` on `Edit<'e, {ident}, S>`."
    );
    let decl = quote!(#[doc = #doc] #vis enum #view #params #wheres { #(#variants),* });
    let as_mut = quote! {
      /// The variant, holding the handles of its fields.
      #vis fn as_mut<'a>(&'a mut self) -> #view #args {
        match &**self { #(#arms),* }
      }
    };
    [decl, as_mut, handles]
  }

  /// The handle of the type, with the methods `getters` of its fields.
  fn handle(&self, getters: &TokenStream) -> TokenStream {
    let Self { item: DeriveInput { vis, ident, .. }, this, variants } = self;
    let [params, args, wheres] = self.handle_generics(&quote!());
    let [_, _, copy] = self.handle_generics(&quote!(for<'a> #this: ::core::marker::Copy));
    let doc = format!("The handle of a `{ident}` in a region: `Edit<'e, {ident}>`.");
    // Its field has a name, since a `.0` would hide that of a tuple struct, which it derefs to.
    // A closure that makes each variant from its fields, which nothing calls. It compiles only if
    // the homes are the types of the fields of the type that the compiler has, which an attribute
    // after this one can change: no stored type coerces to another. It also tells the dead-code
    // lint that a variant is built. It stands in a safe function: an attribute can also turn a
    // struct into a union, of which safe code writes one field and this macro reads another, and
    // outside `unsafe` no field of a union is borrowed.
    let made = variants.iter().filter(|v| !v.members.is_empty()).map(|v| {
      let (Variant { members, homes, binds, .. }, path) = (v, v.path(ident));
      let reads =
        v.name.is_none().then(|| quote!(let _ = |__x: &#this| { #(let _ = &__x.#members;)* };));
      let make = quote!(|#(#binds),*| #path { #(#members: #binds),* });
      quote!(let _: fn(#(#homes),*) -> #this = #make; #reads)
    });
    quote! {
      #[doc = #doc]
      #[repr(transparent)]
      #vis struct __NearestEdit #params #wheres {
        __place: ::nearest::Place<'e, #this, __NearestStorage>,
      }
      impl #params __NearestEdit #args #wheres {
        /// Writes `value` over the value, like `*place = value`.
        #vis fn set(&mut self, __value: impl ::nearest::Emit<#this>) {
          ::nearest::Place::set(&mut self.__place, __value);
        }
        /// Writes `value` over the value and returns the old one, like `mem::replace`.
        #vis fn replace(
          &mut self,
          __value: impl ::nearest::Emit<#this>,
        ) -> ::nearest::Old<'e, #this, __NearestStorage> {
          ::nearest::Place::replace(&mut self.__place, __value)
        }
        /// Writes over the value what `f` builds from the old one, which moves into it.
        #vis fn update<'a, __NearestNew: ::nearest::Emit<#this>>(
          &'a mut self,
          __f: impl ::core::ops::FnOnce(
            ::nearest::Old<'a, #this, __NearestStorage>,
          ) -> __NearestNew,
        ) {
          ::nearest::Place::update(&mut self.__place, __f);
        }
        /// The value, pinned: a view in which several fields can be borrowed at once (see
        /// `project`). Nothing can be pushed, built or moved through it.
        #vis fn pin(&mut self) -> ::core::pin::Pin<&mut #this> {
          ::nearest::Place::pin(&mut self.__place)
        }
        #getters
      }
      impl #params ::nearest::Handle<'e, #this, __NearestStorage> for __NearestEdit #args #wheres {
        fn place(__this: &mut Self) -> &mut ::nearest::Place<'e, #this, __NearestStorage> {
          #(#made)*
          &mut __this.__place
        }
      }
      impl #params ::core::ops::Deref for __NearestEdit #args #wheres {
        type Target = #this;
        fn deref(&self) -> &#this {
          ::nearest::Place::value(&self.__place)
        }
      }
      impl #params ::core::ops::DerefMut for __NearestEdit #args #copy {
        fn deref_mut(&mut self) -> &mut #this {
          ::nearest::Place::value_mut(&mut self.__place)
        }
      }
    }
  }
}

impl Variant {
  /// Reads its fields, those of the type `this`, whose type parameters are `type_params`.
  fn with_fields(
    mut self,
    fields: &mut Fields,
    this: &TokenStream,
    type_params: &[Ident],
  ) -> syn::Result<Self> {
    self.form = match fields {
      Fields::Named(_) => Some(Delimiter::Brace),
      Fields::Unnamed(_) => Some(Delimiter::Parenthesis),
      Fields::Unit => None,
    };
    self.members = fields.members().collect();
    for (k, f) in fields.iter_mut().enumerate() {
      let into = take_args(&mut f.attrs, Place::Field, Args::default())?.into;
      let (i, ty, member) = (self.index, &f.ty, &self.members[k]);
      if let Some(span) = into
        && is_pointer(ty)
      {
        let msg = "`into` is for plain data: the parameter of a pointer takes a builder of its \
                   pointee";
        return Err(Error::new(span, msg));
      }
      let bind = format_ident!("__f{k}");
      // An error about the type points at the field.
      let span = ty.span().resolved_at(Span::call_site());
      let home = quote_spanned!(span=> <#this as ::nearest::__private::Field<#i, #k>>::Type);
      let offset = if self.name.is_some() {
        quote!(const { ::nearest::__private::variant_offset::<#this>(#i, #k) })
      } else {
        quote!(::core::mem::offset_of!(#this, #member))
      };
      let (takes, writes) = parameter(ty, into.is_some(), &bind, type_params);
      // SAFETY: a valid `X` has this field at its offset, in the variant that the `match` found.
      self.refs.push(quote! {
        <#home as ::nearest::Flat>::reference(unsafe {
          ::nearest::Place::field::<#home>(&mut self.__place, #offset)
        })
      });
      self.vis.push(f.vis.clone());
      self.types.push(ty.clone());
      self.shown.push(unself(ty.to_token_stream(), this));
      self.homes.push(home);
      self.offsets.push(offset);
      // Where the user wrote it, but another name than the field's, as clippy wants of `a: a`.
      let mut arg = f.ident.clone().unwrap_or_else(|| format_ident!("_{k}"));
      arg.set_span(arg.span().resolved_at(Span::mixed_site()));
      self.args.push(arg);
      self.binds.push(bind);
      self.params.push(format_ident!("__F{k}"));
      self.takes.push(unself(takes, this));
      self.writes.push(unself(writes, this));
    }
    Ok(self)
  }

  /// Its path, where the type is `ty`.
  fn path(&self, ty: &impl ToTokens) -> TokenStream {
    let name = self.name.iter();
    quote!(#ty #(::#name)*)
  }

  /// The declaration `head` of a variant with its fields, whose types are `types`: `{ a: A }`,
  /// `(A)`, or nothing. That of a struct has a `where` clause. The docs of a field end with `note`.
  fn declare(
    &self,
    head: &TokenStream,
    wheres: Option<&TokenStream>,
    vis: &[impl ToTokens],
    types: &[impl ToTokens],
    note: &str,
  ) -> TokenStream {
    let members = &self.members;
    let docs = members.iter().map(|m| format!("`{}`{note}.", m.to_token_stream()));
    match self.form {
      Some(Delimiter::Brace) => {
        quote!(#head #wheres { #(#[doc = #docs] #vis #members: #types),* })
      }
      Some(_) => {
        let end = wheres.map(|wheres| quote!(#wheres;));
        quote!(#head (#(#vis #types),*) #end)
      }
      None => head.clone(),
    }
  }

  /// The methods of a handle whose `__place` is that of the value: one per field, which returns its
  /// handle.
  fn getters(&self, vis: &[impl ToTokens]) -> TokenStream {
    let Self { members, shown, refs, .. } = self;
    let docs = members.iter().map(|m| format!("The handle of `{}`.", m.to_token_stream()));
    let names = members.iter().map(|m| match m {
      // The handle's own methods keep their names.
      Member::Named(id)
        if ["set", "replace", "pin", "update"].iter().any(|own| id.unraw() == own) =>
      {
        format_ident!("{}_", id)
      }
      Member::Named(id) => id.clone(),
      Member::Unnamed(i) => format_ident!("_{}", i.index),
    });
    quote!(#(
      #[doc = #docs]
      #vis fn #names(&mut self) -> <#shown as ::nearest::Flat>::Ref<'_, 'e, __NearestStorage> {
        #refs
      }
    )*)
  }
}

/// What a constructor takes for a field of the type `ty`, a bound, and what is written for its
/// value `p`: for a field marked `#[flat(into)]` anything that converts to it, else what
/// `Flat::Value` says, a builder of the field or, for a `Near<X>`, of the `X` that it allocates.
fn parameter(ty: &Type, into: bool, p: &Ident, params: &[Ident]) -> (TokenStream, TokenStream) {
  let is_param =
    |ty: &Type| matches!(bare(ty), Type::Path(x) if params.iter().any(|t| x.path.is_ident(t)));
  match near_pointee(ty) {
    _ if into => {
      (quote!(::core::convert::Into<#ty>), quote!(::core::convert::Into::<#ty>::into(#p)))
    }
    // The argument infers a type parameter only where it is named, and not through `Value`: the
    // compiler cannot tell of which type it is the `Value`.
    _ if is_param(ty) => (quote!(::nearest::Emit<#ty>), quote!(#p)),
    Some(x) if is_param(x) => (quote!(::nearest::Emit<#x>), quote!(<#ty>::new(#p))),
    _ => (
      quote!(::nearest::Emit<<#ty as ::nearest::Flat>::Value>),
      quote!(<#ty as ::nearest::Flat>::wrap(#p)),
    ),
  }
}

/// Whether the user fixed the layout of the type: `u8` for an enum, `C` or `transparent` for a
/// struct.
fn has_repr(attrs: &[Attribute], is_enum: bool) -> syn::Result<bool> {
  let mut fixed = false;
  for a in attrs.iter().filter(|a| a.path().is_ident("repr")) {
    let tokens = a.meta.require_list()?.tokens.clone();
    if is_enum && tokens.to_string() != "u8" {
      return Err(Error::new_spanned(a, "`#[flat]` enums are `#[repr(u8)]`, the default"));
    }
    for t in tokens {
      match &t {
        TokenTree::Ident(i) if i == "packed" => {
          return Err(Error::new_spanned(a, "`#[flat]` types cannot be packed"));
        }
        TokenTree::Ident(i) if is_enum || i == "C" || i == "transparent" => fixed = true,
        _ => {}
      }
    }
  }
  Ok(fixed)
}

/// The name of the constructor of a struct or a variant, if it has `fields`: the one of
/// `#[flat(rename = "..")]`, or its `own`. `taken` holds those of the variants before it.
fn constructor(
  fields: &Fields,
  rename: Option<Ident>,
  own: Ident,
  taken: &mut Vec<Ident>,
) -> syn::Result<Option<Ident>> {
  if fields.is_empty() {
    let msg = "without fields there is no constructor to rename";
    return rename.map_or(Ok(None), |name| Err(Error::new_spanned(name, msg)));
  }
  let name = rename.unwrap_or(own);
  if name.unraw() == "project" {
    let msg = "`project` is the method `#[flat]` generates for pinned values";
    return Err(Error::new_spanned(name, msg));
  }
  if taken.iter().any(|t| t.unraw() == name.unraw()) {
    let msg = format!(
      "another variant already has the constructor `{name}`: name one with `#[flat(rename = \
       \"..\")]`"
    );
    return Err(Error::new_spanned(name, msg));
  }
  taken.push(name.clone());
  Ok(Some(name))
}

/// Where `#[flat(..)]` is written.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
  Type,
  Variant,
  Field,
}

/// What `#[flat(..)]` says: on a struct or a variant, the name of its constructor; on a field, that
/// its parameter takes `impl Into<..>` (where `into` is written).
#[derive(Default)]
struct Args {
  rename: Option<Ident>,
  into: Option<Span>,
}

/// Reads one argument of `#[flat(..)]` at `place` into `args`, rejecting what does not belong
/// there.
fn read_args(args: &mut Args, place: Place) -> impl FnMut(ParseNestedMeta) -> syn::Result<()> {
  move |meta| {
    if meta.path.is_ident("into") {
      if place != Place::Field {
        return Err(meta.error("`into` is for the parameter of a field: write it there"));
      }
      if args.into.is_some() {
        return Err(meta.error("`into` is given twice"));
      }
      if !meta.input.is_empty() && !meta.input.peek(syn::Token![,]) {
        return Err(meta.error("`into` takes no value"));
      }
      args.into = Some(meta.path.span());
      return Ok(());
    }
    if !meta.path.is_ident("rename") {
      return Err(meta.error(match place {
        Place::Type => "unknown argument: a struct takes `#[flat(rename = \"name\")]`",
        Place::Variant => "unknown argument: a variant takes `#[flat(rename = \"name\")]`",
        Place::Field => "unknown argument: a field takes `#[flat(into)]`",
      }));
    }
    if place == Place::Field {
      return Err(
        meta.error("`rename` names a constructor: write it on the struct or the variant"),
      );
    }
    if args.rename.is_some() {
      return Err(meta.error("`rename` is given twice"));
    }
    let name: LitStr = meta.value()?.parse()?;
    let msg = "`rename` takes the name of a function";
    args.rename = Some(name.parse().map_err(|_| Error::new(name.span(), msg))?);
    Ok(())
  }
}

/// Takes the `#[flat(..)]` attributes out of `attrs` and reads them into `args`.
fn take_args(attrs: &mut Vec<Attribute>, place: Place, mut args: Args) -> syn::Result<Args> {
  if place != Place::Type
    && let Some(a) = attrs.iter().find(|a| a.path().is_ident("cfg"))
  {
    let msg = "`#[flat]` reads a type before the compiler applies `cfg`, so its fields and variants \
               cannot have one: write the whole type once for each `cfg`";
    return Err(Error::new_spanned(a, msg));
  }
  let (ours, others) = mem::take(attrs).into_iter().partition(|a| a.path().is_ident("flat"));
  *attrs = others;
  for a in ours {
    a.parse_nested_meta(read_args(&mut args, place))?;
  }
  Ok(args)
}

/// `X` if `ty` is written `Near<X>` or `Near<X, O>`: any path ending in `Near` with one or two
/// type arguments.
fn near_pointee(ty: &Type) -> Option<&Type> {
  type_arg(ty, "Near", 2)
}

/// Whether `ty` is written as a pointer, `Near<..>` (a list and a string too) or
/// `Option<Near<..>>`.
fn is_pointer(ty: &Type) -> bool {
  near_pointee(ty).or_else(|| type_arg(ty, "Option", 1).and_then(near_pointee)).is_some()
}

/// `ty` without the parentheses around it, and without the group that a macro puts around it.
fn bare(ty: &Type) -> &Type {
  match ty {
    Type::Group(g) => bare(&g.elem),
    Type::Paren(p) => bare(&p.elem),
    ty => ty,
  }
}

/// `X` if `ty` is written `name<X, ..>`: any path ending in `name` with at least one and at most
/// `most` type arguments.
fn type_arg<'t>(ty: &'t Type, name: &str, most: usize) -> Option<&'t Type> {
  let Type::Path(p) = bare(ty) else { return None };
  let last = p.path.segments.last()?;
  match &last.arguments {
    PathArguments::AngleBracketed(a)
      if last.ident == name && (1..=most).contains(&a.args.len()) =>
    {
      match a.args.first() {
        Some(GenericArgument::Type(x)) => Some(x),
        _ => None,
      }
    }
    _ => None,
  }
}

/// `Self` in a field type, spelled out for use outside the type's own `impl`.
fn unself(tokens: TokenStream, self_ty: &TokenStream) -> TokenStream {
  let tree = |t| match t {
    TokenTree::Ident(i) if i == "Self" => self_ty.clone(),
    TokenTree::Group(g) => {
      let mut n = Group::new(g.delimiter(), unself(g.stream(), self_ty));
      n.set_span(g.span());
      TokenTree::Group(n).into()
    }
    t => t.into(),
  };
  tokens.into_iter().map(tree).collect()
}

/// The name of a variant as that of a function: `IntLit` gives `int_lit`, `HTTPServer` gives
/// `http_server`, and a keyword a raw identifier.
fn snake(variant: &Ident) -> Ident {
  let name = variant.unraw().to_string();
  let (mut s, mut last, mut rest) = (String::new(), '_', name.chars().peekable());
  while let Some(c) = rest.next() {
    let starts_word = !last.is_uppercase() || rest.peek().is_some_and(|c| c.is_lowercase());
    if c.is_uppercase() && last != '_' && starts_word {
      s.push('_');
    }
    s.extend(c.to_lowercase());
    last = c;
  }
  match &*s {
    // `project` is the generated method on pinned values.
    "self" | "super" | "crate" | "project" => format_ident!("{s}_", span = variant.span()),
    // syn accepts `gen`, which edition 2024 reserves.
    _ if s == "gen" || syn::parse_str::<Ident>(&s).is_err() => Ident::new_raw(&s, variant.span()),
    _ => Ident::new(&s, variant.span()),
  }
}
