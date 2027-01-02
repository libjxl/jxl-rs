// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Building blocks for safe loads and stores of SIMD vectors.

/// Returns the first `M` groups of `N` elements of `mem`, and ignores the rest.
///
/// Both sizes normally come from the call site: `let [a, b] = chunks(mem)` followed by loads of
/// `a` and `b` checks exactly as many elements as are read.
///
/// Panics if `mem` is too short.
#[inline(always)]
pub(crate) fn chunks<T, const N: usize, const M: usize>(mem: &[T]) -> &[[T; N]; M] {
    let ret = mem.as_chunks().0.first_chunk();
    ret.expect("slice is too short for a SIMD load")
}

/// Mutable version of [`chunks`].
///
/// Panics if `mem` is too short.
#[inline(always)]
pub(crate) fn chunks_mut<T, const N: usize, const M: usize>(mem: &mut [T]) -> &mut [[T; N]; M] {
    let ret = mem.as_chunks_mut().0.first_chunk_mut();
    ret.expect("slice is too short for a SIMD store")
}

/// Arrays that can be loaded from or stored to a vector register of `BYTES` bytes.
///
/// # Safety
/// The type must be exactly `BYTES` bytes long, have no padding, and accept any bit pattern.
#[cfg(not(target_arch = "aarch64"))]
pub(crate) unsafe trait Lanes<const BYTES: usize> {}

#[cfg(not(target_arch = "aarch64"))]
macro_rules! impl_lanes {
    ($($bytes:literal: $($ty:ty),*;)*) => {
        $($(
            const _: () = assert!(size_of::<$ty>() == $bytes);
            // SAFETY: the size is checked above, and arrays of numbers have no padding and accept
            // any bit pattern.
            unsafe impl Lanes<$bytes> for $ty {}
        )*)*
    };
}

#[cfg(not(target_arch = "aarch64"))]
impl_lanes! {
    4: [u8; 4];
    8: [u8; 8], [i16; 4], [u16; 4];
    16: [u8; 16], [i16; 8], [u16; 8], [i32; 4], [u64; 2], [f32; 4];
    32: [u8; 32], [i16; 16], [u16; 16], [i32; 8], [u64; 4];
    64: [u8; 64], [i16; 32], [u16; 32], [i32; 16], [u64; 8];
}
