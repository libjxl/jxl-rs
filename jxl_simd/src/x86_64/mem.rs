// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Safe versions of the unaligned load and store intrinsics.
//!
//! They have the names of the intrinsics that they wrap, but take references to arrays instead of
//! raw pointers, so the compiler checks that the memory is valid and has the right size. All the
//! accesses to memory of the x86 vector types go through this module.

use std::arch::x86_64 as arch;

use crate::mem::Lanes;

macro_rules! load {
    ($feature:literal, fn $name:ident(&$mem:ty) -> $vec:ty) => {
        #[target_feature(enable = $feature)]
        #[inline]
        pub(super) fn $name(mem: &$mem) -> $vec {
            // SAFETY: `mem` is valid for reads of its whole size, which is the size that this
            // intrinsic reads. The intrinsic has no alignment requirement.
            unsafe { arch::$name(std::ptr::from_ref(mem).cast()) }
        }
    };
}

macro_rules! store {
    ($feature:literal, fn $name:ident(&mut $mem:ty, $vec:ty)) => {
        #[target_feature(enable = $feature)]
        #[inline]
        pub(super) fn $name(mem: &mut $mem, a: $vec) {
            // SAFETY: `mem` is valid for writes of its whole size, which is the size that this
            // intrinsic writes, and any bit pattern is valid for it. The intrinsic has no
            // alignment requirement.
            unsafe { arch::$name(std::ptr::from_mut(mem).cast(), a) }
        }
    };
}

load!("sse2", fn _mm_loadu_ps(&[f32; 4]) -> arch::__m128);
load!("sse2", fn _mm_loadu_si128(&impl Lanes<16>) -> arch::__m128i);
load!("sse2", fn _mm_loadl_epi64(&impl Lanes<8>) -> arch::__m128i);
store!("sse2", fn _mm_storeu_ps(&mut [f32; 4], arch::__m128));
store!("sse2", fn _mm_storeu_si128(&mut impl Lanes<16>, arch::__m128i));
store!("sse2", fn _mm_storel_epi64(&mut impl Lanes<8>, arch::__m128i));

#[cfg(feature = "avx")]
load!("avx", fn _mm256_loadu_ps(&[f32; 8]) -> arch::__m256);
#[cfg(feature = "avx")]
load!("avx", fn _mm256_loadu_si256(&impl Lanes<32>) -> arch::__m256i);
#[cfg(feature = "avx")]
store!("avx", fn _mm256_storeu_ps(&mut [f32; 8], arch::__m256));
#[cfg(feature = "avx")]
store!("avx", fn _mm256_storeu_si256(&mut impl Lanes<32>, arch::__m256i));

#[cfg(feature = "avx512")]
load!("avx512f", fn _mm512_loadu_ps(&[f32; 16]) -> arch::__m512);
#[cfg(feature = "avx512")]
load!("avx512f", fn _mm512_loadu_si512(&impl Lanes<64>) -> arch::__m512i);
#[cfg(feature = "avx512")]
store!("avx512f", fn _mm512_storeu_ps(&mut [f32; 16], arch::__m512));
#[cfg(feature = "avx512")]
store!("avx512f", fn _mm512_storeu_si512(&mut impl Lanes<64>, arch::__m512i));
