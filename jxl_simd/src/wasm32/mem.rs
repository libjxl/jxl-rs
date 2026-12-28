// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Safe versions of the load and store intrinsics.
//!
//! They have the names of the intrinsics that they wrap, but take references to arrays instead of
//! raw pointers, so the compiler checks that the memory is valid and has the right size. This is
//! the only unsafe code of the SIMD128 vector types.

#![allow(unsafe_code)]

use std::arch::wasm32 as arch;
use std::arch::wasm32::v128;

use crate::mem::Lanes;

#[inline(always)]
pub(super) fn v128_load(mem: &impl Lanes<16>) -> v128 {
    // SAFETY: `mem` is valid for reads of 16 bytes, and there is no alignment requirement.
    unsafe { arch::v128_load(std::ptr::from_ref(mem).cast()) }
}

#[inline(always)]
pub(super) fn i32x4_load_extend_i16x4(mem: &[i16; 4]) -> v128 {
    // SAFETY: `mem` is valid for reads of 8 bytes, and there is no alignment requirement.
    unsafe { arch::i32x4_load_extend_i16x4(mem.as_ptr()) }
}

#[inline(always)]
pub(super) fn u32x4_load_extend_u16x4(mem: &[u16; 4]) -> v128 {
    // SAFETY: `mem` is valid for reads of 8 bytes, and there is no alignment requirement.
    unsafe { arch::u32x4_load_extend_u16x4(mem.as_ptr()) }
}

#[inline(always)]
pub(super) fn v128_store(mem: &mut impl Lanes<16>, a: v128) {
    // SAFETY: `mem` is valid for writes of 16 bytes and accepts any bit pattern, and there is no
    // alignment requirement.
    unsafe { arch::v128_store(std::ptr::from_mut(mem).cast(), a) }
}

#[inline(always)]
pub(super) fn v128_store32_lane<const L: usize>(a: v128, mem: &mut impl Lanes<4>) {
    // SAFETY: `mem` is valid for writes of 4 bytes and accepts any bit pattern, and there is no
    // alignment requirement.
    unsafe { arch::v128_store32_lane::<L>(a, std::ptr::from_mut(mem).cast()) }
}

#[inline(always)]
pub(super) fn v128_store64_lane<const L: usize>(a: v128, mem: &mut impl Lanes<8>) {
    // SAFETY: `mem` is valid for writes of 8 bytes and accepts any bit pattern, and there is no
    // alignment requirement.
    unsafe { arch::v128_store64_lane::<L>(a, std::ptr::from_mut(mem).cast()) }
}
