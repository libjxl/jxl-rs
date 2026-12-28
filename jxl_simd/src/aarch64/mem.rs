// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Safe versions of the load and store intrinsics.
//!
//! They have the names of the intrinsics that they wrap, but take references to arrays instead of
//! raw pointers, so the compiler checks that the memory is valid and has the right size. All the
//! accesses to memory of the NEON vector types go through this module.

use std::arch::aarch64 as arch;

macro_rules! load {
    ($(fn $name:ident(&[$ty:ty; $len:literal]) -> $vec:ident;)*) => {
        $(
            const _: () = assert!(size_of::<[$ty; $len]>() == size_of::<arch::$vec>());

            #[target_feature(enable = "neon")]
            #[inline]
            pub(super) fn $name(mem: &[$ty; $len]) -> arch::$vec {
                // SAFETY: `mem` is valid for reads of its whole size, which is the size that this
                // intrinsic reads. The intrinsic only needs the alignment of the elements.
                unsafe { arch::$name(mem.as_ptr()) }
            }
        )*
    };
}

macro_rules! store {
    ($(fn $name:ident(&mut [$ty:ty; $len:literal], $vec:ident);)*) => {
        $(
            const _: () = assert!(size_of::<[$ty; $len]>() == size_of::<arch::$vec>());

            #[target_feature(enable = "neon")]
            #[inline]
            pub(super) fn $name(mem: &mut [$ty; $len], a: arch::$vec) {
                // SAFETY: `mem` is valid for writes of its whole size, which is the size that this
                // intrinsic writes. The intrinsic only needs the alignment of the elements.
                unsafe { arch::$name(mem.as_mut_ptr(), a) }
            }
        )*
    };
}

load! {
    fn vld1_s16(&[i16; 4]) -> int16x4_t;
    fn vld1_u16(&[u16; 4]) -> uint16x4_t;
    fn vld1q_f32(&[f32; 4]) -> float32x4_t;
    fn vld1q_s16(&[i16; 8]) -> int16x8_t;
    fn vld1q_s32(&[i32; 4]) -> int32x4_t;
    fn vld1q_u8(&[u8; 16]) -> uint8x16_t;
    fn vld1q_u16(&[u16; 8]) -> uint16x8_t;
    fn vld1q_u64(&[u64; 2]) -> uint64x2_t;
    fn vld2q_f32(&[f32; 8]) -> float32x4x2_t;
    fn vld3q_f32(&[f32; 12]) -> float32x4x3_t;
    fn vld4q_f32(&[f32; 16]) -> float32x4x4_t;
}

store! {
    fn vst1_u8(&mut [u8; 8], uint8x8_t);
    fn vst1_u16(&mut [u16; 4], uint16x4_t);
    fn vst1q_f32(&mut [f32; 4], float32x4_t);
    fn vst1q_s16(&mut [i16; 8], int16x8_t);
    fn vst1q_s32(&mut [i32; 4], int32x4_t);
    fn vst1q_u8(&mut [u8; 16], uint8x16_t);
    fn vst1q_u16(&mut [u16; 8], uint16x8_t);
    fn vst1q_u64(&mut [u64; 2], uint64x2_t);
    fn vst2q_f32(&mut [f32; 8], float32x4x2_t);
    fn vst2q_u8(&mut [u8; 32], uint8x16x2_t);
    fn vst2q_u16(&mut [u16; 16], uint16x8x2_t);
    fn vst3q_f32(&mut [f32; 12], float32x4x3_t);
    fn vst3q_u8(&mut [u8; 48], uint8x16x3_t);
    fn vst3q_u16(&mut [u16; 24], uint16x8x3_t);
    fn vst4q_f32(&mut [f32; 16], float32x4x4_t);
    fn vst4q_u8(&mut [u8; 64], uint8x16x4_t);
    fn vst4q_u16(&mut [u16; 32], uint16x8x4_t);
}
