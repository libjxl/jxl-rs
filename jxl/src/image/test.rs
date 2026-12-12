// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use super::{DataTypeTag, Image, ImageDataType};
use crate::error::Result;

fn random_sample<T: ImageDataType, R: rand::Rng>(rng: &mut R) -> T {
    use rand::distr::{Distribution, Uniform};
    match T::DATA_TYPE_ID {
        DataTypeTag::U8 => T::from_f64(
            Uniform::new_inclusive(u8::MIN, u8::MAX)
                .unwrap()
                .sample(rng) as f64,
        ),
        DataTypeTag::U16 => T::from_f64(
            Uniform::new_inclusive(u16::MIN, u16::MAX)
                .unwrap()
                .sample(rng) as f64,
        ),
        DataTypeTag::U32 => T::from_f64(
            Uniform::new_inclusive(u32::MIN, u32::MAX)
                .unwrap()
                .sample(rng) as f64,
        ),
        DataTypeTag::I8 => T::from_f64(
            Uniform::new_inclusive(i8::MIN, i8::MAX)
                .unwrap()
                .sample(rng) as f64,
        ),
        DataTypeTag::I16 => T::from_f64(
            Uniform::new_inclusive(i16::MIN, i16::MAX)
                .unwrap()
                .sample(rng) as f64,
        ),
        DataTypeTag::I32 => T::from_f64(
            Uniform::new_inclusive(i32::MIN, i32::MAX)
                .unwrap()
                .sample(rng) as f64,
        ),
        DataTypeTag::F32 => {
            T::from_f64(Uniform::new_inclusive(0.0f32, 1.0f32).unwrap().sample(rng) as f64)
        }
        DataTypeTag::F64 => {
            T::from_f64(Uniform::new_inclusive(0.0f64, 1.0f64).unwrap().sample(rng))
        }
    }
}

pub(crate) trait ImageTestExt<T: ImageDataType>: Sized {
    fn new_random<R: rand::Rng>(size: (usize, usize), rng: &mut R) -> Result<Self>;
    fn new_range(size: (usize, usize), start: f32, step: f32) -> Result<Self>;
}

impl<T: ImageDataType> ImageTestExt<T> for Image<T> {
    fn new_random<R: rand::Rng>(size: (usize, usize), rng: &mut R) -> Result<Image<T>> {
        let mut img = Self::new(size)?;
        for y in 0..size.1 {
            img.row_mut(y)
                .iter_mut()
                .for_each(|x| *x = random_sample(rng));
        }
        Ok(img)
    }

    fn new_range(size: (usize, usize), start: f32, step: f32) -> Result<Image<T>> {
        let mut img = Self::new(size)?;
        for y in 0..size.1 {
            img.row_mut(y).iter_mut().enumerate().for_each(|(x, val)| {
                *val = T::from_f64((start + step * (y * size.0 + x) as f32) as f64)
            });
        }
        Ok(img)
    }
}
