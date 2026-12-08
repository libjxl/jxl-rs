// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

mod data_type;
mod internal;
mod raw;
mod rect;
mod splitter;
#[cfg(test)]
mod test;
mod typed;

use std::fmt;

pub use data_type::{DataTypeTag, ImageDataType};
pub use internal::DistinctRowsIndexes;
pub use raw::{OwnedRawImage, RawImageRect, RawImageRectMut};
pub use rect::Rect;
pub use splitter::{ImageRectRef, ImageRectSplitter, RawRectRef, RawRectSplitter};
pub use typed::{Image, ImageRect, ImageRectMut};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageError {
    OutOfMemory(usize, usize),
    SizeTooLarge(usize, usize),
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImageError::OutOfMemory(w, h) => {
                write!(f, "Out of memory: failed to allocate {w}x{h} image")
            }
            ImageError::SizeTooLarge(w, h) => {
                write!(f, "Image size too large: {w}x{h}")
            }
        }
    }
}

impl std::error::Error for ImageError {}

pub type Result<T, E = ImageError> = std::result::Result<T, E>;
