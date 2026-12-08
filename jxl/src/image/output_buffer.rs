// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![allow(unsafe_code)]

use std::fmt::Debug;

use super::{ImageDataType, RawImageRectMut, Rect};

/// Callback that transforms a horizontal span of `num_pixels` decoded pixels from planar `f32`
/// channel slices `src` into `dst`: `(x, y, src, dst)`, starting at output coordinates `(x, y)`.
///
/// Used when the channel's [`crate::api::JxlDataFormat`] is [`crate::api::JxlDataFormat::Custom`].
/// `src` contains one `&[f32]` slice of length `num_pixels` per channel (in
/// [`crate::api::JxlColorType`] order for the color buffer, or 1 slice for extra channels), and
/// `dst` has length `num_pixels * bytes_per_pixel`.
pub type JxlOutputTransform<'a> = dyn Fn(usize, usize, &[&[f32]], &mut [u8]) + Sync + 'a;

pub struct JxlOutputBuffer<'a> {
    inner: RawImageRectMut<'a>,
    transform: Option<&'a JxlOutputTransform<'a>>,
}

impl Debug for JxlOutputBuffer<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JxlOutputBuffer")
            .field("inner", &self.inner)
            .field("has_transform", &self.transform.is_some())
            .finish()
    }
}

impl<'a> JxlOutputBuffer<'a> {
    /// Creates a new JxlOutputBuffer from raw pointers.
    ///
    /// # Safety
    /// - `buf` must be valid for writes for all bytes in the range
    ///   `buf[i*bytes_between_rows..i*bytes_between_rows+bytes_per_row]` for all values of `i`
    ///   from `0` to `num_rows-1`.
    /// - `buf` must be initialized for all the bytes in these ranges.
    /// - The bytes in these ranges must not be accessed as long as the returned `Self` is in scope.
    /// - All the bytes in those ranges (and in between) must be part of the same allocated object.
    pub unsafe fn new_from_ptr(
        buf: *mut u8,
        num_rows: usize,
        bytes_per_row: usize,
        bytes_between_rows: usize,
    ) -> Self {
        JxlOutputBuffer {
            // SAFETY: the caller guarantees all safety preconditions of `RawImageRectMut::new_from_ptr`.
            inner: unsafe {
                RawImageRectMut::new_from_ptr(buf, num_rows, bytes_per_row, bytes_between_rows)
            },
            transform: None,
        }
    }

    pub fn from_image_rect_mut(raw: RawImageRectMut<'a>) -> Self {
        Self {
            inner: raw,
            transform: None,
        }
    }

    pub fn new_with_stride(
        buf: &'a mut [u8],
        num_rows: usize,
        bytes_per_row: usize,
        byte_stride: usize,
    ) -> Self {
        Self {
            inner: RawImageRectMut::new_with_stride(buf, num_rows, bytes_per_row, byte_stride),
            transform: None,
        }
    }

    pub fn new(buf: &'a mut [u8], num_rows: usize, bytes_per_row: usize) -> Self {
        Self::new_with_stride(buf, num_rows, bytes_per_row, bytes_per_row)
    }

    /// Attaches a pixel transform to this [`JxlOutputBuffer`] for use with
    /// [`crate::api::JxlDataFormat::Custom`].
    pub fn with_transform(mut self, transform: &'a JxlOutputTransform<'a>) -> Self {
        self.transform = Some(transform);
        self
    }

    pub(crate) fn transform(&self) -> Option<&'a JxlOutputTransform<'a>> {
        self.transform
    }

    pub(crate) fn reborrow(lender: &'a mut JxlOutputBuffer<'_>) -> JxlOutputBuffer<'a> {
        Self {
            inner: RawImageRectMut::reborrow(&mut lender.inner),
            transform: lender.transform,
        }
    }

    pub(crate) fn typed_row_mut<T: ImageDataType>(&mut self, row: usize) -> &mut [T] {
        T::cast_slice_mut(self.row_mut(row))
    }

    pub(crate) fn row_mut(&mut self, row: usize) -> &mut [u8] {
        self.inner.row(row)
    }

    pub fn byte_size(&self) -> (usize, usize) {
        self.inner.byte_size()
    }

    /// # Safety
    /// The caller must guarantee that there are no outstanding lends
    /// of the provided `rect`.
    pub(crate) unsafe fn rect(&self, rect: Rect) -> JxlOutputBuffer<'_> {
        JxlOutputBuffer {
            // SAFETY: caller guarantees no outstanding overlapping borrows of `rect`.
            inner: unsafe { self.inner.rect_unchecked(rect) },
            transform: self.transform,
        }
    }
}
