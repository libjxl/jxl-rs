// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::collections::BTreeSet;
use std::marker::PhantomData;
#[cfg(not(feature = "shuttle"))]
use std::sync::Mutex;

#[cfg(feature = "shuttle")]
use shuttle::sync::Mutex;

use super::{
    Image, ImageDataType, ImageRect, ImageRectMut, OwnedRawImage, RawImageRect, RawImageRectMut,
    Rect,
};

/// Allows dynamically borrowing disjoint mutable sub-rectangles of a [`RawImageRectMut`]
/// across threads, checking non-overlap at runtime.
pub struct RawRectSplitter<'a> {
    // Safety invariant: all currently-borrowed rects of `buffer` are stored in
    // `borrowed_rects`, and no two rects in `borrowed_rects` intersect.
    buffer: RawImageRectMut<'a>,
    borrowed_rects: Mutex<BTreeSet<Rect>>,
}

impl Drop for RawRectSplitter<'_> {
    fn drop(&mut self) {
        assert!(
            self.borrowed_rects
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
        );
    }
}

impl<'a> RawRectSplitter<'a> {
    pub fn new(buffer: RawImageRectMut<'a>) -> Self {
        Self {
            buffer,
            borrowed_rects: Mutex::new(BTreeSet::new()),
        }
    }

    pub fn from_raw_image(image: &'a mut OwnedRawImage) -> Self {
        Self::new(image.as_rect_mut())
    }

    pub fn from_image<T: ImageDataType>(image: &'a mut Image<T>) -> Self {
        Self::new(image.as_rect_mut().into_raw())
    }

    #[inline(always)]
    pub fn byte_size(&self) -> (usize, usize) {
        self.buffer.byte_size()
    }

    /// Borrows a non-empty mutable sub-rectangle (in byte coordinates).
    ///
    /// Panics if `rect` is empty, out of bounds, or intersects any currently active borrow.
    pub fn borrow_rect(&self, rect: Rect) -> RawRectRef<'a, '_> {
        assert!(rect.size.0 != 0 && rect.size.1 != 0);
        let mut rects = self
            .borrowed_rects
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for r in rects.iter() {
            assert!(!r.intersects(&rect));
        }
        // SAFETY: `rect` is non-empty and we just verified that `self.borrowed_rects` does not
        // contain any rect intersecting `rect`. By the safety invariant, all currently-borrowed
        // rects are tracked in `self.borrowed_rects`, so `rect` is disjoint from every
        // outstanding borrow. `rect_unchecked` is called before inserting into `rects` so an
        // out-of-bounds panic does not leave a stale entry that would double-panic on drop.
        let buf = unsafe { self.buffer.rect_unchecked(rect) };
        assert!(rects.insert(rect));

        RawRectRef {
            splitter: self,
            rect,
            buf: Some(buf),
        }
    }

    /// Borrows a non-empty mutable sub-rectangle specified in `T`-element coordinates.
    ///
    /// Panics if `rect` is empty, out of bounds, or intersects any currently active borrow.
    pub fn borrow_typed_rect<T: ImageDataType>(&self, rect: Rect) -> RawRectRef<'a, '_> {
        self.borrow_rect(rect.to_byte_rect(T::DATA_TYPE_ID))
    }
}

/// Exclusive mutable guard for a sub-rectangle borrowed from a [`RawRectSplitter`].
/// Releases the rectangle back to the splitter when dropped.
pub struct RawRectRef<'a, 'b> {
    splitter: &'b RawRectSplitter<'a>,
    // Safety invariant: `rect` is the exact rect that was inserted into
    // `splitter.borrowed_rects` when `buf` was created.
    rect: Rect,
    buf: Option<RawImageRectMut<'b>>,
}

impl RawRectRef<'_, '_> {
    #[inline(always)]
    pub fn rect(&self) -> Rect {
        self.rect
    }

    #[inline(always)]
    pub fn byte_size(&self) -> (usize, usize) {
        self.buf.as_ref().unwrap().byte_size()
    }

    #[inline(always)]
    pub fn row(&self, row: usize) -> &[u8] {
        self.buf.as_ref().unwrap().row_ref(row)
    }

    #[inline(always)]
    pub fn row_mut(&mut self, row: usize) -> &mut [u8] {
        self.buf.as_mut().unwrap().row(row)
    }

    #[inline(always)]
    pub fn typed_row<T: ImageDataType>(&self, row: usize) -> &[T] {
        T::cast_slice(self.row(row))
    }

    #[inline(always)]
    pub fn typed_row_mut<T: ImageDataType>(&mut self, row: usize) -> &mut [T] {
        T::cast_slice_mut(self.row_mut(row))
    }

    #[inline(always)]
    pub fn as_rect(&self) -> RawImageRect<'_> {
        self.buf.as_ref().unwrap().as_rect()
    }

    #[inline(always)]
    pub fn as_rect_mut(&mut self) -> RawImageRectMut<'_> {
        RawImageRectMut::reborrow(self.buf.as_mut().unwrap())
    }

    #[inline(always)]
    pub fn as_typed_rect<T: ImageDataType>(&self) -> ImageRect<'_, T> {
        ImageRect::from_raw(self.as_rect())
    }

    #[inline(always)]
    pub fn as_typed_rect_mut<T: ImageDataType>(&mut self) -> ImageRectMut<'_, T> {
        ImageRectMut::from_raw(self.as_rect_mut())
    }
}

impl Drop for RawRectRef<'_, '_> {
    fn drop(&mut self) {
        self.buf = None;
        let mut rects = self
            .splitter
            .borrowed_rects
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Safety note: `self.buf` was dropped above, and by `self`'s safety invariant
        // `self.rect` is the exact entry to remove from `borrowed_rects`.
        assert!(rects.remove(&self.rect));
    }
}

/// Typed wrapper over [`RawRectSplitter`] for dynamically borrowing disjoint mutable
/// sub-rectangles of an [`Image<T>`] or [`ImageRectMut<T>`] in element coordinates.
pub struct ImageRectSplitter<'a, T: ImageDataType> {
    inner: RawRectSplitter<'a>,
    _ph: PhantomData<T>,
}

impl<'a, T: ImageDataType> ImageRectSplitter<'a, T> {
    pub fn new(image: &'a mut Image<T>) -> Self {
        Self::from_rect(image.as_rect_mut())
    }

    pub fn from_rect(rect: ImageRectMut<'a, T>) -> Self {
        Self {
            inner: RawRectSplitter::new(rect.into_raw()),
            _ph: PhantomData,
        }
    }

    #[inline(always)]
    pub fn size(&self) -> (usize, usize) {
        let (bw, h) = self.inner.byte_size();
        (bw / T::DATA_TYPE_ID.size(), h)
    }

    /// Borrows a non-empty mutable sub-rectangle (in element coordinates).
    ///
    /// Panics if `rect` is empty, out of bounds, or intersects any currently active borrow.
    pub fn borrow_rect(&self, rect: Rect) -> ImageRectRef<'a, '_, T> {
        ImageRectRef {
            inner: self.inner.borrow_typed_rect::<T>(rect),
            rect,
            _ph: PhantomData,
        }
    }
}

/// Exclusive mutable guard for a typed sub-rectangle borrowed from an [`ImageRectSplitter`].
pub struct ImageRectRef<'a, 'b, T: ImageDataType> {
    inner: RawRectRef<'a, 'b>,
    rect: Rect,
    _ph: PhantomData<T>,
}

impl<T: ImageDataType> ImageRectRef<'_, '_, T> {
    #[inline(always)]
    pub fn rect(&self) -> Rect {
        self.rect
    }

    #[inline(always)]
    pub fn size(&self) -> (usize, usize) {
        self.rect.size
    }

    #[inline(always)]
    pub fn row(&self, row: usize) -> &[T] {
        self.inner.typed_row(row)
    }

    #[inline(always)]
    pub fn row_mut(&mut self, row: usize) -> &mut [T] {
        self.inner.typed_row_mut(row)
    }

    #[inline(always)]
    pub fn as_rect(&self) -> ImageRect<'_, T> {
        self.inner.as_typed_rect()
    }

    #[inline(always)]
    pub fn as_rect_mut(&mut self) -> ImageRectMut<'_, T> {
        self.inner.as_typed_rect_mut()
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;

    #[test]
    fn raw_and_typed_non_overlapping_borrows() {
        let mut img = Image::<u32>::new((16, 16)).unwrap();
        let splitter = ImageRectSplitter::new(&mut img);
        assert_eq!(splitter.size(), (16, 16));

        {
            let mut top = splitter.borrow_rect(Rect {
                origin: (0, 0),
                size: (16, 8),
            });
            let mut bot = splitter.borrow_rect(Rect {
                origin: (0, 8),
                size: (16, 8),
            });
            for y in 0..8 {
                top.row_mut(y).fill(1);
                bot.row_mut(y).fill(2);
            }
        }
        // Re-borrowing full image after drop succeeds.
        {
            let mut full = splitter.borrow_rect(Rect {
                origin: (0, 0),
                size: (16, 16),
            });
            assert_eq!(full.row(0)[0], 1);
            assert_eq!(full.row(8)[0], 2);
            full.as_rect_mut().row(3)[4] = 99;
        }
        drop(splitter);
        assert_eq!(img.row(3)[4], 99);
    }

    #[test]
    #[should_panic]
    fn overlapping_borrows_panic() {
        let mut raw = vec![0u8; 20 * 20];
        let splitter = RawRectSplitter::new(RawImageRectMut::new_with_stride(&mut raw, 20, 20, 20));
        let _r1 = splitter.borrow_rect(Rect {
            origin: (0, 0),
            size: (10, 10),
        });
        let _r2 = splitter.borrow_rect(Rect {
            origin: (5, 5),
            size: (10, 10),
        });
    }

    #[test]
    #[should_panic]
    fn oob_borrow_rect_does_not_double_panic_on_drop() {
        let mut raw = vec![0u8; 16 * 16];
        let splitter = RawRectSplitter::new(RawImageRectMut::new_with_stride(&mut raw, 16, 16, 16));
        let _ = splitter.borrow_rect(Rect {
            origin: (0, 0),
            size: (32, 16),
        });
    }

    #[test]
    #[should_panic]
    fn empty_borrow_panics() {
        let mut raw = vec![0u8; 16 * 16];
        let splitter = RawRectSplitter::new(RawImageRectMut::new_with_stride(&mut raw, 16, 16, 16));
        let _ = splitter.borrow_rect(Rect {
            origin: (0, 0),
            size: (0, 8),
        });
    }

    #[cfg(not(any(target_family = "wasm", target_arch = "wasm32")))]
    #[test]
    fn multithreaded_tile_borrows_arbtest() {
        arbtest::arbtest(|u| {
            let width = u.int_in_range(8..=64)?;
            let height = u.int_in_range(8..=64)?;
            let tile_w = u.int_in_range(1..=16)?;
            let tile_h = u.int_in_range(1..=16)?;
            let num_threads = u.int_in_range(2..=6)?;

            let mut img = Image::<u16>::new((width, height)).unwrap();
            let mut tiles = Vec::new();
            let mut id = 1u16;
            for y in (0..height).step_by(tile_h) {
                for x in (0..width).step_by(tile_w) {
                    let rect = Rect {
                        origin: (x, y),
                        size: (tile_w.min(width - x), tile_h.min(height - y)),
                    };
                    tiles.push((rect, id));
                    id = id.wrapping_add(1).max(1);
                }
            }

            {
                let splitter = ImageRectSplitter::new(&mut img);
                let chunk_size = tiles.len().div_ceil(num_threads).max(1);
                let chunks: Vec<_> = tiles.chunks(chunk_size).map(|c| c.to_vec()).collect();
                std::thread::scope(|s| {
                    for chunk in chunks {
                        let splitter = &splitter;
                        s.spawn(move || {
                            for (rect, val) in chunk {
                                let mut r = splitter.borrow_rect(rect);
                                for y in 0..r.size().1 {
                                    r.row_mut(y).fill(val);
                                }
                            }
                        });
                    }
                });
            }

            for (rect, val) in tiles {
                for y in rect.origin.1..rect.origin.1 + rect.size.1 {
                    let row = &img.row(y)[rect.origin.0..rect.origin.0 + rect.size.0];
                    assert!(row.iter().all(|&p| p == val));
                }
            }

            Ok(())
        });
    }
}
