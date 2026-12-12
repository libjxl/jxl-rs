// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use arbtest::arbitrary::Arbitrary;

use super::{Image, ImageDataType, ImageError, Rect, Result};

#[test]
fn huge_image() {
    assert!(Image::<u8>::new((1 << 28, 1 << 28)).is_err());
    let huge_width = (usize::MAX / size_of::<f32>()) + 2;
    assert!(matches!(
        Image::<f32>::new((huge_width, 1)),
        Err(ImageError::SizeTooLarge(_, 1))
    ));
    assert!(matches!(
        Image::<u8>::new((usize::MAX - 2, 1)),
        Err(ImageError::SizeTooLarge(_, 1))
    ));
    assert!(matches!(
        Image::<u8>::new((1, usize::MAX - 2)),
        Err(ImageError::SizeTooLarge(1, _))
    ));
}

#[test]
#[should_panic]
fn rect_byte_width_overflow() {
    let img = Image::<f32>::new((4, 1)).unwrap();
    let oob_rect = Rect {
        origin: ((usize::MAX / size_of::<f32>()) + 1, 0),
        size: (1, 1),
    };
    let _ = img.get_rect(oob_rect);
}

#[test]
fn rect_large_coord_clip_and_intersects() {
    let r = Rect {
        origin: (10, 0),
        size: (usize::MAX - 5, 1),
    };
    assert_eq!(r.clip((100, 1)).size, (90, 1));
    let tail = Rect {
        origin: (usize::MAX, 0),
        size: (1, 1),
    };
    assert!(r.intersects(&tail));
}

#[test]
fn rect_basic() -> Result<()> {
    let mut image = Image::<u8>::new((32, 42))?;
    assert_eq!(
        image
            .get_rect_mut(Rect {
                origin: (31, 40),
                size: (1, 1)
            })
            .size(),
        (1, 1)
    );
    assert_eq!(
        image
            .get_rect_mut(Rect {
                origin: (0, 0),
                size: (1, 1)
            })
            .size(),
        (1, 1)
    );
    image
        .get_rect_mut(Rect {
            origin: (30, 30),
            size: (1, 1),
        })
        .row(0)[0] = 1;
    assert_eq!(image.row(30)[30], 1);
    Ok(())
}

#[test]
fn rect_intersects() {
    let r1 = Rect {
        origin: (0, 0),
        size: (10, 10),
    };
    let r2 = Rect {
        origin: (5, 5),
        size: (10, 10),
    };
    let r3 = Rect {
        origin: (10, 0),
        size: (10, 10),
    };
    let r4 = Rect {
        origin: (20, 20),
        size: (10, 10),
    };

    assert!(r1.intersects(&r2));
    assert!(r2.intersects(&r1));
    assert!(!r1.intersects(&r3)); // touch at boundary
    assert!(!r3.intersects(&r1));
    assert!(!r1.intersects(&r4));

    let empty_inside = Rect {
        origin: (5, 5),
        size: (0, 0),
    };
    let empty_w = Rect {
        origin: (5, 5),
        size: (0, 4),
    };
    let empty_h = Rect {
        origin: (5, 5),
        size: (4, 0),
    };
    for empty in [empty_inside, empty_w, empty_h] {
        assert!(!r1.intersects(&empty));
        assert!(!empty.intersects(&r1));
        assert!(!empty.intersects(&empty));
    }
}

fn f64_conversions<T: ImageDataType + Eq + for<'a> Arbitrary<'a>>() {
    arbtest::arbtest(|u| {
        let t = T::arbitrary(u)?;
        assert_eq!(t, T::from_f64(t.to_f64()));
        Ok(())
    });
}

#[test]
fn u8_f64_conv() {
    f64_conversions::<u8>();
}

#[test]
fn u16_f64_conv() {
    f64_conversions::<u16>();
}

#[test]
fn u32_f64_conv() {
    f64_conversions::<u32>();
}

#[test]
fn i8_f64_conv() {
    f64_conversions::<i8>();
}

#[test]
fn i16_f64_conv() {
    f64_conversions::<i16>();
}

#[test]
fn i32_f64_conv() {
    f64_conversions::<i32>();
}

#[test]
fn f32_f64_conv() {
    arbtest::arbtest(|u| {
        let t = f32::arbitrary(u)?;
        if !t.is_nan() {
            assert_eq!(t, f32::from_f64(t.to_f64()));
        }
        Ok(())
    });
}
