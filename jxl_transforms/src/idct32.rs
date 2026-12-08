// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![allow(unused)]
#![allow(clippy::type_complexity)]
#![allow(clippy::erasing_op)]
#![allow(clippy::identity_op)]
use jxl_simd::{F32SimdVec, SimdDescriptor};
use plane_buffer::{ImageRectMut, Rect};

use crate::*;

macro_rules! split_idct_32 {
    ($d:expr, |$idx:ident| $load:expr, |$sidx:ident, $val:ident| $store:expr) => {{
        let d = $d;
        let (e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15) = idct_16(
            d,
            {
                let $idx: usize = 0;
                $load
            },
            {
                let $idx: usize = 2;
                $load
            },
            {
                let $idx: usize = 4;
                $load
            },
            {
                let $idx: usize = 6;
                $load
            },
            {
                let $idx: usize = 8;
                $load
            },
            {
                let $idx: usize = 10;
                $load
            },
            {
                let $idx: usize = 12;
                $load
            },
            {
                let $idx: usize = 14;
                $load
            },
            {
                let $idx: usize = 16;
                $load
            },
            {
                let $idx: usize = 18;
                $load
            },
            {
                let $idx: usize = 20;
                $load
            },
            {
                let $idx: usize = 22;
                $load
            },
            {
                let $idx: usize = 24;
                $load
            },
            {
                let $idx: usize = 26;
                $load
            },
            {
                let $idx: usize = 28;
                $load
            },
            {
                let $idx: usize = 30;
                $load
            },
        );
        let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);
        let u0 = {
            let $idx: usize = 1;
            $load
        } * sqrt2;
        let v0 = {
            let $idx: usize = 31;
            $load
        } * sqrt2;
        let a = {
            let $idx: usize = 3;
            $load
        };
        let b = {
            let $idx: usize = 5;
            $load
        };
        let u1 = a + b;
        let v7 = a - b;
        let a = {
            let $idx: usize = 7;
            $load
        };
        let b = {
            let $idx: usize = 9;
            $load
        };
        let u2 = a + b;
        let v6 = a - b;
        let a = {
            let $idx: usize = 11;
            $load
        };
        let b = {
            let $idx: usize = 13;
            $load
        };
        let u3 = a + b;
        let v5 = a - b;
        let a = {
            let $idx: usize = 15;
            $load
        };
        let b = {
            let $idx: usize = 17;
            $load
        };
        let u4 = a + b;
        let v4 = a - b;
        let a = {
            let $idx: usize = 19;
            $load
        };
        let b = {
            let $idx: usize = 21;
            $load
        };
        let u5 = a + b;
        let v3 = a - b;
        let a = {
            let $idx: usize = 23;
            $load
        };
        let b = {
            let $idx: usize = 25;
            $load
        };
        let u6 = a + b;
        let v2 = a - b;
        let a = {
            let $idx: usize = 27;
            $load
        };
        let b = {
            let $idx: usize = 29;
            $load
        };
        let u7 = a + b;
        let v1 = a - b;
        let (u0, u1, u2, u3, u4, u5, u6, u7) = idct_8(d, u0, u1, u2, u3, u4, u5, u6, u7);
        let (v0, v1, v2, v3, v4, v5, v6, v7) = idct_8(d, v0, v1, v2, v3, v4, v5, v6, v7);
        let t = D::F32Vec::splat(d, 0.0491268497694673);
        let c = D::F32Vec::splat(d, 0.9987954562051724);
        let p = v0.mul_add(t, u0);
        let q = u0.neg_mul_add(t, v0);
        {
            let $sidx: usize = 0;
            let $val = p.mul_add(c, e0);
            $store;
        }
        {
            let $sidx: usize = 31;
            let $val = p.neg_mul_add(c, e0);
            $store;
        }
        {
            let $sidx: usize = 15;
            let $val = q.neg_mul_add(c, e15);
            $store;
        }
        {
            let $sidx: usize = 16;
            let $val = q.mul_add(c, e15);
            $store;
        }
        let t = D::F32Vec::splat(d, 0.1483359875383474);
        let c = D::F32Vec::splat(d, 0.9891765099647810);
        let p = v1.neg_mul_add(t, u1);
        let q = u1.mul_add(t, v1);
        {
            let $sidx: usize = 1;
            let $val = p.mul_add(c, e1);
            $store;
        }
        {
            let $sidx: usize = 30;
            let $val = p.neg_mul_add(c, e1);
            $store;
        }
        {
            let $sidx: usize = 14;
            let $val = q.mul_add(c, e14);
            $store;
        }
        {
            let $sidx: usize = 17;
            let $val = q.neg_mul_add(c, e14);
            $store;
        }
        let t = D::F32Vec::splat(d, 0.2504869601913055);
        let c = D::F32Vec::splat(d, 0.9700312531945440);
        let p = v2.mul_add(t, u2);
        let q = u2.neg_mul_add(t, v2);
        {
            let $sidx: usize = 2;
            let $val = p.mul_add(c, e2);
            $store;
        }
        {
            let $sidx: usize = 29;
            let $val = p.neg_mul_add(c, e2);
            $store;
        }
        {
            let $sidx: usize = 13;
            let $val = q.neg_mul_add(c, e13);
            $store;
        }
        {
            let $sidx: usize = 18;
            let $val = q.mul_add(c, e13);
            $store;
        }
        let t = D::F32Vec::splat(d, 0.3578057213145241);
        let c = D::F32Vec::splat(d, 0.9415440651830208);
        let p = v3.neg_mul_add(t, u3);
        let q = u3.mul_add(t, v3);
        {
            let $sidx: usize = 3;
            let $val = p.mul_add(c, e3);
            $store;
        }
        {
            let $sidx: usize = 28;
            let $val = p.neg_mul_add(c, e3);
            $store;
        }
        {
            let $sidx: usize = 12;
            let $val = q.mul_add(c, e12);
            $store;
        }
        {
            let $sidx: usize = 19;
            let $val = q.neg_mul_add(c, e12);
            $store;
        }
        let t = D::F32Vec::splat(d, 0.4729647758913199);
        let c = D::F32Vec::splat(d, 0.9039892931234433);
        let p = v4.mul_add(t, u4);
        let q = u4.neg_mul_add(t, v4);
        {
            let $sidx: usize = 4;
            let $val = p.mul_add(c, e4);
            $store;
        }
        {
            let $sidx: usize = 27;
            let $val = p.neg_mul_add(c, e4);
            $store;
        }
        {
            let $sidx: usize = 11;
            let $val = q.neg_mul_add(c, e11);
            $store;
        }
        {
            let $sidx: usize = 20;
            let $val = q.mul_add(c, e11);
            $store;
        }
        let t = D::F32Vec::splat(d, 0.5993769336819237);
        let c = D::F32Vec::splat(d, 0.8577286100002721);
        let p = v5.neg_mul_add(t, u5);
        let q = u5.mul_add(t, v5);
        {
            let $sidx: usize = 5;
            let $val = p.mul_add(c, e5);
            $store;
        }
        {
            let $sidx: usize = 26;
            let $val = p.neg_mul_add(c, e5);
            $store;
        }
        {
            let $sidx: usize = 10;
            let $val = q.mul_add(c, e10);
            $store;
        }
        {
            let $sidx: usize = 21;
            let $val = q.neg_mul_add(c, e10);
            $store;
        }
        let t = D::F32Vec::splat(d, 0.7416505462720354);
        let c = D::F32Vec::splat(d, 0.8032075314806449);
        let p = v6.mul_add(t, u6);
        let q = u6.neg_mul_add(t, v6);
        {
            let $sidx: usize = 6;
            let $val = p.mul_add(c, e6);
            $store;
        }
        {
            let $sidx: usize = 25;
            let $val = p.neg_mul_add(c, e6);
            $store;
        }
        {
            let $sidx: usize = 9;
            let $val = q.neg_mul_add(c, e9);
            $store;
        }
        {
            let $sidx: usize = 22;
            let $val = q.mul_add(c, e9);
            $store;
        }
        let t = D::F32Vec::splat(d, 0.9063471690191470);
        let c = D::F32Vec::splat(d, 0.7409511253549591);
        let p = v7.neg_mul_add(t, u7);
        let q = u7.mul_add(t, v7);
        {
            let $sidx: usize = 7;
            let $val = p.mul_add(c, e7);
            $store;
        }
        {
            let $sidx: usize = 24;
            let $val = p.neg_mul_add(c, e7);
            $store;
        }
        {
            let $sidx: usize = 8;
            let $val = q.mul_add(c, e8);
            $store;
        }
        {
            let $sidx: usize = 23;
            let $val = q.neg_mul_add(c, e8);
            $store;
        }
    }};
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn idct_32_array<D: SimdDescriptor>(d: D, data: &mut [D::F32Vec; 32]) {
    split_idct_32!(d, |i| data[i], |i, v| data[i] = v);
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
) {
    assert!(data.len() > 31 * stride);
    split_idct_32!(
        d,
        |i| D::F32Vec::load_array(d, &data[i * stride]),
        |i, v| v.store_array(&mut data[i * stride])
    );
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32_to_out<D: SimdDescriptor>(
    d: D,
    data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
    out: &mut ImageRectMut<f32>,
    out_col: usize,
) {
    assert!(data.len() > 31 * stride);
    let mut out = out.rect(Rect {
        origin: (out_col, 0),
        size: (D::F32Vec::LEN, 32),
    });
    split_idct_32!(
        d,
        |i| D::F32Vec::load_array(d, &data[i * stride]),
        |i, v| v.store(out.row(i))
    );
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32_rowblock<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
) {
    assert!(data.len() >= 32);
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    let row_stride = 32 / D::F32Vec::LEN;
    split_idct_32!(
        d,
        |i| D::F32Vec::load_array(
            d,
            &data[row_stride * (i % D::F32Vec::LEN) + (i / D::F32Vec::LEN)]
        ),
        |i, v| v.store_array(&mut data[row_stride * (i % D::F32Vec::LEN) + (i / D::F32Vec::LEN)])
    );
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32_trh_to_out<D: SimdDescriptor>(
    d: D,
    data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray],
    out: &mut ImageRectMut<f32>,
    out_col: usize,
) {
    let row_stride = 16 / D::F32Vec::LEN;
    assert!(data.len() > 31 * row_stride);
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    let mut out = out.rect(Rect {
        origin: (out_col, 0),
        size: (D::F32Vec::LEN, 32),
    });
    const INDICES: [usize; 32] = [
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 1, 3, 5, 7, 9, 11, 13, 15, 17,
        19, 21, 23, 25, 27, 29, 31,
    ];
    split_idct_32!(
        d,
        |i| D::F32Vec::load_array(d, &data[row_stride * INDICES[i]]),
        |i, v| v.store(out.row(i))
    );
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_32_trq_to_out<D: SimdDescriptor>(
    d: D,
    data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray],
    out: &mut ImageRectMut<f32>,
    out_col: usize,
) {
    let row_stride = 8 / D::F32Vec::LEN;
    assert!(data.len() > 31 * row_stride);
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let mut out = out.rect(Rect {
        origin: (out_col, 0),
        size: (D::F32Vec::LEN, 32),
    });
    const INDICES: [usize; 32] = [
        0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3,
        7, 11, 15, 19, 23, 27, 31,
    ];
    split_idct_32!(
        d,
        |i| D::F32Vec::load_array(d, &data[row_stride * INDICES[i]]),
        |i, v| v.store(out.row(i))
    );
}
