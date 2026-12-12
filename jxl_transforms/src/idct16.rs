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

#[allow(clippy::too_many_arguments)]
#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn idct_16<D: SimdDescriptor>(
    d: D,
    mut v0: D::F32Vec,
    mut v1: D::F32Vec,
    mut v2: D::F32Vec,
    mut v3: D::F32Vec,
    mut v4: D::F32Vec,
    mut v5: D::F32Vec,
    mut v6: D::F32Vec,
    mut v7: D::F32Vec,
    mut v8: D::F32Vec,
    mut v9: D::F32Vec,
    mut v10: D::F32Vec,
    mut v11: D::F32Vec,
    mut v12: D::F32Vec,
    mut v13: D::F32Vec,
    mut v14: D::F32Vec,
    mut v15: D::F32Vec,
) -> (
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
    D::F32Vec,
) {
    let mut v16 = v0 + v8;
    let mut v17 = v0 - v8;
    let mut v18 = v4 + v12;
    let mut v19 = v4 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v20 = v19 + v18;
    let mut v21 = v19 - v18;
    let mul = D::F32Vec::splat(d, 0.5411961001461970);
    let mut v22 = v20.mul_add(mul, v16);
    let mut v23 = v20.neg_mul_add(mul, v16);
    let mul = D::F32Vec::splat(d, 1.3065629648763764);
    let mut v24 = v21.mul_add(mul, v17);
    let mut v25 = v21.neg_mul_add(mul, v17);
    let mut v26 = v2 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v27 = v14 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v28 = v6 + v10;
    let mut v29 = v6 - v10;
    let mut v30 = v26 + v28;
    let mut v31 = v26 - v28;
    let mut v32 = v27 + v29;
    let mut v33 = v27 - v29;
    let t = D::F32Vec::splat(d, 0.1989123673796580);
    let c = D::F32Vec::splat(d, 0.9807852804032304);
    let mut v34 = v32.mul_add(t, v30);
    let mut v35 = v30.neg_mul_add(t, v32);
    let mut v36 = v34.mul_add(c, v22);
    let mut v37 = v34.neg_mul_add(c, v22);
    let mut v38 = v35.neg_mul_add(c, v23);
    let mut v39 = v35.mul_add(c, v23);
    let t = D::F32Vec::splat(d, 0.6681786379192989);
    let c = D::F32Vec::splat(d, 0.8314696123025452);
    let mut v40 = v33.neg_mul_add(t, v31);
    let mut v41 = v31.mul_add(t, v33);
    let mut v42 = v40.mul_add(c, v24);
    let mut v43 = v40.neg_mul_add(c, v24);
    let mut v44 = v41.mul_add(c, v25);
    let mut v45 = v41.neg_mul_add(c, v25);
    let mut v46 = v1 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v47 = v15 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v48 = v3 + v5;
    let mut v49 = v3 - v5;
    let mut v50 = v7 + v9;
    let mut v51 = v7 - v9;
    let mut v52 = v11 + v13;
    let mut v53 = v11 - v13;
    let mut v54 = v46 + v50;
    let mut v55 = v46 - v50;
    let mut v56 = v48 + v52;
    let mut v57 = v48 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v58 = v57 + v56;
    let mut v59 = v57 - v56;
    let mul = D::F32Vec::splat(d, 0.5411961001461970);
    let mut v60 = v58.mul_add(mul, v54);
    let mut v61 = v58.neg_mul_add(mul, v54);
    let mul = D::F32Vec::splat(d, 1.3065629648763764);
    let mut v62 = v59.mul_add(mul, v55);
    let mut v63 = v59.neg_mul_add(mul, v55);
    let mut v64 = v47 + v51;
    let mut v65 = v47 - v51;
    let mut v66 = v53 + v49;
    let mut v67 = v53 * D::F32Vec::splat(d, std::f32::consts::SQRT_2);
    let mut v68 = v67 + v66;
    let mut v69 = v67 - v66;
    let mul = D::F32Vec::splat(d, 0.5411961001461970);
    let mut v70 = v68.mul_add(mul, v64);
    let mut v71 = v68.neg_mul_add(mul, v64);
    let mul = D::F32Vec::splat(d, 1.3065629648763764);
    let mut v72 = v69.mul_add(mul, v65);
    let mut v73 = v69.neg_mul_add(mul, v65);
    let t = D::F32Vec::splat(d, 0.0984914033571642);
    let c = D::F32Vec::splat(d, 0.9951847266721969);
    let mut v74 = v70.mul_add(t, v60);
    let mut v75 = v60.neg_mul_add(t, v70);
    let mut v76 = v74.mul_add(c, v36);
    let mut v77 = v74.neg_mul_add(c, v36);
    let mut v78 = v75.neg_mul_add(c, v37);
    let mut v79 = v75.mul_add(c, v37);
    let t = D::F32Vec::splat(d, 0.3033466836073424);
    let c = D::F32Vec::splat(d, 0.9569403357322088);
    let mut v80 = v72.neg_mul_add(t, v62);
    let mut v81 = v62.mul_add(t, v72);
    let mut v82 = v80.mul_add(c, v42);
    let mut v83 = v80.neg_mul_add(c, v42);
    let mut v84 = v81.mul_add(c, v43);
    let mut v85 = v81.neg_mul_add(c, v43);
    let t = D::F32Vec::splat(d, 0.5345111359507916);
    let c = D::F32Vec::splat(d, 0.8819212643483550);
    let mut v86 = v73.mul_add(t, v63);
    let mut v87 = v63.neg_mul_add(t, v73);
    let mut v88 = v86.mul_add(c, v44);
    let mut v89 = v86.neg_mul_add(c, v44);
    let mut v90 = v87.neg_mul_add(c, v45);
    let mut v91 = v87.mul_add(c, v45);
    let t = D::F32Vec::splat(d, 0.8206787908286602);
    let c = D::F32Vec::splat(d, 0.7730104533627370);
    let mut v92 = v71.neg_mul_add(t, v61);
    let mut v93 = v61.mul_add(t, v71);
    let mut v94 = v92.mul_add(c, v38);
    let mut v95 = v92.neg_mul_add(c, v38);
    let mut v96 = v93.mul_add(c, v39);
    let mut v97 = v93.neg_mul_add(c, v39);
    (
        v76, v82, v88, v94, v96, v90, v84, v78, v79, v85, v91, v97, v95, v89, v83, v77,
    )
}

macro_rules! split_idct_16 {
    ($d:expr, |$idx:ident| $load:expr, |$sidx:ident, $val:ident| $store:expr) => {{
        let d = $d;
        let (e0, e1, e2, e3, e4, e5, e6, e7) = idct_8(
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
        );
        let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);
        let u0 = {
            let $idx: usize = 1;
            $load
        } * sqrt2;
        let v0 = {
            let $idx: usize = 15;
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
        let v3 = a - b;
        let a = {
            let $idx: usize = 7;
            $load
        };
        let b = {
            let $idx: usize = 9;
            $load
        };
        let u2 = a + b;
        let v2 = a - b;
        let a = {
            let $idx: usize = 11;
            $load
        };
        let b = {
            let $idx: usize = 13;
            $load
        };
        let u3 = a + b;
        let v1 = a - b;
        let (u0, u1, u2, u3) = idct_4(d, u0, u1, u2, u3);
        let (v0, v1, v2, v3) = idct_4(d, v0, v1, v2, v3);
        let t = D::F32Vec::splat(d, 0.0984914033571642);
        let c = D::F32Vec::splat(d, 0.9951847266721969);
        let p = v0.mul_add(t, u0);
        let q = u0.neg_mul_add(t, v0);
        {
            let $sidx: usize = 0;
            let $val = p.mul_add(c, e0);
            $store;
        }
        {
            let $sidx: usize = 15;
            let $val = p.neg_mul_add(c, e0);
            $store;
        }
        {
            let $sidx: usize = 7;
            let $val = q.neg_mul_add(c, e7);
            $store;
        }
        {
            let $sidx: usize = 8;
            let $val = q.mul_add(c, e7);
            $store;
        }
        let t = D::F32Vec::splat(d, 0.3033466836073424);
        let c = D::F32Vec::splat(d, 0.9569403357322088);
        let p = v1.neg_mul_add(t, u1);
        let q = u1.mul_add(t, v1);
        {
            let $sidx: usize = 1;
            let $val = p.mul_add(c, e1);
            $store;
        }
        {
            let $sidx: usize = 14;
            let $val = p.neg_mul_add(c, e1);
            $store;
        }
        {
            let $sidx: usize = 6;
            let $val = q.mul_add(c, e6);
            $store;
        }
        {
            let $sidx: usize = 9;
            let $val = q.neg_mul_add(c, e6);
            $store;
        }
        let t = D::F32Vec::splat(d, 0.5345111359507916);
        let c = D::F32Vec::splat(d, 0.8819212643483550);
        let p = v2.mul_add(t, u2);
        let q = u2.neg_mul_add(t, v2);
        {
            let $sidx: usize = 2;
            let $val = p.mul_add(c, e2);
            $store;
        }
        {
            let $sidx: usize = 13;
            let $val = p.neg_mul_add(c, e2);
            $store;
        }
        {
            let $sidx: usize = 5;
            let $val = q.neg_mul_add(c, e5);
            $store;
        }
        {
            let $sidx: usize = 10;
            let $val = q.mul_add(c, e5);
            $store;
        }
        let t = D::F32Vec::splat(d, 0.8206787908286602);
        let c = D::F32Vec::splat(d, 0.7730104533627370);
        let p = v3.neg_mul_add(t, u3);
        let q = u3.mul_add(t, v3);
        {
            let $sidx: usize = 3;
            let $val = p.mul_add(c, e3);
            $store;
        }
        {
            let $sidx: usize = 12;
            let $val = p.neg_mul_add(c, e3);
            $store;
        }
        {
            let $sidx: usize = 4;
            let $val = q.mul_add(c, e4);
            $store;
        }
        {
            let $sidx: usize = 11;
            let $val = q.neg_mul_add(c, e4);
            $store;
        }
    }};
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn idct_16_array<D: SimdDescriptor>(d: D, data: &mut [D::F32Vec; 16]) {
    split_idct_16!(d, |i| data[i], |i, v| data[i] = v);
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_16<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
) {
    assert!(data.len() > 15 * stride);
    split_idct_16!(
        d,
        |i| D::F32Vec::load_array(d, &data[i * stride]),
        |i, v| v.store_array(&mut data[i * stride])
    );
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_16_to_out<D: SimdDescriptor>(
    d: D,
    data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
    out: &mut ImageRectMut<f32>,
    out_col: usize,
) {
    assert!(data.len() > 15 * stride);
    let mut out = out.rect(Rect {
        origin: (out_col, 0),
        size: (D::F32Vec::LEN, 16),
    });
    split_idct_16!(
        d,
        |i| D::F32Vec::load_array(d, &data[i * stride]),
        |i, v| v.store(out.row(i))
    );
}

#[allow(clippy::excessive_precision)]
#[inline(always)]
pub(super) fn do_idct_16_rowblock<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
) {
    assert!(data.len() >= 16);
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    let row_stride = 16 / D::F32Vec::LEN;
    split_idct_16!(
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
pub(super) fn do_idct_16_trh_to_out<D: SimdDescriptor>(
    d: D,
    data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray],
    out: &mut ImageRectMut<f32>,
    out_col: usize,
) {
    let row_stride = 8 / D::F32Vec::LEN;
    assert!(data.len() > 15 * row_stride);
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let mut out = out.rect(Rect {
        origin: (out_col, 0),
        size: (D::F32Vec::LEN, 16),
    });
    const INDICES: [usize; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15];
    split_idct_16!(
        d,
        |i| D::F32Vec::load_array(d, &data[row_stride * INDICES[i]]),
        |i, v| v.store(out.row(i))
    );
}
