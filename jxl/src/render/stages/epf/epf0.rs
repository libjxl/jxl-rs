// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![allow(clippy::too_many_arguments)]

use jxl_simd::{F32SimdVec, SimdDescriptor, simd_function};

use super::Epf0Stage;
use super::common::{epf_for_each_chunk, plus_sad};
use crate::render::{Channels, ChannelsMut, ChannelsView};

/// Accumulates one 4-offset group of EPF0 into `(w, acc0, acc1, acc2)`.
///
/// Each of the three 4-offset groups (vertical, horizontal, diagonal) is closed under
/// `plus_sad` pairwise-difference sharing (17 + 17 + 16 = 50 unique diffs total), so
/// processing one group at a time preserves 100% of CSE while keeping only 4 SAD/weight
/// vectors live instead of 12, eliminating AVX2 register spills.
#[inline(always)]
fn epf0_accumulate_group<D: SimdDescriptor>(
    d: D,
    inv: &ChannelsView<f32, 3, 7, 3>,
    scales: [D::F32Vec; 3],
    inv_sigma: D::F32Vec,
    c_one: D::F32Vec,
    c_zero: D::F32Vec,
    offsets: [(isize, isize); 4],
    channel_sads: impl Fn(&ChannelsView<f32, 1, 7, 3>) -> [D::F32Vec; 4],
    w: &mut D::F32Vec,
    acc: &mut [D::F32Vec; 3],
) {
    let mut sads = channel_sads(&inv.select_channel::<0>());
    for s in &mut sads {
        *s *= scales[0];
    }

    let sads1 = channel_sads(&inv.select_channel::<1>());
    for i in 0..4 {
        sads[i] = sads1[i].mul_add(scales[1], sads[i]);
    }

    let sads2 = channel_sads(&inv.select_channel::<2>());
    for i in 0..4 {
        sads[i] = sads2[i].mul_add(scales[2], sads[i]);
    }

    let w0 = sads[0].mul_add(inv_sigma, c_one).max(c_zero);
    let w1 = sads[1].mul_add(inv_sigma, c_one).max(c_zero);
    let w2 = sads[2].mul_add(inv_sigma, c_one).max(c_zero);
    let w3 = sads[3].mul_add(inv_sigma, c_one).max(c_zero);
    *w += (w0 + w1) + (w2 + w3);

    macro_rules! acc_ch {
        ($c:literal) => {{
            let a0 = inv
                .load::<_, $c>(d, offsets[0].0, offsets[0].1)
                .mul_add(w0, acc[$c]);
            let a1 = inv
                .load::<_, $c>(d, offsets[1].0, offsets[1].1)
                .mul_add(w1, inv.load::<_, $c>(d, offsets[2].0, offsets[2].1) * w2);
            acc[$c] = inv
                .load::<_, $c>(d, offsets[3].0, offsets[3].1)
                .mul_add(w3, a0 + a1);
        }};
    }
    acc_ch!(2);
    acc_ch!(0);
    acc_ch!(1);
}

simd_function!(
    epf0_process_row_chunk_dispatch,
    d: D,
    pub(super) fn epf0_process_row_chunk_simd(
        stage: &Epf0Stage,
        xpos: usize,
        xsize: usize,
        row_sigma: &[f32],
        sad_mul_storage: &[f32; 24],
        input_rows: &Channels<f32>,
        output_rows: &mut ChannelsMut<f32>,
    ) {
        let c_one = D::F32Vec::splat(d, 1.0);
        let c_zero = D::F32Vec::splat(d, 0.0);

        epf_for_each_chunk::<D, 0, 3, 7, 3>(
            d,
            stage,
            xpos,
            xsize,
            row_sigma,
            sad_mul_storage,
            input_rows,
            output_rows,
            #[inline(always)]
            |inv, scales, inv_sigma| {
                let mut w = c_one;
                let mut acc = [
                    inv.load::<_, 0>(d, 0, 0),
                    inv.load::<_, 1>(d, 0, 0),
                    inv.load::<_, 2>(d, 0, 0),
                ];

                epf0_accumulate_group(
                    d,
                    inv,
                    scales,
                    inv_sigma,
                    c_one,
                    c_zero,
                    [(-1, 0), (1, 0), (-2, 0), (2, 0)],
                    #[inline(always)]
                    |inv_c| {
                        [
                            plus_sad::<D, 7, 3, -1, 0>(d, inv_c),
                            plus_sad::<D, 7, 3, 1, 0>(d, inv_c),
                            plus_sad::<D, 7, 3, -2, 0>(d, inv_c),
                            plus_sad::<D, 7, 3, 2, 0>(d, inv_c),
                        ]
                    },
                    &mut w,
                    &mut acc,
                );
                epf0_accumulate_group(
                    d,
                    inv,
                    scales,
                    inv_sigma,
                    c_one,
                    c_zero,
                    [(0, -1), (0, 1), (0, -2), (0, 2)],
                    #[inline(always)]
                    |inv_c| {
                        [
                            plus_sad::<D, 7, 3, 0, -1>(d, inv_c),
                            plus_sad::<D, 7, 3, 0, 1>(d, inv_c),
                            plus_sad::<D, 7, 3, 0, -2>(d, inv_c),
                            plus_sad::<D, 7, 3, 0, 2>(d, inv_c),
                        ]
                    },
                    &mut w,
                    &mut acc,
                );
                epf0_accumulate_group(
                    d,
                    inv,
                    scales,
                    inv_sigma,
                    c_one,
                    c_zero,
                    [(-1, -1), (1, 1), (-1, 1), (1, -1)],
                    #[inline(always)]
                    |inv_c| {
                        [
                            plus_sad::<D, 7, 3, -1, -1>(d, inv_c),
                            plus_sad::<D, 7, 3, 1, 1>(d, inv_c),
                            plus_sad::<D, 7, 3, -1, 1>(d, inv_c),
                            plus_sad::<D, 7, 3, 1, -1>(d, inv_c),
                        ]
                    },
                    &mut w,
                    &mut acc,
                );

                let inv_w = c_one / w;
                [acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w]
            },
        );
    }
);
