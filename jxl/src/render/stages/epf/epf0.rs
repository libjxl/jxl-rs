// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![allow(clippy::too_many_arguments)]

use jxl_simd::{F32SimdVec, SimdDescriptor, SimdMask, simd_function};

use super::Epf0Stage;
use super::common::{get_sigma_from_row, plus_sad};
use crate::render::{Channels, ChannelsMut, ChannelsView, for_each_chunk};
use crate::{BLOCK_DIM, MIN_SIGMA};

/// Accumulates one 4-offset group of EPF0 into `(w, acc0, acc1, acc2)`.
///
/// Each of the three 4-offset groups (vertical, horizontal, diagonal) is closed under
/// `plus_sad` pairwise-difference sharing (17 + 17 + 16 = 50 unique diffs total), so
/// processing one group at a time preserves 100% of CSE while keeping only 4 SAD/weight
/// vectors live instead of 12, eliminating AVX2 register spills.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn epf0_accumulate_group<
    D: SimdDescriptor,
    const DR0: isize,
    const DC0: isize,
    const DR1: isize,
    const DC1: isize,
    const DR2: isize,
    const DC2: isize,
    const DR3: isize,
    const DC3: isize,
>(
    d: D,
    inv: &ChannelsView<f32, 3, 7, 3>,
    scales: [D::F32Vec; 3],
    inv_sigma: D::F32Vec,
    c_one: D::F32Vec,
    c_zero: D::F32Vec,
    w: &mut D::F32Vec,
    acc: &mut [D::F32Vec; 3],
) {
    #[inline(always)]
    fn group_sads<
        D: SimdDescriptor,
        const DR0: isize,
        const DC0: isize,
        const DR1: isize,
        const DC1: isize,
        const DR2: isize,
        const DC2: isize,
        const DR3: isize,
        const DC3: isize,
    >(
        d: D,
        inv_c: &ChannelsView<f32, 1, 7, 3>,
    ) -> [D::F32Vec; 4] {
        [
            plus_sad::<D, 7, 3, DR0, DC0>(d, inv_c),
            plus_sad::<D, 7, 3, DR1, DC1>(d, inv_c),
            plus_sad::<D, 7, 3, DR2, DC2>(d, inv_c),
            plus_sad::<D, 7, 3, DR3, DC3>(d, inv_c),
        ]
    }

    let mut sads =
        group_sads::<D, DR0, DC0, DR1, DC1, DR2, DC2, DR3, DC3>(d, &inv.select_channel::<0>());
    for s in &mut sads {
        *s *= scales[0];
    }

    let sads1 =
        group_sads::<D, DR0, DC0, DR1, DC1, DR2, DC2, DR3, DC3>(d, &inv.select_channel::<1>());
    for i in 0..4 {
        sads[i] = sads1[i].mul_add(scales[1], sads[i]);
    }

    let sads2 =
        group_sads::<D, DR0, DC0, DR1, DC1, DR2, DC2, DR3, DC3>(d, &inv.select_channel::<2>());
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
            let a0 = inv.load::<_, $c>(d, DR0, DC0).mul_add(w0, acc[$c]);
            let a1 = inv
                .load::<_, $c>(d, DR1, DC1)
                .mul_add(w1, inv.load::<_, $c>(d, DR2, DC2) * w2);
            acc[$c] = inv.load::<_, $c>(d, DR3, DC3).mul_add(w3, a0 + a1);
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
        const { assert!(D::F32Vec::LEN <= 16) };
        if xsize == 0 {
            return;
        }

        let len = D::F32Vec::LEN;
        let xpos_mod = xpos % BLOCK_DIM;
        let sigma_elems = if len > 8 { 3 } else { 2 };
        let num_chunks = (xsize - 1) / len + 1;
        assert!(num_chunks <= usize::MAX / len);
        let max_sigma_start = if len >= BLOCK_DIM {
            (num_chunks - 1) * (len / BLOCK_DIM)
        } else {
            ((num_chunks - 1) * len).checked_add(xpos_mod).unwrap() / BLOCK_DIM
        };
        let needed = max_sigma_start + sigma_elems;
        let row_sigma = &row_sigma[..needed];

        let scales = [
            D::F32Vec::splat(d, stage.channel_scale[0]),
            D::F32Vec::splat(d, stage.channel_scale[1]),
            D::F32Vec::splat(d, stage.channel_scale[2]),
        ];
        let c_one = D::F32Vec::splat(d, 1.0);
        let c_zero = D::F32Vec::splat(d, 0.0);
        let min_sigma = D::F32Vec::splat(d, MIN_SIGMA);

        for_each_chunk(
            d,
            xsize,
            input_rows.view::<3, 7, 3>(),
            output_rows.view::<3, 1, 1>(),
            #[inline(always)]
            |x, inv, outv| {
                let sigma = get_sigma_from_row(d, x, xpos_mod, row_sigma);
                let sad_mul =
                    D::F32Vec::load(d, &sad_mul_storage[x % 8..x % 8 + D::F32Vec::LEN]);

                let sigma_mask = min_sigma.gt(sigma);
                if sigma_mask.all() {
                    outv.store::<_, 0>(d, 0, inv.load::<_, 0>(d, 0, 0));
                    outv.store::<_, 1>(d, 0, inv.load::<_, 1>(d, 0, 0));
                    outv.store::<_, 2>(d, 0, inv.load::<_, 2>(d, 0, 0));
                    return;
                }

                let inv_sigma = sigma * sad_mul;
                let mut w = c_one;
                let cc0 = inv.load::<_, 0>(d, 0, 0);
                let cc1 = inv.load::<_, 1>(d, 0, 0);
                let cc2 = inv.load::<_, 2>(d, 0, 0);
                let mut acc = [cc0, cc1, cc2];

                epf0_accumulate_group::<D, -1, 0, 1, 0, -2, 0, 2, 0>(
                    d, inv, scales, inv_sigma, c_one, c_zero, &mut w, &mut acc,
                );
                epf0_accumulate_group::<D, 0, -1, 0, 1, 0, -2, 0, 2>(
                    d, inv, scales, inv_sigma, c_one, c_zero, &mut w, &mut acc,
                );
                epf0_accumulate_group::<D, -1, -1, 1, 1, -1, 1, 1, -1>(
                    d, inv, scales, inv_sigma, c_one, c_zero, &mut w, &mut acc,
                );

                let inv_w = c_one / w;
                outv.store::<_, 0>(d, 0, sigma_mask.if_then_else_f32(cc0, acc[0] * inv_w));
                outv.store::<_, 1>(d, 0, sigma_mask.if_then_else_f32(cc1, acc[1] * inv_w));
                outv.store::<_, 2>(d, 0, sigma_mask.if_then_else_f32(cc2, acc[2] * inv_w));
            },
        );
    }
);
