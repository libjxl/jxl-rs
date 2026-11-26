// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use jxl_simd::{F32SimdVec, ScalarDescriptor, SimdDescriptor, simd_function};
use num_traits::abs;

use crate::api::JxlParallelRunner;
use crate::error::Result;
use crate::headers::frame_header::FrameHeader;
use crate::image::{Image, Rect};
use crate::render::buffer_splitter::{OutputChannelRef, OutputChannelSplitter};

#[allow(clippy::excessive_precision)]
const W_SIDE: f32 = 0.20345139757231578;
#[allow(clippy::excessive_precision)]
const W_CORNER: f32 = 0.0334829185968739;
const W_CENTER: f32 = 1.0 - 4.0 * (W_SIDE + W_CORNER);

#[allow(clippy::too_many_arguments)]
fn compute_pixel_channel(
    inv_dc_factor: f32,
    gap: f32,
    x_left: usize,
    x_center: usize,
    x_right: usize,
    row_top: &[f32],
    row: &[f32],
    row_bottom: &[f32],
) -> (f32, f32, f32) {
    let tl = row_top[x_left];
    let tc = row_top[x_center];
    let tr = row_top[x_right];
    let ml = row[x_left];
    let mc = row[x_center];
    let mr = row[x_right];
    let bl = row_bottom[x_left];
    let bc = row_bottom[x_center];
    let br = row_bottom[x_right];
    let corner = tl + tr + bl + br;
    let side = ml + mr + tc + bc;
    let sm = corner * W_CORNER + side * W_SIDE + mc * W_CENTER;
    (mc, sm, gap.max(abs((mc - sm) * inv_dc_factor)))
}

#[inline(always)]
fn smooth_row_444<D: SimdDescriptor>(
    d: D,
    in_rows: [[&[f32]; 3]; 3],
    out: &mut [&mut [f32]; 3],
    inv_dc: [f32; 3],
) -> usize {
    let w = D::F32Vec::LEN;
    let num_chunks = out[0].len() / w;
    if num_chunks == 0 {
        return 0;
    }
    let done = num_chunks * w;
    let in_rows = in_rows.map(|ch| ch.map(|row| &row[..done + 2]));
    let [o0, o1, o2] = out;
    let out = [&mut o0[..done], &mut o1[..done], &mut o2[..done]];

    let w_corner = D::F32Vec::splat(d, W_CORNER);
    let w_side = D::F32Vec::splat(d, W_SIDE);
    let w_center = D::F32Vec::splat(d, W_CENTER);
    let init_gap = D::F32Vec::splat(d, 0.5);
    let v3 = D::F32Vec::splat(d, 3.0);
    let v4 = D::F32Vec::splat(d, 4.0);
    let v0 = D::F32Vec::zero(d);
    let inv = inv_dc.map(|v| D::F32Vec::splat(d, v));

    for chunk in 0..num_chunks {
        let x = chunk * w;
        let mut gap = init_gap;
        let mut mc = [v0; 3];
        let mut sm = [v0; 3];
        for c in 0..3 {
            let [top, mid, bot] = in_rows[c].map(|row| &row[x..x + w + 2]);
            let tl = D::F32Vec::load(d, top);
            let tc = D::F32Vec::load(d, &top[1..]);
            let tr = D::F32Vec::load(d, &top[2..]);
            let ml = D::F32Vec::load(d, mid);
            let c_mc = D::F32Vec::load(d, &mid[1..]);
            let mr = D::F32Vec::load(d, &mid[2..]);
            let bl = D::F32Vec::load(d, bot);
            let bc = D::F32Vec::load(d, &bot[1..]);
            let br = D::F32Vec::load(d, &bot[2..]);
            let corner = (tl + tr) + (bl + br);
            let side = (ml + mr) + (tc + bc);
            let c_sm = corner.mul_add(w_corner, side.mul_add(w_side, c_mc * w_center));
            mc[c] = c_mc;
            sm[c] = c_sm;
            gap = gap.max((c_mc - c_sm).abs() * inv[c]);
        }
        let factor = v4.neg_mul_add(gap, v3).max(v0);
        for c in 0..3 {
            (sm[c] - mc[c])
                .mul_add(factor, mc[c])
                .store(&mut out[c][x..x + w]);
        }
    }
    done
}

fn smooth_row_444_scalar_tail(
    in_rows: [[&[f32]; 3]; 3],
    out: &mut [&mut [f32]; 3],
    inv_dc: [f32; 3],
) {
    smooth_row_444(ScalarDescriptor::new().unwrap(), in_rows, out, inv_dc);
}

simd_function!(
    adaptive_lf_smooth_group_444_simd,
    d: D,
    fn adaptive_lf_smooth_group_444_impl(
        lf_image: &[Image<f32>; 3],
        r: Rect,
        inv_dc: [f32; 3],
        out_refs: &mut [OutputChannelRef<'_, '_>; 3],
    ) {
        if r.size.0 == 0 {
            return;
        }
        let (xsize, ysize) = lf_image[0].size();
        let has_left_edge = r.origin.0 == 0;
        let has_right_edge = r.origin.0 + r.size.0 == xsize;
        let lx_start = usize::from(has_left_edge);
        let lx_end = r.size.0 - usize::from(has_right_edge);
        let gx_start = r.origin.0 + lx_start;
        let n = lx_end.saturating_sub(lx_start);

        for ly in 0..r.size.1 {
            let gy = r.origin.1 + ly;
            let [out0, out1, out2] = out_refs;
            let rows = [
                out0.typed_row_mut::<f32>(ly),
                out1.typed_row_mut::<f32>(ly),
                out2.typed_row_mut::<f32>(ly),
            ];

            if gy == 0 || gy == ysize - 1 {
                for c in 0..3 {
                    rows[c][..r.size.0]
                        .copy_from_slice(&lf_image[c].row(gy)[r.origin.0..r.origin.0 + r.size.0]);
                }
                continue;
            }

            if has_left_edge {
                for c in 0..3 {
                    rows[c][0] = lf_image[c].row(gy)[0];
                }
            }
            if has_right_edge {
                let last_lx = r.size.0 - 1;
                for c in 0..3 {
                    rows[c][last_lx] = lf_image[c].row(gy)[xsize - 1];
                }
            }

            if n > 0 {
                let x0 = gx_start - 1;
                let x1 = gx_start + n + 1;
                let in_rows = std::array::from_fn(|c| {
                    [
                        &lf_image[c].row(gy - 1)[x0..x1],
                        &lf_image[c].row(gy)[x0..x1],
                        &lf_image[c].row(gy + 1)[x0..x1],
                    ]
                });
                let [r0, r1, r2] = rows;
                let mut out = [
                    &mut r0[lx_start..lx_end],
                    &mut r1[lx_start..lx_end],
                    &mut r2[lx_start..lx_end],
                ];
                let done = smooth_row_444(d, in_rows, &mut out, inv_dc);
                if D::F32Vec::LEN > 1 && done < n {
                    let tail_in = in_rows.map(|ch| ch.map(|row| &row[done..]));
                    let [o0, o1, o2] = out;
                    let mut tail_out = [&mut o0[done..], &mut o1[done..], &mut o2[done..]];
                    smooth_row_444_scalar_tail(tail_in, &mut tail_out, inv_dc);
                }
            }
        }
    }
);

pub fn adaptive_lf_smoothing(
    lf_factors: [f32; 3],
    frame_header: &FrameHeader,
    lf_image: &mut [Image<f32>; 3],
    parallel_runner: &mut dyn JxlParallelRunner,
) -> Result<()> {
    let (xsize, ysize) = lf_image[0].size();
    if ysize <= 2 || xsize <= 2 {
        return Ok(());
    }
    let inv_dc = lf_factors.map(|f| 1.0 / f);
    let mut smoothed0 = Image::<f32>::new((xsize, ysize))?;
    let mut smoothed1 = Image::<f32>::new((xsize, ysize))?;
    let mut smoothed2 = Image::<f32>::new((xsize, ysize))?;

    let splitter0 = OutputChannelSplitter::from_image(&mut smoothed0);
    let splitter1 = OutputChannelSplitter::from_image(&mut smoothed1);
    let splitter2 = OutputChannelSplitter::from_image(&mut smoothed2);

    let num_lf_groups = frame_header.num_lf_groups();

    parallel_runner.run_ordered(num_lf_groups, None, &|g| {
        let r = frame_header.lf_group_rect(g);
        let mut out_refs = [
            splitter0.borrow_typed_rect::<f32>(r),
            splitter1.borrow_typed_rect::<f32>(r),
            splitter2.borrow_typed_rect::<f32>(r),
        ];

        if frame_header.is444() {
            adaptive_lf_smooth_group_444_simd(lf_image, r, inv_dc, &mut out_refs);
        } else {
            let group_dim = frame_header.group_dim();
            let lf_dims = frame_header.size_lf_groups();
            let gx_group = g % lf_dims.0;
            let gy_group = g / lf_dims.0;

            for (c, out_ref) in out_refs.iter_mut().enumerate() {
                let hs = frame_header.hshift(c);
                let vs = frame_header.vshift(c);
                let xsize_c = xsize >> hs;
                let ysize_c = ysize >> vs;

                let rect_w = r.size.0 >> hs;
                let rect_h = r.size.1 >> vs;

                let lfg_dim_x = group_dim >> hs;
                let lfg_dim_y = group_dim >> vs;
                let log_x0 = gx_group * lfg_dim_x;
                let log_y0 = gy_group * lfg_dim_y;

                let to_storage_x = |x: usize| (x / lfg_dim_x) * group_dim + (x % lfg_dim_x);
                let to_storage_y = |y: usize| (y / lfg_dim_y) * group_dim + (y % lfg_dim_y);

                for ly in 0..rect_h {
                    let log_y = log_y0 + ly;
                    let phys_y = r.origin.1 + ly;
                    let out_row = out_ref.typed_row_mut::<f32>(ly);

                    if ysize_c <= 2 || log_y == 0 || log_y == ysize_c - 1 {
                        let in_row = lf_image[c].row(phys_y);
                        out_row[..rect_w].copy_from_slice(&in_row[r.origin.0..r.origin.0 + rect_w]);
                        continue;
                    }

                    let row_top = lf_image[c].row(to_storage_y(log_y - 1));
                    let row = lf_image[c].row(phys_y);
                    let row_bottom = lf_image[c].row(to_storage_y(log_y + 1));

                    for (lx, out_val) in out_row[..rect_w].iter_mut().enumerate() {
                        let log_x = log_x0 + lx;
                        let phys_x = r.origin.0 + lx;

                        if xsize_c <= 2 || log_x == 0 || log_x == xsize_c - 1 {
                            *out_val = row[phys_x];
                            continue;
                        }

                        let x_left = to_storage_x(log_x - 1);
                        let x_right = to_storage_x(log_x + 1);

                        let (mc, sm, gap) = compute_pixel_channel(
                            inv_dc[c], 0.5, x_left, phys_x, x_right, row_top, row, row_bottom,
                        );
                        let factor = (3.0 - 4.0 * gap).max(0.0);
                        *out_val = (sm - mc) * factor + mc;
                    }
                }
            }
        }
        Ok(())
    })?;

    drop(splitter0);
    drop(splitter1);
    drop(splitter2);
    *lf_image = [smoothed0, smoothed1, smoothed2];
    Ok(())
}
