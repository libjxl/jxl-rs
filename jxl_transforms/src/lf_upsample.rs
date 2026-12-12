// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Separable LF-only 2D IDCT (reinterpreting_dct2d + zero-padded idct2d) for blocks with
// zero AC coefficients and dimensions up to 64x64 (xs <= 8, ys <= 8), with optional fused
// Chroma-from-Luma addition (`out = lf_upsample + cc_mul * y`).
//
// For 1D size m -> 8*m (m in {1, 2, 4, 8}), M_m[k][i] = sum_{u=0}^{m-1} B_{8m}[i][u] * D_m[u][k] / scales_m[u]
// satisfies mirror symmetry M_m[m - 1 - k][8*m - 1 - i] == M_m[k][i].

#![allow(clippy::excessive_precision)]

use jxl_simd::{F32SimdVec, SimdDescriptor};
use plane_buffer::{ImageRect, ImageRectMut, Rect};

#[rustfmt::skip]
const M_ODD_2_FULL: [f32; 16] = [
    0.7803612880645133, 0.7503724413958461, 0.6915472026180500, 0.6061461926677816,
    0.4974513244639910, 0.3696396808349663, 0.2276229915677747, 0.0768588783870783,
    -0.0768588783870783, -0.2276229915677747, -0.3696396808349663, -0.4974513244639910,
    -0.6061461926677816, -0.6915472026180500, -0.7503724413958461, -0.7803612880645133,
];

#[rustfmt::skip]
const M_EVEN_4: [[f32; 2]; 16] = [
    [0.6401806440322567, -0.1401806440322566], [0.6251862206979231, -0.1251862206979231],
    [0.5957736013090250, -0.0957736013090249], [0.5530730963338908, -0.0530730963338907],
    [0.4987256622319957, 0.0012743377680041], [0.4348198404174832, 0.0651801595825169],
    [0.3638114957838874, 0.1361885042161126], [0.2884294391935390, 0.2115705608064610],
    [0.2115705608064609, 0.2884294391935389], [0.1361885042161127, 0.3638114957838873],
    [0.0651801595825168, 0.4348198404174832], [0.0012743377680045, 0.4987256622319955],
    [-0.0530730963338907, 0.5530730963338908], [-0.0957736013090250, 0.5957736013090250],
    [-0.1251862206979232, 0.6251862206979232], [-0.1401806440322567, 0.6401806440322567],
];

#[rustfmt::skip]
const M_ODD_4: [[f32; 2]; 16] = [
    [0.7137483195930941, -0.3845350738498035], [0.6884805337400484, -0.3364247481571444],
    [0.6397723834985382, -0.2444917302096014], [0.5711246929210725, -0.1169406480758447],
    [0.4874168825631062, 0.0348162205999958], [0.3944967003353834, 0.1971458849251421],
    [0.2986897256379531, 0.3553741343978374], [0.2062707617108041, 0.4950559603694190],
    [0.1229424840324865, 0.6032274330734788], [0.0533660599449508, 0.6695311474993554],
    [0.0007839529535533, 0.6871182287829973], [-0.0332328377178786, 0.6532491203969217],
    [-0.0488915897579707, 0.5695413100389557], [-0.0481297982380127, 0.4418425456198428],
    [-0.0344166737042579, 0.2797403393972602], [-0.0124215975128711, 0.0957498751911887],
];

#[rustfmt::skip]
const M_EVEN_8: [[f32; 4]; 32] = [
    [0.6769644818126755, -0.2623578589410301, 0.1221772149087734, -0.0367838377804189],
    [0.6568333772189857, -0.2308054844275337, 0.1056192637296107, -0.0316471565210629],
    [0.6177729924037816, -0.1701326657593134, 0.0743590644502884, -0.0219993910947569],
    [0.5620988946274816, -0.0850068722048679, 0.0319337758709771, -0.0090257982935909],
    [0.4930712723975509, 0.0180452791840001, -0.0167709414159957, 0.0056543898344447],
    [0.4146582703764333, 0.1311630222538295, -0.0659828626713126, 0.0201615700410498],
    [0.3312506107109205, 0.2457813193069746, -0.1095928150908621, 0.0325608850729671],
    [0.2473501004521715, 0.3533132605879401, -0.1417426997814792, 0.0410793387413675],
    [0.1672565224194737, 0.4458284361335090, -0.1573989969399698, 0.0443140383869871],
    [0.0947772820805316, 0.5166713216416214, -0.1528598258577337, 0.0414112221355809],
    [0.0329820562680351, 0.5609690346002404, -0.1261491941827571, 0.0321981033144818],
    [-0.0159792499749371, 0.5759873913144588, -0.0772617290824632, 0.0172535877429418],
    [-0.0509823430459308, 0.5613072031864235, -0.0082341068525326, -0.0020907532879597],
    [-0.0719516997735188, 0.5188080734644339, 0.0769655278445910, -0.0238219015355059],
    [-0.0798014472010905, 0.4524632800475918, 0.1727229406503311, -0.0453847734968322],
    [-0.0763011207725638, 0.3679652596117226, 0.2722153844205341, -0.0638795232596928],
    [-0.0638795232596928, 0.2722153844205341, 0.3679652596117227, -0.0763011207725639],
    [-0.0453847734968327, 0.1727229406503315, 0.4524632800475916, -0.0798014472010905],
    [-0.0238219015355062, 0.0769655278445912, 0.5188080734644338, -0.0719516997735189],
    [-0.0020907532879601, -0.0082341068525323, 0.5613072031864231, -0.0509823430459309],
    [0.0172535877429416, -0.0772617290824632, 0.5759873913144588, -0.0159792499749372],
    [0.0321981033144818, -0.1261491941827571, 0.5609690346002404, 0.0329820562680347],
    [0.0414112221355808, -0.1528598258577338, 0.5166713216416213, 0.0947772820805315],
    [0.0443140383869872, -0.1573989969399699, 0.4458284361335090, 0.1672565224194736],
    [0.0410793387413675, -0.1417426997814790, 0.3533132605879400, 0.2473501004521714],
    [0.0325608850729672, -0.1095928150908625, 0.2457813193069751, 0.3312506107109201],
    [0.0201615700410499, -0.0659828626713126, 0.1311630222538295, 0.4146582703764332],
    [0.0056543898344447, -0.0167709414159957, 0.0180452791840002, 0.4930712723975509],
    [-0.0090257982935909, 0.0319337758709771, -0.0850068722048677, 0.5620988946274816],
    [-0.0219993910947567, 0.0743590644502884, -0.1701326657593133, 0.6177729924037816],
    [-0.0316471565210626, 0.1056192637296107, -0.2308054844275338, 0.6568333772189858],
    [-0.0367838377804187, 0.1221772149087735, -0.2623578589410301, 0.6769644818126757],
];

#[rustfmt::skip]
const M_ODD_8: [[f32; 4]; 32] = [
    [0.6956432544951155, -0.3198472427417048, 0.2233124252623547, -0.1915724736168998],
    [0.6727298063161901, -0.2797461042634375, 0.1917757758314372, -0.1636916106456495],
    [0.6285064409178458, -0.2032047976833021, 0.1326904304143135, -0.1117301898656241],
    [0.5660359460123552, -0.0971780784479711, 0.0535662554269398, -0.0428013049759852],
    [0.4895664806521093, 0.0287805208736145, -0.0354430143558473, 0.0335843593786444],
    [0.4041558143099944, 0.1634671859850041, -0.1227280328680561, 0.1067489059410821],
    [0.3152314969147145, 0.2951287756411393, -0.1965845952879366, 0.1662411122941433],
    [0.2281307603816756, 0.4125997406366578, -0.2465892444232055, 0.2032212014902896],
    [0.1476652513717350, 0.5063559391208119, -0.2648304719353991, 0.2116636973889651],
    [0.0777522051380380, 0.5693768065064881, -0.2468531196211511, 0.1892262741829436],
    [0.0211458289245491, 0.5977296853471553, -0.1922069546808708, 0.1376717143388562],
    [-0.0207086130877254, 0.5908216805656804, -0.1045363690681090, 0.0627832010242804],
    [-0.0476889444866312, 0.5513015447442331, 0.0087986248253192, -0.0262260687585069],
    [-0.0608834406228474, 0.4846325791252407, 0.1375256615117725, -0.1177467489435139],
    [-0.0623695337603363, 0.3983930058902158, 0.2695941121038453, -0.1991340969364303],
    [-0.0549127534767819, 0.3013887587001751, 0.3925085168645926, -0.2582379722965950],
    [-0.0416220640025685, 0.2026820221780408, 0.4947072112474226, -0.2849216957074644],
    [-0.0256007946716640, 0.1106451897803246, 0.5668273048579946, -0.2723877831584449],
    [-0.0096309266461413, 0.0321436719269808, 0.6027109692716979, -0.2181484791541027],
    [0.0040771214655999, -0.0280669037078631, 0.6000386261630212, -0.1245182651164042],
    [0.0140461196054924, -0.0676708405349264, 0.5605184903415737, 0.0014403342051814],
    [0.0195933241923991, -0.0868249650960791, 0.4896138630497831, 0.1485235045142042],
    [0.0207919752151649, -0.0879041972976303, 0.3958435042417223, 0.3024870967461318],
    [0.0183452448417174, -0.0750039772488470, 0.2897400308267853, 0.4475252876708987],
    [0.0133947068037373, -0.0532707918759579, 0.1825907984059754, 0.5679652095659220],
    [0.0072921899706227, -0.0281502963201575, 0.0851105262430306, 0.6499888138334957],
    [0.0013669163562904, -0.0046496427215990, 0.0062021474537490, 0.6831877340869441],
    [-0.0032811691545379, 0.0132940670629404, -0.0480487997561583, 0.6617736902551449],
    [-0.0059357764428028, 0.0232630652028332, -0.0750291311550644, 0.5853042248948990],
    [-0.0063482002808326, 0.0245746081169413, -0.0758271220936475, 0.4588371074790926],
    [-0.0047426883221291, 0.0182424735666712, -0.0550112126553433, 0.2924905044320201],
    [-0.0017459789303477, 0.0066965169683280, -0.0199872064425415, 0.1004527154524818],
];

const fn expand_full<const M: usize, const HALF_M: usize, const H: usize, const HALF_H: usize>(
    me: &[[f32; HALF_M]; HALF_H],
    mo: &[[f32; HALF_M]; HALF_H],
) -> [[f32; H]; M] {
    let mut full = [[0.0f32; H]; M];
    let mut k = 0;
    while k < HALF_M {
        let mut i = 0;
        while i < HALF_H {
            let v_lo = me[i][k] + mo[i][k];
            let v_hi = me[i][k] - mo[i][k];
            full[k][i] = v_lo;
            full[k][H - 1 - i] = v_hi;
            full[M - 1 - k][i] = v_hi;
            full[M - 1 - k][H - 1 - i] = v_lo;
            i += 1;
        }
        k += 1;
    }
    full
}

const M_FULL_4: [[f32; 32]; 4] = expand_full::<4, 2, 32, 16>(&M_EVEN_4, &M_ODD_4);
const M_FULL_8: [[f32; 64]; 8] = expand_full::<8, 4, 64, 32>(&M_EVEN_8, &M_ODD_8);

const M_EVEN_2: [[f32; 1]; 8] = [[0.5]; 8];
const M_ODD_2: [[f32; 1]; 8] = {
    let mut out = [[0.0f32; 1]; 8];
    let mut i = 0;
    while i < 8 {
        out[i][0] = M_ODD_2_FULL[i];
        i += 1;
    }
    out
};

#[inline(always)]
fn horizontal_pass_m<D: SimdDescriptor, const XS: usize, const W: usize>(
    d: D,
    ys: usize,
    lf: &[f32],
    m_full: &[[f32; W]; XS],
    tmp: &mut [f32],
) {
    const { assert!(XS >= 2 && XS.is_multiple_of(2)) };
    for (lr, dst_row) in lf[..XS * ys]
        .chunks_exact(XS)
        .zip(tmp[..ys * W].chunks_exact_mut(W))
    {
        let x: [D::F32Vec; XS] = core::array::from_fn(|k| D::F32Vec::splat(d, lr[k]));
        for (c, dst) in dst_row.chunks_exact_mut(D::F32Vec::LEN).enumerate() {
            let off = c * D::F32Vec::LEN;
            let mut acc = x[1].mul_add(
                D::F32Vec::load(d, &m_full[1][off..]),
                x[0] * D::F32Vec::load(d, &m_full[0][off..]),
            );
            let mut k = 2;
            while k < XS {
                let pair = x[k + 1].mul_add(
                    D::F32Vec::load(d, &m_full[k + 1][off..]),
                    x[k] * D::F32Vec::load(d, &m_full[k][off..]),
                );
                acc += pair;
                k += 2;
            }
            acc.store(dst);
        }
    }
}

#[inline(always)]
fn horizontal_pass_wide<D: SimdDescriptor>(
    d: D,
    xs: usize,
    ys: usize,
    lf: &[f32],
    tmp: &mut [f32],
) {
    let w = 8 * xs;
    assert!(lf.len() >= xs * ys);
    assert!(tmp.len() >= ys * w);
    match xs {
        2 => {
            for (lr, dst_row) in lf[..2 * ys]
                .chunks_exact(2)
                .zip(tmp[..ys * 16].chunks_exact_mut(16))
            {
                let s0 = D::F32Vec::splat(d, 0.5 * (lr[0] + lr[1]));
                let d0 = D::F32Vec::splat(d, lr[0] - lr[1]);
                for (m, dst) in M_ODD_2_FULL
                    .chunks_exact(D::F32Vec::LEN)
                    .zip(dst_row.chunks_exact_mut(D::F32Vec::LEN))
                {
                    d0.mul_add(D::F32Vec::load(d, m), s0).store(dst);
                }
            }
        }
        4 => horizontal_pass_m::<D, 4, 32>(d, ys, lf, &M_FULL_4, tmp),
        8 => horizontal_pass_m::<D, 8, 64>(d, ys, lf, &M_FULL_8, tmp),
        _ => unreachable!("unsupported lf_only xs: {xs}"),
    }
}

#[inline(always)]
fn eval_sym_pair<D: SimdDescriptor, const HALF_M: usize>(
    d: D,
    s: &[D::F32Vec; HALF_M],
    diff: &[D::F32Vec; HALF_M],
    me: &[f32; HALF_M],
    mo: &[f32; HALF_M],
) -> (D::F32Vec, D::F32Vec) {
    let mut ev = s[0] * D::F32Vec::splat(d, me[0]);
    let mut od = diff[0] * D::F32Vec::splat(d, mo[0]);
    let mut k = 1;
    while k < HALF_M {
        ev = s[k].mul_add(D::F32Vec::splat(d, me[k]), ev);
        od = diff[k].mul_add(D::F32Vec::splat(d, mo[k]), od);
        k += 1;
    }
    (ev + od, ev - od)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn vertical_sym_pairs<D: SimdDescriptor, const HALF_M: usize, const HALF_H: usize>(
    d: D,
    s: [D::F32Vec; HALF_M],
    diff: [D::F32Vec; HALF_M],
    me_table: &[[f32; HALF_M]; HALF_H],
    mo_table: &[[f32; HALF_M]; HALF_H],
    out: &mut ImageRectMut<f32>,
    col_x: usize,
    cfl: Option<(D::F32Vec, ImageRect<f32>)>,
) {
    let h = 2 * HALF_H;
    let rect = Rect {
        origin: (col_x, 0),
        size: (D::F32Vec::LEN, h),
    };
    let mut out_col = out.rect(rect);
    let cfl_col = cfl.map(|(cc, y)| (cc, y.rect(rect)));
    for i in 0..HALF_H {
        let (top, bot) = eval_sym_pair(d, &s, &diff, &me_table[i], &mo_table[i]);
        let (top, bot) = match &cfl_col {
            Some((cc, y)) => (
                cc.mul_add(D::F32Vec::load(d, y.row(i)), top),
                cc.mul_add(D::F32Vec::load(d, y.row(h - 1 - i)), bot),
            ),
            None => (top, bot),
        };
        top.store(out_col.row(i));
        bot.store(out_col.row(h - 1 - i));
    }
}

#[inline(always)]
fn vertical_y1<D: SimdDescriptor>(
    d: D,
    t0: D::F32Vec,
    out: &mut ImageRectMut<f32>,
    col_x: usize,
    cfl: Option<(D::F32Vec, ImageRect<f32>)>,
) {
    let rect = Rect {
        origin: (col_x, 0),
        size: (D::F32Vec::LEN, 8),
    };
    let mut out_col = out.rect(rect);
    let cfl_col = cfl.map(|(cc, y)| (cc, y.rect(rect)));
    for i in 0..8 {
        let v = match &cfl_col {
            Some((cc, y)) => cc.mul_add(D::F32Vec::load(d, y.row(i)), t0),
            None => t0,
        };
        v.store(out_col.row(i));
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn vertical_pass_sym<D: SimdDescriptor, const HALF_M: usize, const HALF_H: usize>(
    d: D,
    w: usize,
    tmp: &[f32],
    me_table: &[[f32; HALF_M]; HALF_H],
    mo_table: &[[f32; HALF_M]; HALF_H],
    out: &mut ImageRectMut<f32>,
    cfl: Option<(f32, &ImageRect<f32>)>,
) {
    let ys = 2 * HALF_M;
    let block_rect = Rect {
        origin: (0, 0),
        size: (w, 2 * HALF_H),
    };
    let mut out = out.rect(block_rect);
    let cfl = cfl.map(|(cc_mul, y)| (D::F32Vec::splat(d, cc_mul), y.rect(block_rect)));
    let mut rows: [_; HALF_M] =
        core::array::from_fn(|k| tmp[k * w..(k + 1) * w].chunks_exact(D::F32Vec::LEN));
    let mut mirror_rows: [_; HALF_M] = core::array::from_fn(|k| {
        let m = ys - 1 - k;
        tmp[m * w..(m + 1) * w].chunks_exact(D::F32Vec::LEN)
    });
    for x in 0..(w / D::F32Vec::LEN) {
        let mut s = [D::F32Vec::zero(d); HALF_M];
        let mut diff = [D::F32Vec::zero(d); HALF_M];
        for k in 0..HALF_M {
            let lo = D::F32Vec::load(d, rows[k].next().unwrap());
            let hi = D::F32Vec::load(d, mirror_rows[k].next().unwrap());
            s[k] = lo + hi;
            diff[k] = lo - hi;
        }
        vertical_sym_pairs::<D, HALF_M, HALF_H>(
            d,
            s,
            diff,
            me_table,
            mo_table,
            &mut out,
            x * D::F32Vec::LEN,
            cfl,
        );
    }
}

#[inline(always)]
fn vertical_pass_wide<D: SimdDescriptor>(
    d: D,
    w: usize,
    ys: usize,
    tmp: &[f32],
    out: &mut ImageRectMut<f32>,
    cfl: Option<(f32, &ImageRect<f32>)>,
) {
    assert!(w.is_multiple_of(D::F32Vec::LEN));
    let tmp = &tmp[..ys * w];
    match ys {
        1 => {
            let block_rect = Rect {
                origin: (0, 0),
                size: (w, 8),
            };
            let mut out = out.rect(block_rect);
            let cfl = cfl.map(|(cc_mul, y)| (D::F32Vec::splat(d, cc_mul), y.rect(block_rect)));
            for (x, t0) in tmp.chunks_exact(D::F32Vec::LEN).enumerate() {
                vertical_y1(d, D::F32Vec::load(d, t0), &mut out, x * D::F32Vec::LEN, cfl);
            }
        }
        2 => vertical_pass_sym::<D, 1, 8>(d, w, tmp, &M_EVEN_2, &M_ODD_2, out, cfl),
        4 => vertical_pass_sym::<D, 2, 16>(d, w, tmp, &M_EVEN_4, &M_ODD_4, out, cfl),
        8 => vertical_pass_sym::<D, 4, 32>(d, w, tmp, &M_EVEN_8, &M_ODD_8, out, cfl),
        _ => unreachable!("unsupported lf_only ys: {ys}"),
    }
}

fn lf_only_to_out_xs1<D: SimdDescriptor>(
    d: D,
    ys: usize,
    lf: &[f32],
    out: &mut ImageRectMut<f32>,
    cfl: Option<(f32, &ImageRect<f32>)>,
) {
    d.call(
        #[inline(always)]
        |d| {
            let block_rect = Rect {
                origin: (0, 0),
                size: (8, 8 * ys),
            };
            let mut out = out.rect(block_rect);
            let cfl = cfl.map(|(cc_mul, y)| (D::F32Vec::splat(d, cc_mul), y.rect(block_rect)));
            match ys {
                1 => {
                    let t0 = D::F32Vec::splat(d, lf[0]);
                    for off in (0..8).step_by(D::F32Vec::LEN) {
                        vertical_y1(d, t0, &mut out, off, cfl);
                    }
                }
                2 => {
                    let t0 = D::F32Vec::splat(d, lf[0]);
                    let t1 = D::F32Vec::splat(d, lf[1]);
                    for off in (0..8).step_by(D::F32Vec::LEN) {
                        vertical_sym_pairs::<D, 1, 8>(
                            d,
                            [t0 + t1],
                            [t0 - t1],
                            &M_EVEN_2,
                            &M_ODD_2,
                            &mut out,
                            off,
                            cfl,
                        );
                    }
                }
                4 => {
                    let t0 = D::F32Vec::splat(d, lf[0]);
                    let t1 = D::F32Vec::splat(d, lf[1]);
                    let t2 = D::F32Vec::splat(d, lf[2]);
                    let t3 = D::F32Vec::splat(d, lf[3]);
                    let s = [t0 + t3, t1 + t2];
                    let diff = [t0 - t3, t1 - t2];
                    for off in (0..8).step_by(D::F32Vec::LEN) {
                        vertical_sym_pairs::<D, 2, 16>(
                            d, s, diff, &M_EVEN_4, &M_ODD_4, &mut out, off, cfl,
                        );
                    }
                }
                _ => unreachable!("unsupported lf_only xs=1 ys={ys}"),
            }
        },
    );
}

/// Computes `idct2d(reinterpreting_dct2d(lf))` directly into `out` for blocks with zero AC
/// coefficients and `xs, ys in {1, 2, 4, 8}` (`(1, 8)` is not a valid JXL transform shape).
///
/// When `cfl` is `Some((cc_mul, y_rect))`, adds `cc_mul * y_rect` to every output pixel
/// (in which case `lf` must hold `lf_c - cc_mul * lf_y`).
///
/// `tmp` must have length at least `ys * 8 * xs` when `xs > 1`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn lf_only_to_out<D: SimdDescriptor>(
    d: D,
    xs: usize,
    ys: usize,
    lf: &[f32],
    tmp: &mut [f32],
    out: &mut ImageRectMut<f32>,
    cfl: Option<(f32, &ImageRect<f32>)>,
) {
    if xs == 1 {
        lf_only_to_out_xs1(d.maybe_downgrade_256bit(), ys, lf, out, cfl);
    } else {
        d.call(
            #[inline(always)]
            |d| {
                horizontal_pass_wide(d, xs, ys, lf, tmp);
                vertical_pass_wide(d, 8 * xs, ys, tmp, out, cfl);
            },
        );
    }
}
