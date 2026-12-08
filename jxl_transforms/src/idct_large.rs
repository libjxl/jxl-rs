// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This file contains a generic implementation of large (>32x32) 2d IDCTs.
// They are not implemented in the same way as smaller 2d IDCTs to reduce code size.

#![allow(clippy::excessive_precision)]

use std::any::Any;
use std::f32::consts::SQRT_2;

use jxl_simd::{F32SimdVec, SimdDescriptor};
use plane_buffer::{ImageRectMut, Rect};

use crate::{idct_16_array, idct_32_array};

// Per-quad (w_half, (-1)^n * tan(theta), cos(theta), (-1)^n * cos(theta)) tables
// for 1-pass Radix-4 hybrid IDCT-N:
//   w_half = 1 / (2 * cos((n + 0.5) * pi / (N / 2)))
//   theta  = (n + 0.5) * pi / N,  n = 0 .. N / 4
#[rustfmt::skip]
const RADIX4_WEIGHTS_64: [(f32, f32, f32, f32); 16] = [
    (0.5006029982351963, 0.0245486221089254, 0.9996988186962042, 0.9996988186962042),
    (0.5054709598975436, -0.0737644315224493, 0.9972904566786902, -0.9972904566786902),
    (0.5154473099226246, 0.1233382361367387, 0.9924795345987100, 0.9924795345987100),
    (0.5310425910897841, -0.1735164601378558, 0.9852776423889412, -0.9852776423889412),
    (0.5531038960344445, 0.2245575093171293, 0.9757021300385286, 0.9757021300385286),
    (0.5829349682061339, -0.2767372701404143, 0.9637760657954398, -0.9637760657954398),
    (0.6225041230356648, 0.3303553773443340, 0.9495281805930367, 0.9495281805930367),
    (0.6748083414550057, -0.3857425662711212, 0.9329927988347390, -0.9329927988347390),
    (0.7445362710022986, 0.4432695138908643, 0.9142097557035307, 0.9142097557035307),
    (0.8393496454155268, -0.5033576997992942, 0.8932243011955153, -0.8932243011955153),
    (0.9725682378619608, 0.5664930027303440, 0.8700869911087115, 0.8700869911087115),
    (1.1694399334328847, -0.6332430161775691, 0.8448535652497071, -0.8448535652497071),
    (1.4841646163141662, 0.7042794608650442, 0.8175848131515837, 0.8175848131515837),
    (2.0577810099534108, -0.7804076596539435, 0.7883464276266063, -0.7883464276266063),
    (3.4076084184687190, 0.8626059322567399, 0.7572088465064846, 0.7572088465064846),
    (10.1900081235480329, -0.9520791467009252, 0.7242470829514670, -0.7242470829514670),
];

#[rustfmt::skip]
const RADIX4_WEIGHTS_128: [(f32, f32, f32, f32); 32] = [
    (0.5001506360206510, 0.0122724623795663, 0.9999247018391445, 0.9999247018391445),
    (0.5013584524464084, -0.0368321809948456, 0.9993223845883495, -0.9993223845883495),
    (0.5037887256810443, 0.0614363525815938, 0.9981181129001492, 0.9981181129001492),
    (0.5074711720725553, -0.0861148511976279, 0.9963126121827780, -0.9963126121827780),
    (0.5124514794082247, 0.1108979115959130, 0.9939069700023561, 0.9939069700023561),
    (0.5187927131053328, -0.1358162787093877, 0.9909026354277800, -0.9909026354277800),
    (0.5265773151542700, 0.1609013624534892, 0.9873014181578584, 0.9873014181578584),
    (0.5359098169079920, -0.1861853995275837, 0.9831054874312163, -0.9831054874312163),
    (0.5469204379855088, 0.2117016240239833, 0.9783173707196277, 0.9783173707196277),
    (0.5597698129470802, -0.2374844488160702, 0.9729399522055602, -0.9729399522055602),
    (0.5746551840326600, 0.2635696598999180, 0.9669764710448521, 0.9669764710448521),
    (0.5918185358574165, -0.2899946261126061, 0.9604305194155658, -0.9604305194155658),
    (0.6115573478825099, 0.3167985269526038, 0.9533060403541939, 0.9533060403541939),
    (0.6342389366884031, -0.3440226015924263, 0.9456073253805213, -0.9456073253805213),
    (0.6603198078137061, 0.3717104226127435, 0.9373390119125750, 0.9373390119125750),
    (0.6903721282002123, -0.3999081985145372, 0.9285060804732156, -0.9285060804732156),
    (0.7251205223771985, 0.4286651096994995, 0.9191138516900578, 0.9191138516900578),
    (0.7654941649730891, -0.4580336833706724, 0.9091679830905224, -0.9091679830905224),
    (0.8127020908144905, 0.4880702137228629, 0.8986744656939538, 0.8986744656939538),
    (0.8683447152233481, -0.5188352348999757, 0.8876396204028539, -0.8876396204028539),
    (0.9345835970364075, 0.5503940555372639, 0.8760700941954066, 0.8760700941954066),
    (1.0144082649970547, -0.5828173653349761, 0.8639728561215868, -0.8639728561215868),
    (1.1120716205797176, 0.6161819260948660, 0.8513551931052652, 0.8513551931052652),
    (1.2338327379765710, -0.6505713620801533, 0.8382247055548381, -0.8382247055548381),
    (1.3892939586328277, 0.6860770675448629, 0.8245893027850253, 0.8245893027850253),
    (1.5939722833856311, -0.7227992529642059, 0.8104571982525948, -0.8104571982525948),
    (1.8746759800084078, 0.7608481560702512, 0.7958369046088836, 0.7958369046088836),
    (2.2820500680051619, -0.8003454494993202, 0.7807372285720945, -0.7807372285720945),
    (2.9246284281582162, 0.8414258840072547, 0.7651672656224590, 0.7651672656224590),
    (4.0846110781292477, -0.8842392152253498, 0.7491363945234594, -0.7491363945234594),
    (6.7967507116736332, 0.9289524733703675, 0.7326542716724128, 0.7326542716724128),
    (20.3738781672314531, -0.9757526499323765, 0.7157308252838186, -0.7157308252838186),
];

#[rustfmt::skip]
const RADIX4_WEIGHTS_256: [(f32, f32, f32, f32); 64] = [
    (0.5000376519155477, 0.0061360001576234, 0.9999811752826011, 0.9999811752826011),
    (0.5003390374428216, -0.0184098488693394, 0.9998305817958234, -0.9998305817958234),
    (0.5009427176380873, 0.0306892449982375, 0.9995294175010931, 0.9995294175010931),
    (0.5018505174842379, -0.0429778942540611, 0.9990777277526454, -0.9990777277526454),
    (0.5030651913013697, 0.0552795135139895, 0.9984755805732948, 0.9984755805732948),
    (0.5045904432216454, -0.0675978353297067, 0.9977230666441916, -0.9977230666441916),
    (0.5064309549285542, 0.0799366124747780, 0.9968202992911657, 0.9968202992911657),
    (0.5085924210498143, -0.0922996225441536, 0.9957674144676598, -0.9957674144676598),
    (0.5110815927066812, 0.1046906726178521, 0.9945645707342554, 0.9945645707342554),
    (0.5139063298475396, -0.1171136040011608, 0.9932119492347945, -0.9932119492347945),
    (0.5170756631334912, 0.1295722970540317, 0.9917097536690995, 0.9917097536690995),
    (0.5205998663018917, -0.1420706761227549, 0.9900582102622971, -0.9900582102622971),
    (0.5244905401147240, 0.1546127145874515, 0.9882575677307495, 0.9882575677307495),
    (0.5287607092074876, -0.1672024400394560, 0.9863080972445987, -0.9863080972445987),
    (0.5334249333971333, 0.1798439396032549, 0.9842100923869290, 0.9842100923869290),
    (0.5384994352919840, -0.1925413654183159, 0.9819638691095552, -0.9819638691095552),
    (0.5440022463817783, 0.2052989402968881, 0.9795697656854405, 0.9795697656854405),
    (0.5499533741832360, -0.2181209635746821, 0.9770281426577544, -0.9770281426577544),
    (0.5563749934898856, 0.2310118171722587, 0.9743393827855759, 0.9743393827855759),
    (0.5632916653417023, -0.2439759718859648, 0.9715038909862518, -0.9715038909862518),
    (0.5707305880121454, 0.2570179939283759, 0.9685220942744174, 0.9685220942744174),
    (0.5787218851348208, -0.2701425517394293, 0.9653944416976894, -0.9653944416976894),
    (0.5872989370937893, 0.2833544230907837, 0.9621214042690416, 0.9621214042690416),
    (0.5964987630244563, -0.2966585025074228, 0.9587034748958716, -0.9587034748958716),
    (0.6063624622721460, 0.3100598090321415, 0.9551411683057708, 0.9551411683057708),
    (0.6169357260050706, -0.3235634943603391, 0.9514350209690083, -0.9514350209690083),
    (0.6282694319707711, 0.3371748513744905, 0.9475855910177411, 0.9475855910177411),
    (0.6404203382416639, -0.3508993231098097, 0.9435934581619604, -0.9435934581619604),
    (0.6534518953751283, 0.3647425121849595, 0.9394592236021899, 0.9394592236021899),
    (0.6674352009263413, -0.3787101907342352, 0.9351835099389476, -0.9351835099389476),
    (0.6824501259764195, 0.3928083108804594, 0.9307669610789837, 0.9307669610789837),
    (0.6985866506472291, -0.4070430157909219, 0.9262102421383114, -0.9262102421383114),
    (0.7159464549705746, 0.4214206513620817, 0.9215140393420420, 0.9215140393420420),
    (0.7346448236478627, -0.4359477785824715, 0.9166790599210427, -0.9166790599210427),
    (0.7548129391165311, 0.4506311866273328, 0.9117060320054299, 0.9117060320054299),
    (0.7766006582339630, -0.4654779067430017, 0.9065957045149153, -0.9065957045149153),
    (0.8001798956216941, 0.4804952269840077, 0.9013488470460220, 0.9013488470460220),
    (0.8257487738627852, -0.4956907078712909, 0.8959662497561852, -0.8959662497561852),
    (0.8535367510066064, 0.5110721990459353, 0.8904487232447579, 0.8904487232447579),
    (0.8838110045596234, -0.5266478569994290, 0.8847970984309378, -0.8847970984309378),
    (0.9168844461846523, 0.5424261639687593, 0.8790122264286335, 0.8790122264286335),
    (0.9531258743921193, -0.5584159480927127, 0.8730949784182901, -0.8730949784182901),
    (0.9929729612675466, 0.5746264049346655, 0.8670462455156926, 0.8670462455156926),
    (1.0369490409103890, -0.5910671204870267, 0.8608669386377673, -0.8608669386377673),
    (1.0856850642580145, 0.6077480957834287, 0.8545579883654005, 0.8545579883654005),
    (1.1399486751015042, -0.6246797732569084, 0.8481203448032972, -0.8481203448032972),
    (1.2006832557294167, 0.6418730649957994, 0.8415549774368984, 0.8415549774368984),
    (1.2690611716991191, -0.6593393830640570, 0.8348628749863800, -0.8348628749863800),
    (1.3465576282062861, 0.6770906720694306, 0.8280450452577558, 0.8280450452577558),
    (1.4350550884414341, -0.6951394441815232, 0.8211025149911046, -0.8211025149911046),
    (1.5369941008524954, 0.7134988168225490, 0.8140363297059484, 0.8140363297059484),
    (1.6555965242641195, -0.7321825532768441, 0.8068475535437993, -0.8068475535437993),
    (1.7952052190778898, 0.7512051064911773, 0.7995372691079050, 0.7995372691079050),
    (1.9618178485711659, -0.7705816663670643, 0.7921065773002124, -0.7921065773002124),
    (2.1639578187519790, 0.7903282108790088, 0.7845565971555752, 0.7845565971555752),
    (2.4141600002500763, -0.8104615613893791, 0.7768884656732324, -0.7768884656732324),
    (2.7316450287739396, 0.8309994425720446, 0.7691033376455797, 0.7691033376455797),
    (3.1474621917819090, -0.8519605474036193, 0.7612023854842618, -0.7612023854842618),
    (3.7152427383269746, 0.8733646077339030, 0.7531867990436125, 0.7531867990436125),
    (4.5362909369693565, -0.8952324710068263, 0.7450577854414661, -0.7450577854414661),
    (5.8276883778446544, 0.9175861837708480, 0.7368165688773699, 0.7368165688773699),
    (8.1538486024668142, -0.9404490826945808, 0.7284643904482252, -0.7284643904482252),
    (13.5842902572844597, 0.9638458938907974, 0.7200025079613817, 0.7200025079613817),
    (40.7446881033518338, -0.9878028414515292, 0.7114321957452164, -0.7114321957452164),
];

#[inline(always)]
fn idct_16_in_place<D: SimdDescriptor>(d: D, data: &mut [D::F32Vec; 16]) {
    d.call(
        #[inline(always)]
        |d| idct_16_array(d, data),
    );
}

#[inline(always)]
fn idct_32_in_place<D: SimdDescriptor>(d: D, data: &mut [D::F32Vec; 32]) {
    d.call(
        #[inline(always)]
        |d| idct_32_array(d, data),
    );
}

#[inline(always)]
fn radix4_weights(n: usize) -> &'static [(f32, f32, f32, f32)] {
    match n {
        64 => &RADIX4_WEIGHTS_64,
        128 => &RADIX4_WEIGHTS_128,
        256 => &RADIX4_WEIGHTS_256,
        _ => unreachable!("invalid large-dct size: {n}"),
    }
}

#[inline(always)]
fn split_quarters<T>(buf: &[T], q: usize) -> (&[T], &[T], &[T], &[T]) {
    let (lo, hi) = buf[..4 * q].split_at(2 * q);
    let (a, b) = lo.split_at(q);
    let (u, v) = hi.split_at(q);
    (a, b, u, v)
}

#[inline(always)]
fn split_quarters_mut<T>(buf: &mut [T], q: usize) -> (&mut [T], &mut [T], &mut [T], &mut [T]) {
    let (lo, hi) = buf[..4 * q].split_at_mut(2 * q);
    let (a, b) = lo.split_at_mut(q);
    let (u, v) = hi.split_at_mut(q);
    (a, b, u, v)
}

#[inline(always)]
fn radix4_quad<D: SimdDescriptor>(
    d: D,
    a: D::F32Vec,
    b: D::F32Vec,
    u: D::F32Vec,
    v: D::F32Vec,
    (w_half, t, c, sc): (f32, f32, f32, f32),
) -> (D::F32Vec, D::F32Vec, D::F32Vec, D::F32Vec) {
    let w_half = D::F32Vec::splat(d, w_half);
    let e_lo = b.mul_add(w_half, a);
    let e_hi = b.neg_mul_add(w_half, a);
    let t = D::F32Vec::splat(d, t);
    let p = v.mul_add(t, u);
    let q = u.neg_mul_add(t, v);
    let c = D::F32Vec::splat(d, c);
    let sc = D::F32Vec::splat(d, sc);
    (
        p.mul_add(c, e_lo),
        p.neg_mul_add(c, e_lo),
        q.neg_mul_add(sc, e_hi),
        q.mul_add(sc, e_hi),
    )
}

#[inline(always)]
fn idct_quarter<D: SimdDescriptor>(d: D, quarter: &mut [D::F32Vec], storage: &mut [D::F32Vec]) {
    match quarter.len() {
        16 => idct_16_in_place(d, quarter.try_into().unwrap()),
        32 => idct_32_in_place(d, quarter.try_into().unwrap()),
        64 => idct_64_buf(d, quarter.try_into().unwrap(), storage),
        n => unreachable!("invalid large-dct quarter size: {n}"),
    }
}

/// Loads `n` inputs via `load(0..n)` in monotonic sequential order, scatters them into
/// 4 quarters in `scratch[..n]`, and runs the 4 quarter-size IDCTs.
#[inline(always)]
fn radix4_load_and_quarters<D: SimdDescriptor>(
    d: D,
    n: usize,
    mut load: impl FnMut(usize) -> D::F32Vec,
    storage: &mut [D::F32Vec],
    scratch: &mut [D::F32Vec],
) {
    let q = n / 4;
    let (a, b, u, v) = split_quarters_mut(scratch, q);
    let sqrt2 = D::F32Vec::splat(d, SQRT_2);
    a[0] = load(0);
    u[0] = load(1) * sqrt2;
    let mut prev_b = load(2);
    b[0] = prev_b * sqrt2;
    for j in 1..q {
        let base = 4 * j;
        let o_lo = load(base - 1);
        a[j] = load(base);
        let o_hi = load(base + 1);
        let cur_b = load(base + 2);
        b[j] = prev_b + cur_b;
        prev_b = cur_b;
        u[j] = o_lo + o_hi;
        v[q - j] = o_lo - o_hi;
    }
    v[0] = load(n - 1) * sqrt2;

    idct_quarter(d, a, storage);
    idct_quarter(d, b, storage);
    idct_quarter(d, u, storage);
    idct_quarter(d, v, storage);
}

#[inline(always)]
fn radix4_combine<D: SimdDescriptor>(
    d: D,
    n: usize,
    scratch: &[D::F32Vec],
    mut store: impl FnMut(usize, D::F32Vec),
) {
    let m = n / 2;
    let q = n / 4;
    let (a, b, u, v) = split_quarters(scratch, q);
    for (i, ((((&ai, &bi), &ui), &vi), &w)) in a
        .iter()
        .zip(b.iter())
        .zip(u.iter())
        .zip(v.iter())
        .zip(radix4_weights(n).iter())
        .enumerate()
    {
        let (y0, y3, y1, y2) = radix4_quad(d, ai, bi, ui, vi, w);
        store(i, y0);
        store(n - 1 - i, y3);
        store(m - 1 - i, y1);
        store(m + i, y2);
    }
}

#[inline(always)]
fn idct_64_buf<D: SimdDescriptor>(d: D, data: &mut [D::F32Vec; 64], scratch: &mut [D::F32Vec]) {
    d.call(
        #[inline(always)]
        |d| {
            radix4_load_and_quarters(d, 64, |i| data[i], &mut [], scratch);
            radix4_combine(d, 64, scratch, |i, y| data[i] = y);
        },
    );
}

#[inline(always)]
fn radix4_store_strided<D: SimdDescriptor>(
    d: D,
    n: usize,
    scratch: &[D::F32Vec],
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
) {
    let q = n / 4;
    let (a, b, u, v) = split_quarters(scratch, q);
    let q_stride = q * stride;
    let (d_lo, d_hi) = data.split_at_mut(2 * q_stride);
    let (d0, d1) = d_lo.split_at_mut(q_stride);
    let (d2, d3) = d_hi.split_at_mut(q_stride);

    for ((((((((&ai, &bi), &ui), &vi), &w), r0), r1), r2), r3) in a
        .iter()
        .zip(b.iter())
        .zip(u.iter())
        .zip(v.iter())
        .zip(radix4_weights(n).iter())
        .zip(d0.chunks_exact_mut(stride))
        .zip(d1.chunks_exact_mut(stride).rev())
        .zip(d2.chunks_exact_mut(stride))
        .zip(d3.chunks_mut(stride).rev())
    {
        let (y0, y3, y1, y2) = radix4_quad(d, ai, bi, ui, vi, w);
        y0.store_array(&mut r0[0]);
        y3.store_array(&mut r3[0]);
        y1.store_array(&mut r1[0]);
        y2.store_array(&mut r2[0]);
    }
}

#[inline(always)]
fn do_idct<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
    storage: &mut [D::F32Vec],
    scratch: &mut [D::F32Vec],
) {
    let n = storage.len();
    assert!(stride > 0);
    let end = (n - 1) * stride + 1;
    assert!(end <= data.len());
    let data = &mut data[..end];

    if n == 32 {
        let buf: &mut [D::F32Vec; 32] = storage.try_into().unwrap();
        for (row, dst) in data.chunks(stride).zip(buf.iter_mut()) {
            *dst = D::F32Vec::load_array(d, &row[0]);
        }
        idct_32_in_place(d, buf);
        for (row, src) in data.chunks_mut(stride).zip(buf.iter()) {
            src.store_array(&mut row[0]);
        }
        return;
    }

    let mut rows = data.chunks(stride);
    radix4_load_and_quarters(
        d,
        n,
        |_| D::F32Vec::load_array(d, &rows.next().unwrap()[0]),
        storage,
        scratch,
    );
    radix4_store_strided(d, n, scratch, data, stride);
}

#[inline(always)]
fn do_idct_to_out<D: SimdDescriptor>(
    d: D,
    data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
    storage: &mut [D::F32Vec],
    scratch: &mut [D::F32Vec],
    out: &mut ImageRectMut<f32>,
    out_col: usize,
) {
    let n = storage.len();
    assert!(stride > 0);
    let end = (n - 1) * stride + 1;
    assert!(end <= data.len());
    let data = &data[..end];
    let mut col = out.rect(Rect {
        origin: (out_col, 0),
        size: (D::F32Vec::LEN, n),
    });

    if n == 32 {
        let buf: &mut [D::F32Vec; 32] = storage.try_into().unwrap();
        for (row, dst) in data.chunks(stride).zip(buf.iter_mut()) {
            *dst = D::F32Vec::load_array(d, &row[0]);
        }
        idct_32_in_place(d, buf);
        for (i, &src) in buf.iter().enumerate() {
            src.store(col.row(i));
        }
        return;
    }

    let mut rows = data.chunks(stride);
    radix4_load_and_quarters(
        d,
        n,
        |_| D::F32Vec::load_array(d, &rows.next().unwrap()[0]),
        storage,
        scratch,
    );
    radix4_combine(d, n, scratch, |i, y| y.store(col.row(i)));
}

#[inline(always)]
fn do_idct_rowblock<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
    storage: &mut [D::F32Vec],
    scratch: &mut [D::F32Vec],
) {
    let n = storage.len();
    assert!(n.is_power_of_two() && n.is_multiple_of(D::F32Vec::LEN));
    assert!(data.len() >= n);
    let data = &mut data[..n];

    let row_stride = n / D::F32Vec::LEN;
    let mask = n - 1;
    let idx = |i: usize| (row_stride * (i % D::F32Vec::LEN) + (i / D::F32Vec::LEN)) & mask;

    radix4_load_and_quarters(
        d,
        n,
        |i| D::F32Vec::load_array(d, &data[idx(i)]),
        storage,
        scratch,
    );
    radix4_combine(d, n, scratch, |i, y| y.store_array(&mut data[idx(i)]));
}

#[inline(always)]
fn do_idct_trh_to_out<D: SimdDescriptor>(
    d: D,
    data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray],
    storage: &mut [D::F32Vec],
    scratch: &mut [D::F32Vec],
    out: &mut ImageRectMut<f32>,
    out_col: usize,
) {
    let n = storage.len();
    assert!(n.is_power_of_two() && n.is_multiple_of(2 * D::F32Vec::LEN));
    let row_stride = n / (2 * D::F32Vec::LEN);
    let end = (n - 1) * row_stride + 1;
    assert!(end <= data.len());
    let data = &data[..end];
    let half = n / 2;
    let mask = n - 1;

    // Logical index i < n/2 maps to physical row 2*i;
    // logical index n/2 + j maps to physical row 2*j + 1.
    radix4_load_and_quarters(
        d,
        n,
        |i| {
            let phys = ((i << 1) & mask) + usize::from(i >= half);
            D::F32Vec::load_array(d, &data[row_stride * phys])
        },
        storage,
        scratch,
    );
    let mut col = out.rect(Rect {
        origin: (out_col, 0),
        size: (D::F32Vec::LEN, n),
    });
    radix4_combine(d, n, scratch, |i, y| y.store(col.row(i)));
}

#[inline(always)]
fn maybe_call<D: SimdDescriptor, const OUTLINE: bool>(d: D, f: impl FnOnce(D)) {
    if OUTLINE {
        d.call(f);
    } else {
        f(d);
    }
}

#[inline(always)]
fn idct2d_square<D: SimdDescriptor, const OUTLINE_1D: bool>(
    d: D,
    data: &mut [f32],
    n: usize,
    storage: &mut [D::F32Vec],
    scratch: &mut [D::F32Vec],
    out: &mut ImageRectMut<f32>,
) {
    let mut out = out.rect(Rect {
        origin: (0, 0),
        size: (n, n),
    });
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = n / D::F32Vec::LEN;
    // Step 1: do column-DCTs on the first K columns.
    for i in 0..chunks {
        maybe_call::<D, OUTLINE_1D>(
            d,
            #[inline(always)]
            |d| do_idct(d, &mut data[i..], chunks, &mut storage[..n], scratch),
        );
    }
    // Step 2: do column-DCTs on groups of K columns, transposing KxK blocks and
    // swapping them in their final place as we do so.
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * n + i..], chunks);
        for j in i + 1..chunks {
            D::F32Vec::transpose_square(d, &mut data[j * n + i..], chunks);
            D::F32Vec::transpose_square(d, &mut data[i * n + j..], chunks);
            for k in 0..D::F32Vec::LEN {
                data.swap(i * n + j + k * chunks, j * n + i + k * chunks);
            }
        }
        maybe_call::<D, OUTLINE_1D>(
            d,
            #[inline(always)]
            |d| {
                do_idct_to_out(
                    d,
                    &data[i..],
                    chunks,
                    &mut storage[..n],
                    scratch,
                    &mut out,
                    i * D::F32Vec::LEN,
                )
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn idct2d_wide<D: SimdDescriptor, const OUTLINE_1D: bool>(
    d: D,
    data: &mut [f32],
    c: usize,
    r: usize,
    storage: &mut [D::F32Vec],
    scratch: &mut [D::F32Vec],
    out: &mut ImageRectMut<f32>,
) {
    assert!(r < c);
    let mut out = out.rect(Rect {
        origin: (0, 0),
        size: (c, r),
    });
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = c / D::F32Vec::LEN;
    let row_chunks = r / D::F32Vec::LEN;
    // Step 1: do rowblock-DCTs on the first K rows, transposing KxK blocks first.
    for i in 0..row_chunks {
        for j in 0..column_chunks {
            D::F32Vec::transpose_square(d, &mut data[i * c + j..], column_chunks);
        }
        do_idct_rowblock(d, &mut data[i * c..], &mut storage[..c], scratch);
    }
    // Step 2: do column-DCTs on groups of K columns, transposing KxK blocks back.
    for i in 0..column_chunks {
        for j in 0..row_chunks {
            D::F32Vec::transpose_square(d, &mut data[j * c + i..], column_chunks);
        }
        maybe_call::<D, OUTLINE_1D>(
            d,
            #[inline(always)]
            |d| {
                do_idct_to_out(
                    d,
                    &data[i..],
                    column_chunks,
                    &mut storage[..r],
                    scratch,
                    &mut out,
                    i * D::F32Vec::LEN,
                )
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn idct2d_thin<D: SimdDescriptor, const OUTLINE_1D: bool>(
    d: D,
    data: &mut [f32],
    c: usize,
    r: usize,
    storage: &mut [D::F32Vec],
    scratch: &mut [D::F32Vec],
    out: &mut ImageRectMut<f32>,
) {
    assert!(r > c);
    let mut out = out.rect(Rect {
        origin: (0, 0),
        size: (c, r),
    });
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = c / D::F32Vec::LEN;
    let row_chunks = r / D::F32Vec::LEN;
    // Note: input is transposed, so in the beginning it has ROWS *columns* and COLS *rows*.
    // Step 1: do column-DCTs on columns.
    for i in 0..row_chunks {
        maybe_call::<D, OUTLINE_1D>(
            d,
            #[inline(always)]
            |d| do_idct(d, &mut data[i..], row_chunks, &mut storage[..c], scratch),
        );
    }
    // Step 2: Incrementally transpose each square sub-block of the matrix, then do a column-IDCT which also completes the transpose.
    for i in 0..column_chunks {
        let tr_block = |data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], i, j, l| {
            D::F32Vec::transpose_square(d, &mut data[i * r + j + l * column_chunks..], row_chunks)
        };

        (0..2).for_each(|l| tr_block(data, i, i, l));
        for j in i + 1..column_chunks {
            (0..2).for_each(|l| tr_block(data, i, j, l));
            (0..2).for_each(|l| tr_block(data, j, i, l));
            for l in 0..2 {
                for k in 0..D::F32Vec::LEN {
                    data.swap(
                        i * r + j + k * row_chunks + l * column_chunks,
                        j * r + i + k * row_chunks + l * column_chunks,
                    );
                }
            }
        }
        do_idct_trh_to_out(
            d,
            &data[i..],
            &mut storage[..r],
            scratch,
            &mut out,
            i * D::F32Vec::LEN,
        );
    }
}

/// Reusable scratch storage for heap-backed large (>= 32x64) 2D IDCTs.
#[derive(Default)]
pub struct IdctLargeScratch(Option<Box<dyn Any + Send + Sync>>);

impl IdctLargeScratch {
    #[inline(never)]
    fn get<D: SimdDescriptor>(&mut self, d: D, n: usize) -> (&mut [D::F32Vec], &mut [D::F32Vec]) {
        let buf = self
            .0
            .get_or_insert_with(|| Box::new(Vec::<D::F32Vec>::new()))
            .downcast_mut::<Vec<D::F32Vec>>()
            .unwrap();
        if buf.len() < 2 * n {
            buf.resize(2 * n, D::F32Vec::zero(d));
        }
        buf[..2 * n].split_at_mut(n)
    }
}

fn idct2d_square_entry<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    n: usize,
    out: &mut ImageRectMut<f32>,
    scratch: &mut IdctLargeScratch,
) {
    let (storage, scratch) = scratch.get(d, n);
    d.call(
        #[inline(always)]
        |d| idct2d_square::<D, true>(d, data, n, storage, scratch, out),
    );
}

fn idct2d_wide_entry<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    w: usize,
    h: usize,
    out: &mut ImageRectMut<f32>,
    scratch: &mut IdctLargeScratch,
) {
    let (storage, scratch) = scratch.get(d, w);
    d.call(
        #[inline(always)]
        |d| idct2d_wide::<D, true>(d, data, w, h, storage, scratch, out),
    );
}

fn idct2d_thin_entry<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    w: usize,
    h: usize,
    out: &mut ImageRectMut<f32>,
    scratch: &mut IdctLargeScratch,
) {
    let (storage, scratch) = scratch.get(d, h);
    d.call(
        #[inline(always)]
        |d| idct2d_thin::<D, true>(d, data, w, h, storage, scratch, out),
    );
}

macro_rules! make_idct2d {
    ($name: ident, $h: literal, $w: literal, specialized) => {
        pub fn $name<D: SimdDescriptor>(
            d: D,
            data: &mut [f32],
            out: &mut ImageRectMut<f32>,
            scratch: &mut IdctLargeScratch,
        ) {
            let max_dim = if $w > $h { $w } else { $h };
            let (storage, scratch) = scratch.get(d, max_dim);
            let storage = &mut storage[..max_dim];
            let scratch = &mut scratch[..max_dim];
            d.call(
                #[inline(always)]
                |d| {
                    if $w == $h {
                        idct2d_square::<D, false>(d, data, $w, storage, scratch, out);
                    } else if $w > $h {
                        idct2d_wide::<D, false>(d, data, $w, $h, storage, scratch, out);
                    } else {
                        idct2d_thin::<D, false>(d, data, $w, $h, storage, scratch, out);
                    }
                },
            );
        }
    };
    ($name: ident, $h: literal, $w: literal) => {
        pub fn $name<D: SimdDescriptor>(
            d: D,
            data: &mut [f32],
            out: &mut ImageRectMut<f32>,
            scratch: &mut IdctLargeScratch,
        ) {
            if $w == $h {
                idct2d_square_entry(d, data, $w, out, scratch);
            } else if $w > $h {
                idct2d_wide_entry(d, data, $w, $h, out, scratch);
            } else {
                idct2d_thin_entry(d, data, $w, $h, out, scratch);
            }
        }
    };
}

make_idct2d!(idct2d_32_64, 32, 64, specialized);
make_idct2d!(idct2d_64_32, 64, 32, specialized);
make_idct2d!(idct2d_64_64, 64, 64, specialized);
make_idct2d!(idct2d_64_128, 64, 128);
make_idct2d!(idct2d_128_64, 128, 64);
make_idct2d!(idct2d_128_128, 128, 128);
make_idct2d!(idct2d_128_256, 128, 256);
make_idct2d!(idct2d_256_128, 256, 128);
make_idct2d!(idct2d_256_256, 256, 256);

#[cfg(test)]
#[inline(always)]
fn do_idct_test<D: SimdDescriptor, const N: usize>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
) {
    let mut storage = [D::F32Vec::zero(d); N];
    let mut scratch = [D::F32Vec::zero(d); N];
    d.call(
        #[inline(always)]
        |_| do_idct(d, data, stride, &mut storage, &mut scratch),
    );
}

#[cfg(test)]
pub fn do_idct_64<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
) {
    do_idct_test::<D, 64>(d, data, stride);
}

#[cfg(test)]
pub fn do_idct_128<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
) {
    do_idct_test::<D, 128>(d, data, stride);
}

#[cfg(test)]
pub fn do_idct_256<D: SimdDescriptor>(
    d: D,
    data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray],
    stride: usize,
) {
    do_idct_test::<D, 256>(d, data, stride);
}
