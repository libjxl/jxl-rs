// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::hint::black_box;
use std::time::Duration;

use criterion::measurement::Measurement;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
};
use jxl_simd::{
    F32SimdVec, I16SimdVec, I32SimdVec, SimdDescriptor, SimdMask, SimdMask16, U8SimdVec,
    U16SimdVec, bench_all_instruction_sets, f16, simd_function,
};

/// Row length used for throughput microbenchmarks.
/// Chosen as a multiple of 64 (the widest SIMD lane count, AVX-512 `u8`) so every
/// instruction set executes full vectors without tail skew.
const ROW_LEN: usize = 1024;

/// Deterministic xorshift64 PRNG so benchmark inputs are bit-identical across runs.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32_unit(&mut self) -> f32 {
        (self.next_u64() as u32 >> 8) as f32 * (1.0 / (1u32 << 24) as f32)
    }
}

fn make_f32_row(len: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..len)
        .map(|_| rng.next_f32_unit() * scale + bias)
        .collect()
}

fn make_f16_row(len: usize, seed: u64) -> Vec<u16> {
    let mut rng = Rng::new(seed);
    (0..len)
        .map(|i| {
            // Mix normal and subnormal values to exercise both paths.
            let v = if i % 16 == 0 {
                (rng.next_f32_unit() - 0.5) * 1e-4
            } else {
                (rng.next_f32_unit() - 0.5) * 20.0
            };
            f16::from_f32(v).to_bits()
        })
        .collect()
}

fn make_i32_row(len: usize, seed: u64) -> Vec<i32> {
    let mut rng = Rng::new(seed);
    (0..len).map(|_| rng.next_u64() as i32).collect()
}

fn make_i16_row(len: usize, seed: u64) -> Vec<i16> {
    let mut rng = Rng::new(seed);
    (0..len).map(|_| rng.next_u64() as i16).collect()
}

fn make_u16_row(len: usize, seed: u64) -> Vec<u16> {
    let mut rng = Rng::new(seed);
    (0..len).map(|_| rng.next_u64() as u16).collect()
}

fn make_u8_row(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    (0..len).map(|_| rng.next_u64() as u8).collect()
}

#[inline(always)]
fn pack_f32_to_u8<D: SimdDescriptor>(
    d: D,
    chan: &[f32],
    zero: D::F32Vec,
    scale: D::F32Vec,
) -> D::U8Vec {
    let u8_len = D::U8Vec::LEN;
    let f32_len = D::F32Vec::LEN;
    let mut buf = [0u8; 64];
    for (s, o) in chan
        .chunks_exact(f32_len)
        .zip(buf[..u8_len].chunks_exact_mut(f32_len))
    {
        D::F32Vec::load(d, s).max(zero).min(scale).round_store_u8(o);
    }
    D::U8Vec::load(d, &buf[..u8_len])
}

fn bench_f32_round_store<D: SimdDescriptor>(
    d: D,
    g: &mut BenchmarkGroup<'_, impl Measurement>,
    isa: &str,
) {
    let src_u8 = make_f32_row(ROW_LEN, 0x1001, 255.0, 0.0);
    let src_u16 = make_f32_row(ROW_LEN, 0x1002, 65535.0, 0.0);
    let mut dst_u8 = vec![0u8; ROW_LEN];
    let mut dst_u16 = vec![0u16; ROW_LEN];

    g.throughput(Throughput::Elements(ROW_LEN as u64));

    g.bench_function(BenchmarkId::new("round_store_u8", isa), |b| {
        b.iter(|| {
            let src = &black_box(src_u8.as_slice())[..ROW_LEN];
            let dst = &mut black_box(dst_u8.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    for (s, o) in src
                        .chunks_exact(D::F32Vec::LEN)
                        .zip(dst.chunks_exact_mut(D::F32Vec::LEN))
                    {
                        D::F32Vec::load(d, s).round_store_u8(o);
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("round_store_u16", isa), |b| {
        b.iter(|| {
            let src = &black_box(src_u16.as_slice())[..ROW_LEN];
            let dst = &mut black_box(dst_u16.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    for (s, o) in src
                        .chunks_exact(D::F32Vec::LEN)
                        .zip(dst.chunks_exact_mut(D::F32Vec::LEN))
                    {
                        D::F32Vec::load(d, s).round_store_u16(o);
                    }
                },
            );
        });
    });

    // Models the fused 4x f32 -> u8 + store_interleaved_3 pattern in jxl's save/identity.rs.
    let src_g = make_f32_row(ROW_LEN, 0x1003, 255.0, 0.0);
    let src_b = make_f32_row(ROW_LEN, 0x1004, 255.0, 0.0);
    let mut dst_rgb8 = vec![0u8; ROW_LEN * 3];
    g.bench_function(BenchmarkId::new("f32_to_rgb8_interleaved", isa), |b| {
        b.iter(|| {
            let r = &black_box(src_u8.as_slice())[..ROW_LEN];
            let gr = &black_box(src_g.as_slice())[..ROW_LEN];
            let bl = &black_box(src_b.as_slice())[..ROW_LEN];
            let out = &mut black_box(dst_rgb8.as_mut_slice())[..ROW_LEN * 3];
            d.call(
                #[inline(always)]
                |d| {
                    let u8_len = D::U8Vec::LEN;
                    let zero = D::F32Vec::zero(d);
                    let scale = D::F32Vec::splat(d, 255.0);
                    for (((rc, gc), bc), out_chunk) in r
                        .chunks_exact(u8_len)
                        .zip(gr.chunks_exact(u8_len))
                        .zip(bl.chunks_exact(u8_len))
                        .zip(out.chunks_exact_mut(u8_len * 3))
                    {
                        let vr = pack_f32_to_u8(d, rc, zero, scale);
                        let vg = pack_f32_to_u8(d, gc, zero, scale);
                        let vb = pack_f32_to_u8(d, bc, zero, scale);
                        D::U8Vec::store_interleaved_3(vr, vg, vb, out_chunk);
                    }
                },
            );
        });
    });
}

fn bench_f16_convert<D: SimdDescriptor>(
    d: D,
    g: &mut BenchmarkGroup<'_, impl Measurement>,
    isa: &str,
) {
    let src_f16 = make_f16_row(ROW_LEN, 0x2001);
    let src_f32 = make_f32_row(ROW_LEN, 0x2002, 20.0, -10.0);
    let mut dst_f32 = vec![0.0f32; ROW_LEN];
    let mut dst_f16 = vec![0u16; ROW_LEN];

    g.throughput(Throughput::Elements(ROW_LEN as u64));

    g.bench_function(BenchmarkId::new("load_f16_bits", isa), |b| {
        b.iter(|| {
            let src = &black_box(src_f16.as_slice())[..ROW_LEN];
            let dst = &mut black_box(dst_f32.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    for (s, o) in src
                        .chunks_exact(D::F32Vec::LEN)
                        .zip(dst.chunks_exact_mut(D::F32Vec::LEN))
                    {
                        D::F32Vec::load_f16_bits(d, s).store(o);
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("store_f16_bits", isa), |b| {
        b.iter(|| {
            let src = &black_box(src_f32.as_slice())[..ROW_LEN];
            let dst = &mut black_box(dst_f16.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    for (s, o) in src
                        .chunks_exact(D::F32Vec::LEN)
                        .zip(dst.chunks_exact_mut(D::F32Vec::LEN))
                    {
                        D::F32Vec::load(d, s).store_f16_bits(o);
                    }
                },
            );
        });
    });
}

fn bench_f32_interleave<D: SimdDescriptor>(
    d: D,
    g: &mut BenchmarkGroup<'_, impl Measurement>,
    isa: &str,
) {
    let chans: Vec<Vec<f32>> = (0..8)
        .map(|i| make_f32_row(ROW_LEN, 0x3000 + i as u64, 1.0, 0.0))
        .collect();
    let mut out2 = vec![0.0f32; ROW_LEN * 2];
    let mut out3 = vec![0.0f32; ROW_LEN * 3];
    let mut out4 = vec![0.0f32; ROW_LEN * 4];
    // 512 * 8 * 4B = 16 KiB output + 16 KiB inputs = 32 KiB (L1D-resident).
    const ROW_LEN_8: usize = 512;
    let mut out8 = vec![0.0f32; ROW_LEN_8 * 8];

    g.throughput(Throughput::Elements(ROW_LEN as u64));

    g.bench_function(BenchmarkId::new("store_interleaved_2", isa), |b| {
        b.iter(|| {
            let c0 = &black_box(chans[0].as_slice())[..ROW_LEN];
            let c1 = &black_box(chans[1].as_slice())[..ROW_LEN];
            let out = &mut black_box(out2.as_mut_slice())[..ROW_LEN * 2];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::F32Vec::LEN;
                    for ((a, b), o) in c0
                        .chunks_exact(len)
                        .zip(c1.chunks_exact(len))
                        .zip(out.chunks_exact_mut(len * 2))
                    {
                        D::F32Vec::store_interleaved_2(
                            D::F32Vec::load(d, a),
                            D::F32Vec::load(d, b),
                            o,
                        );
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("store_interleaved_3", isa), |b| {
        b.iter(|| {
            let c0 = &black_box(chans[0].as_slice())[..ROW_LEN];
            let c1 = &black_box(chans[1].as_slice())[..ROW_LEN];
            let c2 = &black_box(chans[2].as_slice())[..ROW_LEN];
            let out = &mut black_box(out3.as_mut_slice())[..ROW_LEN * 3];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::F32Vec::LEN;
                    for (((a, b), c), o) in c0
                        .chunks_exact(len)
                        .zip(c1.chunks_exact(len))
                        .zip(c2.chunks_exact(len))
                        .zip(out.chunks_exact_mut(len * 3))
                    {
                        D::F32Vec::store_interleaved_3(
                            D::F32Vec::load(d, a),
                            D::F32Vec::load(d, b),
                            D::F32Vec::load(d, c),
                            o,
                        );
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("store_interleaved_4", isa), |b| {
        b.iter(|| {
            let c0 = &black_box(chans[0].as_slice())[..ROW_LEN];
            let c1 = &black_box(chans[1].as_slice())[..ROW_LEN];
            let c2 = &black_box(chans[2].as_slice())[..ROW_LEN];
            let c3 = &black_box(chans[3].as_slice())[..ROW_LEN];
            let out = &mut black_box(out4.as_mut_slice())[..ROW_LEN * 4];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::F32Vec::LEN;
                    for ((((a, b), c), e), o) in c0
                        .chunks_exact(len)
                        .zip(c1.chunks_exact(len))
                        .zip(c2.chunks_exact(len))
                        .zip(c3.chunks_exact(len))
                        .zip(out.chunks_exact_mut(len * 4))
                    {
                        D::F32Vec::store_interleaved_4(
                            D::F32Vec::load(d, a),
                            D::F32Vec::load(d, b),
                            D::F32Vec::load(d, c),
                            D::F32Vec::load(d, e),
                            o,
                        );
                    }
                },
            );
        });
    });

    g.throughput(Throughput::Elements(ROW_LEN_8 as u64));
    g.bench_function(BenchmarkId::new("store_interleaved_8", isa), |b| {
        b.iter(|| {
            let c0 = &black_box(chans[0].as_slice())[..ROW_LEN_8];
            let c1 = &black_box(chans[1].as_slice())[..ROW_LEN_8];
            let c2 = &black_box(chans[2].as_slice())[..ROW_LEN_8];
            let c3 = &black_box(chans[3].as_slice())[..ROW_LEN_8];
            let c4 = &black_box(chans[4].as_slice())[..ROW_LEN_8];
            let c5 = &black_box(chans[5].as_slice())[..ROW_LEN_8];
            let c6 = &black_box(chans[6].as_slice())[..ROW_LEN_8];
            let c7 = &black_box(chans[7].as_slice())[..ROW_LEN_8];
            let out = &mut black_box(out8.as_mut_slice())[..ROW_LEN_8 * 8];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::F32Vec::LEN;
                    for ((((((((v0, v1), v2), v3), v4), v5), v6), v7), o) in c0
                        .chunks_exact(len)
                        .zip(c1.chunks_exact(len))
                        .zip(c2.chunks_exact(len))
                        .zip(c3.chunks_exact(len))
                        .zip(c4.chunks_exact(len))
                        .zip(c5.chunks_exact(len))
                        .zip(c6.chunks_exact(len))
                        .zip(c7.chunks_exact(len))
                        .zip(out.chunks_exact_mut(len * 8))
                    {
                        D::F32Vec::store_interleaved_8(
                            D::F32Vec::load(d, v0),
                            D::F32Vec::load(d, v1),
                            D::F32Vec::load(d, v2),
                            D::F32Vec::load(d, v3),
                            D::F32Vec::load(d, v4),
                            D::F32Vec::load(d, v5),
                            D::F32Vec::load(d, v6),
                            D::F32Vec::load(d, v7),
                            o,
                        );
                    }
                },
            );
        });
    });
}

fn bench_u8_u16_interleave<D: SimdDescriptor>(
    d: D,
    g: &mut BenchmarkGroup<'_, impl Measurement>,
    isa: &str,
) {
    let u8_chans: Vec<Vec<u8>> = (0..4)
        .map(|i| make_u8_row(ROW_LEN, 0x4000 + i as u64))
        .collect();
    let u16_chans: Vec<Vec<u16>> = (0..4)
        .map(|i| make_u16_row(ROW_LEN, 0x4100 + i as u64))
        .collect();
    let mut out_u8_3 = vec![0u8; ROW_LEN * 3];
    let mut out_u8_4 = vec![0u8; ROW_LEN * 4];
    let mut out_u16_3 = vec![0u16; ROW_LEN * 3];
    let mut out_u16_4 = vec![0u16; ROW_LEN * 4];

    g.throughput(Throughput::Elements(ROW_LEN as u64));

    g.bench_function(BenchmarkId::new("u8_store_interleaved_3", isa), |b| {
        b.iter(|| {
            let c0 = &black_box(u8_chans[0].as_slice())[..ROW_LEN];
            let c1 = &black_box(u8_chans[1].as_slice())[..ROW_LEN];
            let c2 = &black_box(u8_chans[2].as_slice())[..ROW_LEN];
            let out = &mut black_box(out_u8_3.as_mut_slice())[..ROW_LEN * 3];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::U8Vec::LEN;
                    for (((a, b), c), o) in c0
                        .chunks_exact(len)
                        .zip(c1.chunks_exact(len))
                        .zip(c2.chunks_exact(len))
                        .zip(out.chunks_exact_mut(len * 3))
                    {
                        D::U8Vec::store_interleaved_3(
                            D::U8Vec::load(d, a),
                            D::U8Vec::load(d, b),
                            D::U8Vec::load(d, c),
                            o,
                        );
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("u8_store_interleaved_4", isa), |b| {
        b.iter(|| {
            let c0 = &black_box(u8_chans[0].as_slice())[..ROW_LEN];
            let c1 = &black_box(u8_chans[1].as_slice())[..ROW_LEN];
            let c2 = &black_box(u8_chans[2].as_slice())[..ROW_LEN];
            let c3 = &black_box(u8_chans[3].as_slice())[..ROW_LEN];
            let out = &mut black_box(out_u8_4.as_mut_slice())[..ROW_LEN * 4];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::U8Vec::LEN;
                    for ((((a, b), c), e), o) in c0
                        .chunks_exact(len)
                        .zip(c1.chunks_exact(len))
                        .zip(c2.chunks_exact(len))
                        .zip(c3.chunks_exact(len))
                        .zip(out.chunks_exact_mut(len * 4))
                    {
                        D::U8Vec::store_interleaved_4(
                            D::U8Vec::load(d, a),
                            D::U8Vec::load(d, b),
                            D::U8Vec::load(d, c),
                            D::U8Vec::load(d, e),
                            o,
                        );
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("u16_store_interleaved_3", isa), |b| {
        b.iter(|| {
            let c0 = &black_box(u16_chans[0].as_slice())[..ROW_LEN];
            let c1 = &black_box(u16_chans[1].as_slice())[..ROW_LEN];
            let c2 = &black_box(u16_chans[2].as_slice())[..ROW_LEN];
            let out = &mut black_box(out_u16_3.as_mut_slice())[..ROW_LEN * 3];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::U16Vec::LEN;
                    for (((a, b), c), o) in c0
                        .chunks_exact(len)
                        .zip(c1.chunks_exact(len))
                        .zip(c2.chunks_exact(len))
                        .zip(out.chunks_exact_mut(len * 3))
                    {
                        D::U16Vec::store_interleaved_3(
                            D::U16Vec::load(d, a),
                            D::U16Vec::load(d, b),
                            D::U16Vec::load(d, c),
                            o,
                        );
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("u16_store_interleaved_4", isa), |b| {
        b.iter(|| {
            let c0 = &black_box(u16_chans[0].as_slice())[..ROW_LEN];
            let c1 = &black_box(u16_chans[1].as_slice())[..ROW_LEN];
            let c2 = &black_box(u16_chans[2].as_slice())[..ROW_LEN];
            let c3 = &black_box(u16_chans[3].as_slice())[..ROW_LEN];
            let out = &mut black_box(out_u16_4.as_mut_slice())[..ROW_LEN * 4];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::U16Vec::LEN;
                    for ((((a, b), c), e), o) in c0
                        .chunks_exact(len)
                        .zip(c1.chunks_exact(len))
                        .zip(c2.chunks_exact(len))
                        .zip(c3.chunks_exact(len))
                        .zip(out.chunks_exact_mut(len * 4))
                    {
                        D::U16Vec::store_interleaved_4(
                            D::U16Vec::load(d, a),
                            D::U16Vec::load(d, b),
                            D::U16Vec::load(d, c),
                            D::U16Vec::load(d, e),
                            o,
                        );
                    }
                },
            );
        });
    });
}

fn bench_i32_i16_ops<D: SimdDescriptor>(
    d: D,
    g: &mut BenchmarkGroup<'_, impl Measurement>,
    isa: &str,
) {
    let i32_a = make_i32_row(ROW_LEN, 0x5001);
    let i32_b = make_i32_row(ROW_LEN, 0x5002);
    let i16_a = make_i16_row(ROW_LEN, 0x5003);
    let i16_b = make_i16_row(ROW_LEN, 0x5004);
    let mut dst_i32 = vec![0i32; ROW_LEN];
    let mut dst_i16 = vec![0i16; ROW_LEN];
    let mut dst_u16 = vec![0u16; ROW_LEN];
    let mut dst_u8 = vec![0u8; ROW_LEN];

    g.throughput(Throughput::Elements(ROW_LEN as u64));

    g.bench_function(BenchmarkId::new("i32_mul_wide_take_high", isa), |b| {
        b.iter(|| {
            let a = &black_box(i32_a.as_slice())[..ROW_LEN];
            let b_in = &black_box(i32_b.as_slice())[..ROW_LEN];
            let out = &mut black_box(dst_i32.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::I32Vec::LEN;
                    for ((ca, cb), co) in a
                        .chunks_exact(len)
                        .zip(b_in.chunks_exact(len))
                        .zip(out.chunks_exact_mut(len))
                    {
                        D::I32Vec::load(d, ca)
                            .mul_wide_take_high(D::I32Vec::load(d, cb))
                            .store(co);
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("i32_store_u8", isa), |b| {
        b.iter(|| {
            let a = &black_box(i32_a.as_slice())[..ROW_LEN];
            let out = &mut black_box(dst_u8.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::I32Vec::LEN;
                    for (ca, co) in a.chunks_exact(len).zip(out.chunks_exact_mut(len)) {
                        D::I32Vec::load(d, ca).store_u8(co);
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("i32_store_u16", isa), |b| {
        b.iter(|| {
            let a = &black_box(i32_a.as_slice())[..ROW_LEN];
            let out = &mut black_box(dst_u16.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::I32Vec::LEN;
                    for (ca, co) in a.chunks_exact(len).zip(out.chunks_exact_mut(len)) {
                        D::I32Vec::load(d, ca).store_u16(co);
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("i16_store_u8", isa), |b| {
        b.iter(|| {
            let a = &black_box(i16_a.as_slice())[..ROW_LEN];
            let out = &mut black_box(dst_u8.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::I16Vec::LEN;
                    for (ca, co) in a.chunks_exact(len).zip(out.chunks_exact_mut(len)) {
                        D::I16Vec::load(d, ca).store_u8(co);
                    }
                },
            );
        });
    });

    // Models the legacy [0, 255] mask-based clamp + store_u8 pattern.
    g.bench_function(BenchmarkId::new("i16_clamp_mask_store_u8", isa), |b| {
        b.iter(|| {
            let a = &black_box(i16_a.as_slice())[..ROW_LEN];
            let out = &mut black_box(dst_u8.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::I16Vec::LEN;
                    let zero = D::I16Vec::zero(d);
                    let max = D::I16Vec::splat(d, 255);
                    for (ca, co) in a.chunks_exact(len).zip(out.chunks_exact_mut(len)) {
                        let v = D::I16Vec::load(d, ca);
                        let v = v.lt_zero().if_then_else_i16(zero, v);
                        let v = v.gt(max).if_then_else_i16(max, v);
                        v.store_u8(co);
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("i16_mul_wide_take_high", isa), |b| {
        b.iter(|| {
            let a = &black_box(i16_a.as_slice())[..ROW_LEN];
            let b_in = &black_box(i16_b.as_slice())[..ROW_LEN];
            let out = &mut black_box(dst_i16.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    let len = D::I16Vec::LEN;
                    for ((ca, cb), co) in a
                        .chunks_exact(len)
                        .zip(b_in.chunks_exact(len))
                        .zip(out.chunks_exact_mut(len))
                    {
                        D::I16Vec::load(d, ca)
                            .mul_wide_take_high(D::I16Vec::load(d, cb))
                            .store(co);
                    }
                },
            );
        });
    });
}

fn bench_f32_misc<D: SimdDescriptor>(
    d: D,
    g: &mut BenchmarkGroup<'_, impl Measurement>,
    isa: &str,
) {
    let a = make_f32_row(ROW_LEN, 0x6001, 10.0, -5.0);
    let b_in = make_f32_row(ROW_LEN, 0x6002, 10.0, -5.0);
    let idx_data: Vec<i32> = make_i32_row(ROW_LEN, 0x6003)
        .into_iter()
        .map(|v| v & 7)
        .collect();
    let table: [f32; 8] = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.15];
    let mut dst = vec![0.0f32; ROW_LEN];

    g.throughput(Throughput::Elements(ROW_LEN as u64));

    g.bench_function(BenchmarkId::new("min_max_clamp", isa), |b| {
        b.iter(|| {
            let a = &black_box(a.as_slice())[..ROW_LEN];
            let out = &mut black_box(dst.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    let lo = D::F32Vec::splat(d, -2.0);
                    let hi = D::F32Vec::splat(d, 2.0);
                    let len = D::F32Vec::LEN;
                    for (ca, co) in a.chunks_exact(len).zip(out.chunks_exact_mut(len)) {
                        D::F32Vec::load(d, ca).max(lo).min(hi).store(co);
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("table_lookup_bf16_8", isa), |b| {
        b.iter(|| {
            let idx = &black_box(idx_data.as_slice())[..ROW_LEN];
            let tbl = black_box(&table);
            let out = &mut black_box(dst.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    let prepared = D::F32Vec::prepare_table_bf16_8(d, tbl);
                    let len = D::I32Vec::LEN;
                    for (ci, co) in idx.chunks_exact(len).zip(out.chunks_exact_mut(len)) {
                        let indices = D::I32Vec::load(d, ci);
                        D::F32Vec::table_lookup_bf16_8(d, prepared, indices).store(co);
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("mask_all", isa), |b| {
        b.iter(|| {
            let a = &black_box(a.as_slice())[..ROW_LEN];
            let b_in = &black_box(b_in.as_slice())[..ROW_LEN];
            let count = d.call(
                #[inline(always)]
                |d| {
                    let len = D::F32Vec::LEN;
                    let mut acc = 0usize;
                    for (ca, cb) in a.chunks_exact(len).zip(b_in.chunks_exact(len)) {
                        let va = D::F32Vec::load(d, ca);
                        let vb = D::F32Vec::load(d, cb);
                        acc += usize::from(va.gt(vb).all());
                    }
                    acc
                },
            );
            black_box(count);
        });
    });
}

fn bench_transpose<D: SimdDescriptor>(
    d: D,
    g: &mut BenchmarkGroup<'_, impl Measurement>,
    isa: &str,
) {
    let f32_len = D::F32Vec::LEN;
    let i16_len = D::I16Vec::LEN;
    // ROW_LEN = 1024 is an exact multiple of LEN^2 for every supported ISA (up to 32x32 i16).
    let mut f32_buf = make_f32_row(ROW_LEN, 0x7001, 1.0, 0.0);
    let mut i16_buf = make_i16_row(ROW_LEN, 0x7002);

    g.throughput(Throughput::Elements(ROW_LEN as u64));

    g.bench_function(BenchmarkId::new("f32_transpose_square", isa), |b| {
        b.iter(|| {
            let data = &mut black_box(f32_buf.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    let arrs = D::F32Vec::make_array_slice_mut(data);
                    for tile in arrs.chunks_exact_mut(f32_len) {
                        D::F32Vec::transpose_square(d, tile, 1);
                    }
                },
            );
        });
    });

    g.bench_function(BenchmarkId::new("i16_transpose_square", isa), |b| {
        b.iter(|| {
            let data = &mut black_box(i16_buf.as_mut_slice())[..ROW_LEN];
            d.call(
                #[inline(always)]
                |d| {
                    let arrs = D::I16Vec::make_array_slice_mut(data);
                    for tile in arrs.chunks_exact_mut(i16_len) {
                        D::I16Vec::transpose_square(d, tile, 1);
                    }
                },
            );
        });
    });
}

simd_function!(
    tiny_scale_dispatch,
    d: D,
    fn tiny_scale_simd(src: &[f32], dst: &mut [f32], scale: f32) {
        let s = D::F32Vec::splat(d, scale);
        for (a, o) in src
            .chunks_exact(D::F32Vec::LEN)
            .zip(dst.chunks_exact_mut(D::F32Vec::LEN))
        {
            (D::F32Vec::load(d, a) * s).store(o);
        }
    }
);

/// Prevents LLVM from inlining `tiny_scale_dispatch` into the benchmark loop and
/// hoisting feature detection across iterations.
#[inline(never)]
fn invoke_tiny_scale(src: &[f32], dst: &mut [f32], scale: f32) {
    tiny_scale_dispatch(src, dst, scale);
}

fn simd_round_store_benches(c: &mut Criterion) {
    let mut group = c.benchmark_group("f32_round_store");
    let g = &mut group;
    bench_all_instruction_sets!(bench_f32_round_store, g);
    group.finish();
}

fn f16_convert_benches(c: &mut Criterion) {
    let mut group = c.benchmark_group("f16_convert");
    let g = &mut group;
    bench_all_instruction_sets!(bench_f16_convert, g);
    group.finish();
}

fn f32_interleave_benches(c: &mut Criterion) {
    let mut group = c.benchmark_group("f32_interleave");
    let g = &mut group;
    bench_all_instruction_sets!(bench_f32_interleave, g);
    group.finish();
}

fn u8_u16_interleave_benches(c: &mut Criterion) {
    let mut group = c.benchmark_group("u8_u16_interleave");
    let g = &mut group;
    bench_all_instruction_sets!(bench_u8_u16_interleave, g);
    group.finish();
}

fn i32_i16_ops_benches(c: &mut Criterion) {
    let mut group = c.benchmark_group("i32_i16_ops");
    let g = &mut group;
    bench_all_instruction_sets!(bench_i32_i16_ops, g);
    group.finish();
}

fn f32_misc_benches(c: &mut Criterion) {
    let mut group = c.benchmark_group("f32_misc");
    let g = &mut group;
    bench_all_instruction_sets!(bench_f32_misc, g);
    group.finish();
}

fn transpose_benches(c: &mut Criterion) {
    let mut group = c.benchmark_group("transpose");
    let g = &mut group;
    bench_all_instruction_sets!(bench_transpose, g);
    group.finish();
}

fn dispatch_benches(c: &mut Criterion) {
    let mut g = c.benchmark_group("dispatch");
    let src = make_f32_row(64, 0x8001, 1.0, 0.0);
    let mut dst = vec![0.0f32; 64];
    const CALLS: usize = 1024;
    g.throughput(Throughput::Elements(CALLS as u64));
    g.bench_function("simd_function_64elem_x1024", |b| {
        b.iter(|| {
            for _ in 0..CALLS {
                invoke_tiny_scale(
                    black_box(src.as_slice()),
                    black_box(dst.as_mut_slice()),
                    black_box(1.5f32),
                );
            }
        });
    });
    g.finish();
}

criterion_group!(
    name = benches;
    config = Criterion::default()
        .sample_size(50)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1));
    targets =
        simd_round_store_benches,
        f16_convert_benches,
        f32_interleave_benches,
        u8_u16_interleave_benches,
        i32_i16_ops_benches,
        f32_misc_benches,
        transpose_benches,
        dispatch_benches
);
criterion_main!(benches);
