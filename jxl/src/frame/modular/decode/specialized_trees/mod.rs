// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::collections::VecDeque;
use std::ops::Range;

use crate::bit_reader::BitReader;
use crate::entropy_coding::decode::{Histograms, SymbolReader, unpack_signed};
use crate::error::Result;
use crate::frame::modular::decode::channel::ModularChannelDecoder;
use crate::frame::modular::decode::common::{
    References, init_properties_and_references, make_pixel, precompute_references,
};
use crate::frame::modular::decode::specialized_trees::bitset_tree::{
    BitsetTree, BitsetTreeInner, BitsetTreeScratch,
};
use crate::frame::modular::flat_tree::{FlatTreeNode, predict_flat};
use crate::frame::modular::predict::{
    PredictionData, WeightedPredictorScratch, WeightedPredictorState, clamped_gradient,
};
use crate::frame::modular::tree::{TreeNode, compute_properties};
use crate::frame::modular::{ModularChannel, ModularStorage, Predictor, Tree};
use crate::headers::modular::GroupHeader;
use crate::image::ImageRectMut;

mod bitset_tree;

trait MaybeWeightedPredictor: Sized {
    fn compute_properties(
        &mut self,
        prediction_data: PredictionData,
        pos: (usize, usize),
        references: &References,
        prop_buffer: &mut [i32; 256],
    ) -> i64;
    fn update_errors(&mut self, _val: i32, _pos: (usize, usize)) {}
}

impl MaybeWeightedPredictor for () {
    #[inline(always)]
    fn compute_properties(
        &mut self,
        prediction_data: PredictionData,
        pos: (usize, usize),
        references: &References,
        prop_buffer: &mut [i32; 256],
    ) -> i64 {
        compute_properties(prediction_data, None, pos.0, pos.1, references, prop_buffer)
    }
}

impl MaybeWeightedPredictor for WeightedPredictorState<'_> {
    #[inline(always)]
    fn compute_properties(
        &mut self,
        prediction_data: PredictionData,
        pos: (usize, usize),
        references: &References,
        prop_buffer: &mut [i32; 256],
    ) -> i64 {
        compute_properties(
            prediction_data,
            Some(self),
            pos.0,
            pos.1,
            references,
            prop_buffer,
        )
    }
    #[inline(always)]
    fn update_errors(&mut self, val: i32, pos: (usize, usize)) {
        self.update_errors(val, pos);
    }
}

trait Reader: Sized {
    fn read(
        &self,
        reader: &mut SymbolReader,
        histograms: &Histograms,
        br: &mut BitReader,
        cluster: usize,
    ) -> i32;
}

impl Reader for i32 {
    #[inline(always)]
    fn read(&self, _: &mut SymbolReader, _: &Histograms, _: &mut BitReader, _: usize) -> i32 {
        *self
    }
}

struct Reader420NoLz;
impl Reader for Reader420NoLz {
    #[inline(always)]
    fn read(
        &self,
        reader: &mut SymbolReader,
        histograms: &Histograms,
        br: &mut BitReader,
        cluster: usize,
    ) -> i32 {
        reader.read_signed_clustered_config_420(histograms, br, cluster)
    }
}

struct ReaderGeneric;
impl Reader for ReaderGeneric {
    #[inline(always)]
    fn read(
        &self,
        reader: &mut SymbolReader,
        histograms: &Histograms,
        br: &mut BitReader,
        cluster: usize,
    ) -> i32 {
        reader.read_signed_clustered_inline(histograms, br, cluster)
    }
}

struct FlatTreeInner<'a> {
    nodes: &'a [FlatTreeNode],
    references: References<'a>,
    property_buffer: &'a mut [i32; 256],
    storage: ModularStorage,
}

enum DynamicReader {
    SingleSymbol(i32),
    Reader420NoLz(Reader420NoLz),
    ReaderGeneric(ReaderGeneric),
}

impl DynamicReader {
    #[inline(always)]
    fn read(
        &self,
        reader: &mut SymbolReader,
        histograms: &Histograms,
        br: &mut BitReader,
        cluster: usize,
    ) -> i32 {
        match self {
            DynamicReader::SingleSymbol(s) => s.read(reader, histograms, br, cluster),
            DynamicReader::Reader420NoLz(r) => r.read(reader, histograms, br, cluster),
            DynamicReader::ReaderGeneric(r) => r.read(reader, histograms, br, cluster),
        }
    }
}

struct FlatTree<'a, WP> {
    inner: FlatTreeInner<'a>,
    reader: DynamicReader,
    wp_state: WP,
}

impl<'a, WP: MaybeWeightedPredictor> FlatTree<'a, WP> {
    fn new(inner: FlatTreeInner<'a>, reader: DynamicReader, wp_state: WP) -> Self {
        Self {
            inner,
            reader,
            wp_state,
        }
    }
}

impl<WP: MaybeWeightedPredictor> ModularChannelDecoder for FlatTree<'_, WP> {
    fn init_row(&mut self, buffers: &mut [&mut ModularChannel], chan: usize, y: usize) {
        precompute_references(
            buffers,
            chan,
            y,
            &mut self.inner.references,
            self.inner.storage,
        );
        self.inner.property_buffer[GRADIENT_PROPERTY as usize] = 0;
    }

    #[inline(always)]
    fn decode_one(
        &mut self,
        prediction_data: PredictionData,
        pos: (usize, usize),
        reader: &mut SymbolReader,
        br: &mut BitReader,
        histograms: &Histograms,
    ) -> i32 {
        let wp_pred = self.wp_state.compute_properties(
            prediction_data,
            pos,
            &self.inner.references,
            self.inner.property_buffer,
        );
        let prediction_result = predict_flat(
            self.inner.nodes,
            prediction_data,
            wp_pred,
            self.inner.property_buffer,
        );
        let dec = self
            .reader
            .read(reader, histograms, br, prediction_result.context as usize);
        let val = make_pixel(dec, prediction_result.multiplier, prediction_result.guess);
        self.wp_state.update_errors(val, pos);
        val
    }
}

const LUT_MAX_SPLITVAL: i32 = 1023;
const LUT_MIN_SPLITVAL: i32 = -1024;
pub(super) const LUT_TABLE_SIZE: usize = (LUT_MAX_SPLITVAL - LUT_MIN_SPLITVAL + 1) as usize;
const _: () = assert!(LUT_TABLE_SIZE.is_power_of_two());

pub(crate) struct RangeAndNode {
    range: Range<i32>,
    node: u32,
}

fn make_lut<'a>(
    tree: &[TreeNode],
    ans: &'a mut [u8; LUT_TABLE_SIZE],
    stack: &mut Vec<RangeAndNode>,
) -> Option<&'a [u8; LUT_TABLE_SIZE]> {
    stack.clear();
    stack.push(RangeAndNode {
        range: LUT_MIN_SPLITVAL..LUT_MAX_SPLITVAL + 1,
        node: 0,
    });

    while let Some(RangeAndNode { range, node }) = stack.pop() {
        let v = tree[node as usize];
        match v {
            TreeNode::Split {
                val, left, right, ..
            } => {
                let first_left = val + 1;
                if first_left >= range.end || first_left <= range.start {
                    return None;
                }
                stack.push(RangeAndNode {
                    range: first_left..range.end,
                    node: left,
                });
                stack.push(RangeAndNode {
                    range: range.start..first_left,
                    node: right,
                });
            }
            TreeNode::Leaf {
                offset,
                multiplier,
                id,
                ..
            } => {
                if offset != 0 || multiplier != 1 {
                    return None;
                }
                let start = range.start - LUT_MIN_SPLITVAL;
                let end = range.end - LUT_MIN_SPLITVAL;
                ans[start as usize..end as usize].fill(id as u8);
            }
        }
    }

    Some(ans)
}

struct WpOnly<'a, R> {
    lut: &'a [u8; LUT_TABLE_SIZE],
    wp_state: WeightedPredictorState<'a>,
    reader: R,
}

impl<'a, R: Reader> WpOnly<'a, R> {
    fn new(
        tree: &[TreeNode],
        header: &GroupHeader,
        xsize: usize,
        reader: R,
        lut: &'a mut [u8; LUT_TABLE_SIZE],
        lut_stack: &mut Vec<RangeAndNode>,
        wp_scratch: &'a mut WeightedPredictorScratch,
    ) -> Option<Self> {
        let lut = make_lut(tree, lut, lut_stack)?;
        let wp_state = WeightedPredictorState::new(&header.wp_header, xsize, wp_scratch);
        Some(Self {
            lut,
            wp_state,
            reader,
        })
    }
}

impl<'a, R: Reader> ModularChannelDecoder for WpOnly<'a, R> {
    #[inline(always)]
    fn decode_one(
        &mut self,
        prediction_data: PredictionData,
        pos: (usize, usize),
        reader: &mut SymbolReader,
        br: &mut BitReader,
        histograms: &Histograms,
    ) -> i32 {
        let (wp_pred, property) = self.wp_state.predict_and_property(pos, &prediction_data);
        let ctx = self.lut[(property as i64 - LUT_MIN_SPLITVAL as i64)
            .clamp(0, LUT_TABLE_SIZE as i64 - 1) as usize];
        let dec = self.reader.read(reader, histograms, br, ctx as usize);
        let val = dec.wrapping_add(wp_pred as i32);
        self.wp_state.update_errors(val, pos);
        val
    }
}

/// Property 9 is the "gradient property": left + top - topleft
const GRADIENT_PROPERTY: u8 = 9;
const WEIGHTED_PROPERTY: u8 = 15;

struct GradientOnly<'a, R> {
    lut: &'a [u8; LUT_TABLE_SIZE],
    reader: R,
}

impl<'a, R: Reader> GradientOnly<'a, R> {
    fn new(
        tree: &[TreeNode],
        reader: R,
        lut: &'a mut [u8; LUT_TABLE_SIZE],
        lut_stack: &mut Vec<RangeAndNode>,
    ) -> Option<Self> {
        let lut = make_lut(tree, lut, lut_stack)?;
        Some(Self { lut, reader })
    }
}

impl<'a, R: Reader> ModularChannelDecoder for GradientOnly<'a, R> {
    #[inline(always)]
    fn needs_toptop(&self) -> bool {
        false
    }

    #[inline(always)]
    fn decode_one(
        &mut self,
        prediction_data: PredictionData,
        _: (usize, usize),
        reader: &mut SymbolReader,
        br: &mut BitReader,
        histograms: &Histograms,
    ) -> i32 {
        let prop9 = prediction_data
            .left
            .wrapping_add(prediction_data.top)
            .wrapping_sub(prediction_data.topleft);

        let index =
            (prop9 as i64 - LUT_MIN_SPLITVAL as i64).clamp(0, LUT_TABLE_SIZE as i64 - 1) as usize;
        let cluster = self.lut[index];

        let pred = clamped_gradient(
            prediction_data.left as i64,
            prediction_data.top as i64,
            prediction_data.topleft as i64,
        );

        let dec = self.reader.read(reader, histograms, br, cluster as usize);
        dec.wrapping_add(pred as i32)
    }
}

/// libjxl up to 0.12 decoded (and encoded) gradient-only trees with a lookup table over
/// `[-LEGACY_PROP_RANGE, LEGACY_PROP_RANGE)`, into which it clamped the gradient property after
/// computing it in 64 bits. Every other path, and the specification, wrap the property to 32 bits.
const LEGACY_PROP_RANGE: i32 = 512 << 4;

/// Builds the table libjxl's `TreeToLookupTable` built for a pruned gradient-only tree. Returns
/// false if libjxl would not have used its fast path for this tree.
fn make_legacy_lut(tree: &[TreeNode], lut: &mut Vec<u8>, stack: &mut Vec<RangeAndNode>) -> bool {
    lut.clear();
    lut.resize(2 * LEGACY_PROP_RANGE as usize, 0);
    stack.clear();
    stack.push(RangeAndNode {
        range: -LEGACY_PROP_RANGE..LEGACY_PROP_RANGE,
        node: 0,
    });
    while let Some(RangeAndNode { range, node }) = stack.pop() {
        match tree[node as usize] {
            TreeNode::Split {
                val, left, right, ..
            } => {
                if !(-LEGACY_PROP_RANGE - 1..LEGACY_PROP_RANGE - 1).contains(&val) {
                    return false;
                }
                let first_left = (val + 1).clamp(range.start, range.end);
                stack.push(RangeAndNode {
                    range: first_left..range.end,
                    node: left,
                });
                stack.push(RangeAndNode {
                    range: range.start..first_left,
                    node: right,
                });
            }
            TreeNode::Leaf {
                predictor,
                offset,
                multiplier,
                id,
            } => {
                if predictor != Predictor::Gradient || offset != 0 || multiplier != 1 {
                    return false;
                }
                let start = (range.start + LEGACY_PROP_RANGE) as usize;
                let end = (range.end + LEGACY_PROP_RANGE) as usize;
                lut[start..end].fill(id as u8);
            }
        }
    }
    true
}

/// Decodes gradient-only trees the way libjxl up to 0.12 did; see
/// `JxlDecoderOptions::legacy_libjxl_gradient_property`.
struct LegacyGradientOnly<'a> {
    lut: &'a [u8],
}

impl ModularChannelDecoder for LegacyGradientOnly<'_> {
    #[inline(always)]
    fn needs_toptop(&self) -> bool {
        false
    }

    #[inline(always)]
    fn decode_one(
        &mut self,
        prediction_data: PredictionData,
        _: (usize, usize),
        reader: &mut SymbolReader,
        br: &mut BitReader,
        histograms: &Histograms,
    ) -> i32 {
        let left = i64::from(prediction_data.left);
        let top = i64::from(prediction_data.top);
        let topleft = i64::from(prediction_data.topleft);
        let prop9 = (left + top - topleft).clamp(
            i64::from(-LEGACY_PROP_RANGE),
            i64::from(LEGACY_PROP_RANGE - 1),
        );
        let cluster = self.lut[(prop9 + i64::from(LEGACY_PROP_RANGE)) as usize];
        let pred = clamped_gradient(left, top, topleft);
        let dec = ReaderGeneric.read(reader, histograms, br, cluster as usize);
        dec.wrapping_add(pred as i32)
    }
}

struct SingleGradientOnly<R> {
    clustered_ctx: usize,
    reader: R,
}

impl<R: Reader> ModularChannelDecoder for SingleGradientOnly<R> {
    #[inline(always)]
    fn needs_toptop(&self) -> bool {
        false
    }

    #[inline(always)]
    fn decode_one(
        &mut self,
        prediction_data: PredictionData,
        _: (usize, usize),
        reader: &mut SymbolReader,
        br: &mut BitReader,
        histograms: &Histograms,
    ) -> i32 {
        let pred = clamped_gradient(
            prediction_data.left as i64,
            prediction_data.top as i64,
            prediction_data.topleft as i64,
        );
        let dec = self.reader.read(reader, histograms, br, self.clustered_ctx);
        dec.wrapping_add(pred as i32)
    }
}

struct NoTreeZero {
    clustered_ctx: usize,
    single_value: Option<i32>,
    multiplier: u32,
    offset: i64,
}

impl ModularChannelDecoder for NoTreeZero {
    #[inline(never)]
    fn decode_one(
        &mut self,
        _prediction_data: PredictionData,
        _pos: (usize, usize),
        _reader: &mut SymbolReader,
        _br: &mut BitReader,
        _histograms: &Histograms,
    ) -> i32 {
        unreachable!()
    }
    #[inline(never)]
    fn decode_row(
        &mut self,
        buffers: &mut [&mut ModularChannel],
        chan: usize,
        histograms: &Histograms,
        reader: &mut SymbolReader,
        br: &mut BitReader,
        y: usize,
        xsize: usize,
        scratch: Option<&mut [Vec<i32>; 3]>,
    ) {
        let storage = if scratch.is_some() {
            ModularStorage::I16
        } else {
            ModularStorage::I32
        };
        match storage {
            ModularStorage::I16 => {
                let mut rect = ImageRectMut::<i16>::from_raw(buffers[chan].data.as_rect_mut());
                let row = &mut rect.row(y)[..xsize];
                if let Some(sym) = self.single_value {
                    row.fill(make_pixel(sym, self.multiplier, self.offset) as i16);
                } else if self.multiplier == 1 && self.offset == 0 {
                    reader.read_signed_clustered_row(histograms, br, self.clustered_ctx, row);
                } else {
                    for r in row.iter_mut() {
                        let residual =
                            reader.read_signed_clustered_inline(histograms, br, self.clustered_ctx);
                        *r = make_pixel(residual, self.multiplier, self.offset) as i16;
                    }
                }
            }
            ModularStorage::I32 => {
                let mut rect = ImageRectMut::<i32>::from_raw(buffers[chan].data.as_rect_mut());
                let row = &mut rect.row(y)[..xsize];
                if let Some(sym) = self.single_value {
                    row.fill(make_pixel(sym, self.multiplier, self.offset));
                } else if self.multiplier == 1 && self.offset == 0 {
                    reader.read_signed_clustered_row(histograms, br, self.clustered_ctx, row);
                } else {
                    for r in row.iter_mut() {
                        let residual =
                            reader.read_signed_clustered_inline(histograms, br, self.clustered_ctx);
                        *r = make_pixel(residual, self.multiplier, self.offset);
                    }
                }
            }
        }
    }
}

#[derive(Default)]
pub struct TreeScratch {
    pub(super) pruned_tree: Vec<TreeNode>,
    pub(super) pruned_tree_queue: VecDeque<(u32, u32)>,
    pub(super) flat_tree: Vec<FlatTreeNode>,
    pub(super) flat_tree_bfs_queue: VecDeque<usize>,
    pub(super) lut_stack: Vec<RangeAndNode>,
    pub(super) property_buffer: Vec<i32>,
    pub(super) references: Vec<i32>,
    pub(super) bitset_tree_scratch: BitsetTreeScratch,
    pub(super) legacy_lut: Vec<u8>,
    // Exposed for delta palette.
    pub wp_scratch: WeightedPredictorScratch,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_on_specialized_tree<F: FnOnce(&mut dyn ModularChannelDecoder) -> Result<()>>(
    tree: &Tree,
    channel: usize,
    stream: usize,
    xsize: usize,
    header: &GroupHeader,
    storage: ModularStorage,
    tree_scratch: &mut TreeScratch,
    legacy_gradient_property: bool,
    run: F,
) -> Result<()> {
    // TODO(veluca): consider skipping the pruning if header.uses_global_tree is true.
    let TreeScratch {
        pruned_tree,
        pruned_tree_queue: queue,
        flat_tree,
        flat_tree_bfs_queue,
        lut_stack,
        property_buffer,
        wp_scratch,
        references,
        bitset_tree_scratch,
        legacy_lut,
    } = tree_scratch;
    pruned_tree.clear();
    queue.clear();
    pruned_tree.try_reserve(tree.nodes.len())?;
    queue.try_reserve(tree.nodes.len())?;
    queue.push_front((0, 0));

    let mut used_properties = 0u64;
    let mut used_predictors = 0u64;
    let mut max_property_count = 0;
    let mut has_large_split = false;

    // If, after pruning the tree, `is_single_symbol` is true, then `single_symbol` is the
    // only symbol that could possibly be decoded by this tree.
    // TODO(veluca): The single-symbol special case corrupts the lz77 window, so it is
    // disabled for now if lz77 is enabled. Figure out how to make them work together.
    let mut is_single_symbol = !tree.histograms.lz77_params().enabled;
    let mut single_symbol = None;

    let mut max_depth = 0;

    // Obtain a pruned tree without nodes that are not relevant in the current channel and stream.
    // Proceed in BFS order, so that we know that the children of a node will be adjacent.
    // Also re-maps context IDs to cluster IDs.
    while let Some((v, d)) = queue.pop_front() {
        max_depth = max_depth.max(d);
        let mut node = tree.nodes[v as usize];
        match node {
            TreeNode::Split {
                property,
                val,
                left,
                right,
            } if property < 2 => {
                // If the node splits on static properties, re-enqueue its correct child immediately.
                let vv = if property == 0 { channel } else { stream };
                queue.push_front((if vv as i32 > val { left } else { right }, d));
                continue;
            }
            TreeNode::Split {
                property,
                val,
                left,
                right,
            } => {
                if property < 64 {
                    used_properties |= 1 << property;
                } else {
                    used_properties = !0;
                }
                has_large_split |= !(LUT_MIN_SPLITVAL..LUT_MAX_SPLITVAL).contains(&val);
                max_property_count = max_property_count.max(property as usize + 1);
                let base = (queue.len() + pruned_tree.len() + 1) as u32;
                pruned_tree.push(TreeNode::Split {
                    property,
                    val,
                    left: base,
                    right: base + 1,
                });
                queue.push_back((left, d + 1));
                queue.push_back((right, d + 1));
            }
            TreeNode::Leaf { predictor, .. } => {
                used_predictors |= 1 << (predictor as usize);
                let TreeNode::Leaf { id, .. } = &mut node else {
                    unreachable!()
                };
                *id = tree.histograms.map_context_to_cluster(*id as usize) as u32;
                if is_single_symbol {
                    if let Some(sym) = tree.histograms.single_symbol(*id as usize) {
                        if sym >= tree.histograms.uint(*id as usize).split_token() {
                            // This symbol would need extra bits. This is rare enough, so disable
                            // the optimization.
                            is_single_symbol = false;
                        }
                        if single_symbol.is_none() {
                            single_symbol = Some(sym);
                        }
                        if single_symbol != Some(sym) {
                            is_single_symbol = false;
                        }
                    } else {
                        is_single_symbol = false;
                    }
                }
                pruned_tree.push(node);
            }
        }
    }

    if !is_single_symbol {
        single_symbol = None;
    }

    if let [
        TreeNode::Leaf {
            predictor: Predictor::Zero,
            multiplier,
            offset,
            id,
        },
    ] = pruned_tree.as_slice()
    {
        return run(&mut NoTreeZero {
            clustered_ctx: *id as usize,
            single_value: single_symbol.map(unpack_signed),
            multiplier: *multiplier,
            offset: *offset as i64,
        });
    }

    if let [
        TreeNode::Leaf {
            predictor: Predictor::Gradient,
            multiplier: 1,
            offset: 0,
            id,
        },
    ] = pruned_tree.as_slice()
    {
        return run(&mut SingleGradientOnly {
            clustered_ctx: *id as usize,
            reader: ReaderGeneric,
        });
    }

    let gradient_only = used_properties == 1 << GRADIENT_PROPERTY
        && used_predictors == 1 << (Predictor::Gradient as usize);

    if legacy_gradient_property
        && gradient_only
        && make_legacy_lut(pruned_tree, legacy_lut, lut_stack)
    {
        return run(&mut LegacyGradientOnly { lut: legacy_lut });
    }

    let uses_non420 = !tree.histograms.can_use_config_420_fast_path();

    let wp_only = used_properties == 1 << WEIGHTED_PROPERTY
        && used_predictors == 1 << (Predictor::Weighted as usize);

    if !has_large_split && wp_only {
        let lut_scratch = &mut bitset_tree_scratch.property_luts[0];
        if !uses_non420 {
            if let Some(mut wp) = WpOnly::new(
                pruned_tree,
                header,
                xsize,
                Reader420NoLz,
                lut_scratch,
                lut_stack,
                wp_scratch,
            ) {
                return run(&mut wp);
            }
        } else if let Some(mut wp) = WpOnly::new(
            pruned_tree,
            header,
            xsize,
            ReaderGeneric,
            lut_scratch,
            lut_stack,
            wp_scratch,
        ) {
            return run(&mut wp);
        }
    }

    if !has_large_split && gradient_only {
        let lut_scratch = &mut bitset_tree_scratch.property_luts[0];
        if !uses_non420 {
            if let Some(mut grad) =
                GradientOnly::new(pruned_tree, Reader420NoLz, lut_scratch, lut_stack)
            {
                return run(&mut grad);
            }
        } else if let Some(mut grad) =
            GradientOnly::new(pruned_tree, ReaderGeneric, lut_scratch, lut_stack)
        {
            return run(&mut grad);
        }
    }

    let single_symbol = single_symbol.map(unpack_signed);

    let (references, property_buffer) = init_properties_and_references(
        references,
        property_buffer,
        channel,
        stream,
        xsize,
        max_property_count,
    );

    macro_rules! dispatch_run {
        ($decoder: expr) => {{
            if let Some(ss) = single_symbol {
                return run(&mut $decoder(DynamicReader::SingleSymbol(ss)));
            }
            if !uses_non420 {
                return run(&mut $decoder(DynamicReader::Reader420NoLz(Reader420NoLz)));
            }
            return run(&mut $decoder(DynamicReader::ReaderGeneric(ReaderGeneric)));
        }};
    }

    let no_wp = (used_properties & (1 << WEIGHTED_PROPERTY)) == 0
        && (used_predictors & (1 << (Predictor::Weighted as usize))) == 0;

    let num_properties = used_properties.count_ones();
    // TODO(veluca): tweak the constants here.
    let min_depth_for_masked_tree = match num_properties as usize {
        1 => 1,
        2 => 3,
        3..=bitset_tree::MAX_NUM_PROPERTIES => 5,
        _ => u32::MAX,
    };
    // Limit of 256 leaves, i.e. 511 total nodes.
    if !has_large_split && pruned_tree.len() <= 511 && min_depth_for_masked_tree <= max_depth {
        let inner = BitsetTreeInner::new(
            used_properties,
            pruned_tree,
            bitset_tree_scratch,
            references,
            property_buffer,
            storage,
        );
        if no_wp {
            dispatch_run!(|x| BitsetTree::new(inner, x, ()))
        }

        let wp_state = WeightedPredictorState::new(&header.wp_header, xsize, wp_scratch);
        dispatch_run!(|x| BitsetTree::new(inner, x, wp_state))
    }

    Tree::build_flat_tree_into(pruned_tree, flat_tree, flat_tree_bfs_queue)?;

    let inner = FlatTreeInner {
        nodes: flat_tree,
        references,
        property_buffer,
        storage,
    };

    if no_wp {
        dispatch_run!(|x| FlatTree::new(inner, x, ()))
    }

    let wp_state = WeightedPredictorState::new(&header.wp_header, xsize, wp_scratch);
    dispatch_run!(|x| FlatTree::new(inner, x, wp_state))
}
