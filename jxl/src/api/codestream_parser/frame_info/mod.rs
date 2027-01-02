// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::collections::{HashSet, VecDeque};
use std::io::IoSliceMut;

use crate::api::box_parser::CodestreamInput;
use crate::api::codestream_parser::{
    CodestreamParser, FrameDecodeContext, ProcessMode, check_size_limit, validate_output_buffers,
};
use crate::api::{
    JxlColorProfile, JxlDecoderOptions, JxlOutputBuffer, JxlParallelRunner, JxlPixelFormat,
    SmallBuffer,
};
use crate::bit_reader::BitReader;
use crate::error::{Error, Result};
use crate::frame::{DecoderState, Frame, HfMetaSplitter, LfImageSplitter, Section};
use crate::headers::FileHeader;
use crate::headers::encodings::UnconditionalCoder;
use crate::headers::frame_header::{Encoding, FrameHeader, FrameType};
use crate::headers::toc::{IncrementalTocReader, Toc};
use crate::image::BufferRecycler;
use crate::util::NewWithCapacity;
use crate::util::sync::Arc;

mod replay;

use self::replay::ReplayCache;

struct SectionBuffer {
    len: usize,
    data: Vec<u8>,
    section: Section,
}

#[derive(Debug)]
struct SectionState {
    lf_global_done: bool,
    remaining_lf: usize,
    hf_global_done: bool,
    completed_passes: Vec<u8>,
    lf_global_flush_len: usize,
}

impl SectionState {
    fn new(num_lf_groups: usize, num_groups: usize) -> Self {
        Self {
            lf_global_done: false,
            remaining_lf: num_lf_groups,
            hf_global_done: false,
            completed_passes: vec![0; num_groups],
            lf_global_flush_len: 0,
        }
    }
}

pub struct FrameInfo {
    frame_header: Option<FrameHeader>,
    toc_parser: Option<IncrementalTocReader>,
    frame: Option<Box<Frame>>,
    // DecoderState extracted when dropping a completed frame early while keeping stored slots.
    finalized_decoder_state: Option<Box<DecoderState>>,
    // Keeps track of whether pixels have been modified.
    pixels_dirty: bool,
    buffer_recycler: Arc<BufferRecycler>,

    // Section information.
    sections: VecDeque<SectionBuffer>,
    section_size: u64,
    ready_section_data: usize,
    section_state: SectionState,

    // Ready section buffers indexed by `Frame::get_section_idx`.
    ready_sections: Vec<Option<Arc<Vec<u8>>>>,
    ready_lf_groups: Vec<usize>,
    // group indices that *might* have new renderable data.
    candidate_hf_sections: HashSet<usize>,
    // The frame counters before the next frame (visible frames, and non-visible frames since the
    // last visible one), which seed its noise. They are counted here rather than in the decoder
    // state so that frames skipped by a seek count too.
    frame_counters: (usize, usize),
    // Which stored frames to keep in the next frame's decoder state (see `reset`).
    keep_slots: [bool; 8],
    // Cumulative samples across consecutive non-visible frames since the last visible frame.
    nonvisible_samples: usize,
    // Retained compressed sections and caches for repeated rendering / state rebuilds.
    replay: Option<Box<ReplayCache>>,
}

impl FrameInfo {
    pub fn new() -> Self {
        Self {
            frame_header: None,
            toc_parser: None,
            frame: None,
            finalized_decoder_state: None,
            sections: VecDeque::new(),
            section_size: 0,
            ready_section_data: 0,
            section_state: SectionState::new(0, 0),
            ready_sections: vec![],
            ready_lf_groups: vec![],
            candidate_hf_sections: HashSet::new(),
            pixels_dirty: false,
            buffer_recycler: Arc::new(BufferRecycler::new()),
            frame_counters: (0, 0),
            keep_slots: [true; 8],
            nonvisible_samples: 0,
            replay: None,
        }
    }

    // This prevents allocating `FrameInfo` on the stack.
    #[inline(never)]
    fn with_buffer_recycler_boxed(buffer_recycler: Arc<BufferRecycler>) -> Box<Self> {
        Box::new(Self {
            buffer_recycler,
            ..Self::new()
        })
    }

    /// Prepares for a next frame preceded by `frame_counters`, keeping only the stored frames in
    /// `keep_slots`.
    pub fn reset(&mut self, frame_counters: (usize, usize), keep_slots: [bool; 8]) {
        self.clear();
        if keep_slots == [false; 8] {
            self.frame = None;
            self.finalized_decoder_state = None;
            self.pixels_dirty = false;
        }
        self.frame_counters = frame_counters;
        self.keep_slots = keep_slots;
        self.nonvisible_samples = 0;
        if let Some(replay) = &mut self.replay {
            replay.reset(keep_slots);
        }
    }

    fn clear(&mut self) {
        self.frame_header = None;
        self.toc_parser = None;
        self.section_size = 0;
        self.ready_section_data = 0;

        // Clear sections
        self.sections.clear();
        self.section_state = SectionState::new(0, 0);
        self.ready_sections.clear();
        self.ready_lf_groups.clear();
        self.candidate_hf_sections.clear();
    }

    pub fn current_frame_header(&self) -> Option<&FrameHeader> {
        self.frame_header
            .as_ref()
            .or(self.frame.as_ref().map(|x| x.header()))
    }

    pub(super) fn finish_frame(
        &mut self,
        is_rerender_target: bool,
        keep_state: bool,
    ) -> Result<()> {
        let cache = if is_rerender_target {
            self.frame.as_deref_mut().unwrap().take_cache()
        } else {
            Default::default()
        };
        if is_rerender_target {
            self.clear();
            let frame = self.frame.take().unwrap();
            if keep_state {
                self.finalized_decoder_state = Some(frame.finalize()?);
            }
        } else if keep_state {
            self.clear();
        } else {
            self.reset((0, 0), [false; 8]);
        }
        if (is_rerender_target || keep_state)
            && let Some(replay) = &mut self.replay
        {
            replay.finish(is_rerender_target, keep_state, cache);
        }
        Ok(())
    }

    pub(super) fn needs_decoder_state_rebuild(&self, downsampling_shift: u8) -> bool {
        let current_shift = self
            .finalized_decoder_state
            .as_ref()
            .map(|s| s.output_downsampling_shift)
            .or_else(|| self.frame.as_ref().map(|f| f.output_downsampling_shift()));
        current_shift.is_some_and(|shift| shift != downsampling_shift as u32)
    }

    pub(super) fn clear_replay_target(&mut self) {
        if let Some(replay) = &mut self.replay {
            replay.clear_target();
        }
    }

    pub(super) fn frame(&self) -> Option<&Frame> {
        self.frame.as_deref()
    }

    pub(super) fn remaining_sections(&self) -> usize {
        self.sections.len()
    }

    pub(super) fn ready_section_data(&self) -> usize {
        self.ready_section_data
    }

    #[cfg(test)]
    pub fn current_toc(&self) -> Option<&crate::headers::toc::Toc> {
        self.frame.as_ref().map(|x| x.toc())
    }

    #[inline(never)]
    pub fn parse_frame_header(
        &mut self,
        is_preview: bool,
        decode_options: &JxlDecoderOptions,
        file_header: &FileHeader,
        br: &mut BitReader,
        bits: &mut usize,
        level5_limits: bool,
    ) -> Result<()> {
        // For preview frames, use the preview dimensions instead of main image dimensions
        let nonserialized = if is_preview {
            file_header
                .preview_frame_header_nonserialized()
                .unwrap_or_else(|| file_header.frame_header_nonserialized())
        } else {
            file_header.frame_header_nonserialized()
        };

        let mut frame_header = FrameHeader::read_unconditional(&(), br, &nonserialized)?;
        frame_header.postprocess(&nonserialized);
        let is_visible = frame_header.is_visible();
        let effective_nonvisible_samples = if is_visible {
            0
        } else {
            self.nonvisible_samples
        };
        let total_samples = check_size_limit(
            decode_options.sample_limit,
            frame_header.size_upsampled(),
            frame_header.num_extra_channels as usize,
            effective_nonvisible_samples,
        )?;

        if level5_limits
            && frame_header.duration > 0
            && let Some(anim) = &file_header.image_metadata.animation
            && (frame_header.duration as u128) * (anim.tps_denominator as u128) * 120
                < (anim.tps_numerator as u128)
        {
            let fps = (anim.tps_numerator as u64)
                .div_ceil(((frame_header.duration as u64) * (anim.tps_denominator as u64)).max(1));
            return Err(Error::level_limit(
                level5_limits,
                "frame rate (fps)",
                fps,
                120,
            ));
        }

        self.nonvisible_samples = if is_visible { 0 } else { total_samples };
        self.frame_header = Some(frame_header);
        *bits = br.total_bits_read();
        Ok(())
    }

    #[inline(never)]
    pub fn parse_toc(&mut self, br: &mut BitReader, bits: &mut usize) -> Result<Toc> {
        if self.toc_parser.is_none() {
            let num_toc_entries = self.frame_header.as_ref().unwrap().num_toc_entries();
            self.toc_parser = Some(IncrementalTocReader::new(num_toc_entries as u32, br)?);
        }

        let toc_parser = self.toc_parser.as_mut().unwrap();
        *bits = br.total_bits_read();
        while !toc_parser.is_complete() {
            match toc_parser.read_step(br) {
                Ok(()) => *bits = br.total_bits_read(),
                Err(Error::OutOfBounds(c)) => {
                    return Err(Error::OutOfBounds(c));
                }
                Err(e) => return Err(e),
            }
        }
        br.jump_to_byte_boundary()?;
        *bits = br.total_bits_read();
        Ok(self.toc_parser.take().unwrap().finalize())
    }

    fn prepare_for_frame(&mut self, toc: &Toc) {
        self.section_size = toc.entries.iter().map(|x| *x as u64).sum();
        self.ready_section_data = 0;

        self.ready_sections.clear();
        self.ready_lf_groups.clear();
        self.candidate_hf_sections.clear();

        self.frame_counters = if self.frame_header.as_ref().unwrap().is_visible() {
            (self.frame_counters.0 + 1, 0)
        } else {
            (self.frame_counters.0, self.frame_counters.1 + 1)
        };
    }

    fn create_frame(&mut self, toc: Toc, ctx: &FrameDecodeContext<'_>) -> Result<&mut Frame> {
        self.prepare_for_frame(&toc);

        // If we have a previous frame, compute the decoder state from there.
        // Otherwise, compute a new decoder state.
        // We finalize the previous frame here to allow progressive rendering
        // to work properly if a flush is requested while we parse a frame
        // header.
        let mut decoder_state = self
            .frame
            .take()
            .map(|x| x.finalize())
            .transpose()?
            .or_else(|| self.finalized_decoder_state.take())
            .unwrap_or_else(|| {
                DecoderState::new(
                    ctx.file_header.clone(),
                    ctx.decode_options,
                    ctx.level5_limits,
                    ctx.downsampling_shift,
                    ctx.output_viewport,
                )
            });
        decoder_state.level5_limits = ctx.level5_limits;
        decoder_state.output_viewport = ctx.output_viewport;
        debug_assert_eq!(
            decoder_state.output_downsampling_shift,
            ctx.downsampling_shift as u32
        );
        decoder_state.keep_slots(std::mem::replace(&mut self.keep_slots, [true; 8]));
        let mut frame = Frame::from_header_and_toc(
            self.frame_header.take().unwrap(),
            toc,
            decoder_state,
            self.frame_counters,
            self.buffer_recycler.clone(),
        )?;

        let num_sections = frame.toc().entries.len();
        let mut ready_sections = Vec::new_with_capacity(num_sections)?;
        ready_sections.resize(num_sections, None);
        self.ready_sections = ready_sections;

        self.section_state =
            SectionState::new(frame.header().num_lf_groups(), frame.header().num_groups());
        frame.prepare_render_pipeline(ctx.pixel_format, ctx.output_profile)?;
        Ok(self.frame.insert(frame))
    }

    pub(super) fn make_frame(
        &mut self,
        cbuf: &mut SmallBuffer,
        toc: Toc,
        ctx: &FrameDecodeContext<'_>,
        process_mode: ProcessMode,
        record_for_replay: bool,
    ) -> Result<()> {
        if matches!(process_mode, ProcessMode::Skip(_)) {
            self.prepare_for_frame(&toc);
            let num = (cbuf.len() as u64).min(self.section_size) as usize;
            cbuf.consume(num);
            self.ready_section_data += num;
            return Ok(());
        }

        let frame_counters_before = self.frame_counters;
        let frame = self.create_frame(toc, ctx)?;
        if record_for_replay && process_mode == ProcessMode::Process {
            frame.init_cache();
        }

        let mut sections: Vec<_> = frame
            .toc()
            .entries
            .iter()
            .map(|x| SectionBuffer {
                len: *x as usize,
                data: vec![],
                section: Section::LfGlobal, // will be fixed later
            })
            .collect();

        let order = if frame.toc().permuted {
            frame.toc().permutation.0.clone()
        } else {
            (0..sections.len() as u32).collect()
        };

        if sections.len() > 1 {
            let base_sections = [Section::LfGlobal, Section::HfGlobal];
            let lf_sections = (0..frame.header().num_lf_groups()).map(|x| Section::Lf { group: x });
            let hf_sections = (0..frame.header().passes.num_passes).flat_map(|p| {
                (0..frame.header().num_groups()).map(move |g| Section::Hf {
                    group: g,
                    pass: p as usize,
                })
            });

            for section in base_sections
                .into_iter()
                .chain(lf_sections)
                .chain(hf_sections)
            {
                sections[order[frame.get_section_idx(section)] as usize].section = section;
            }
        }
        self.sections = sections.into_iter().collect();

        // Move data from the pre-section buffer into the sections.
        // Only allocate as much of each section as the pre-section buffer
        // can fill; the TOC-declared section length is untrusted and may
        // be much larger than the actual input.
        for buf in self.sections.iter_mut() {
            if cbuf.is_empty() {
                break;
            }
            let target = buf.len.min(cbuf.len());
            let mut data = Vec::new();
            data.try_reserve_exact(target)?;
            data.resize(target, 0);
            buf.data = data;
            let n = cbuf.take(&mut [IoSliceMut::new(&mut buf.data)]);
            self.ready_section_data += n;
        }

        if record_for_replay {
            self.replay
                .get_or_insert_with(Default::default)
                .begin(self.frame.as_deref().unwrap(), frame_counters_before);
        }
        self.dequeue_ready_sections();

        Ok(())
    }

    fn dequeue_ready_sections(&mut self) {
        // Dequeue ready sections.
        while self
            .sections
            .front()
            .is_some_and(|s| s.len <= self.ready_section_data)
        {
            let s = self.sections.pop_front().unwrap();
            self.ready_section_data -= s.len;
            self.section_size -= s.len as u64;
            let data = match &mut self.replay {
                Some(replay) => replay.record_section(s.section, s.data),
                None => Arc::new(s.data),
            };
            self.insert_ready_section(s.section, data);
        }
    }

    fn insert_ready_section(&mut self, section: Section, data: Arc<Vec<u8>>) {
        let frame = self.frame.as_ref().unwrap();
        self.ready_sections[frame.get_section_idx(section)] = Some(data);
        match section {
            Section::Lf { group } => self.ready_lf_groups.push(group),
            Section::Hf { group, .. } => {
                self.candidate_hf_sections.insert(group);
            }
            _ => {}
        }
    }

    pub fn skip_sections(
        &mut self,
        input: &mut CodestreamInput,
        buf: &mut SmallBuffer,
    ) -> Result<()> {
        let total_size = self.section_size;
        let need_skip =
            (total_size - self.ready_section_data as u64).min(usize::MAX as u64) as usize;
        let skipped = input.skip(need_skip)?;
        buf.mark_consumed(skipped as u64);
        self.ready_section_data += skipped;
        if (self.ready_section_data as u64) < total_size {
            Err(Error::OutOfBounds(
                (total_size - self.ready_section_data as u64).min(usize::MAX as u64) as usize,
            ))
        } else {
            self.sections.clear();
            Ok(())
        }
    }

    pub(super) fn fill_sections(
        &mut self,
        input: &mut CodestreamInput,
        buf: &mut SmallBuffer,
    ) -> Result<()> {
        // TODO(veluca): consider re-using `section_buffers` between different iterations.
        let mut total = 0;
        loop {
            let available_codestream = input.available_bytes();
            let mut available_codestream = match (available_codestream, total) {
                (Ok(a), _) => a.max(1),
                (Err(Error::OutOfBounds(_)), t) if t > 0 => return Ok(()),
                (Err(e), _) => return Err(e),
            };
            let mut readable_section_data = self.ready_section_data + available_codestream;
            // Ensure enough section buffer space is available for reading the
            // available data. Section lengths come from the untrusted TOC, so
            // grow buffers only as far as the data we can actually read; a
            // truncated stream must not trigger a huge upfront allocation.
            for buf in self.sections.iter_mut() {
                if buf.data.len() < buf.len && buf.data.len() < readable_section_data {
                    let target = buf.len.min(readable_section_data);
                    if target == buf.len {
                        buf.data.try_reserve_exact(target - buf.data.len())?;
                    } else {
                        buf.data.try_reserve(target - buf.data.len())?;
                    }
                    buf.data.resize(target, 0);
                }
                readable_section_data = readable_section_data.saturating_sub(buf.data.len());
                if readable_section_data == 0 {
                    break;
                }
            }
            // Prepare buffers to read into.
            let mut section_buffers = vec![];
            let mut ready = self.ready_section_data;
            for buf in self.sections.iter_mut() {
                if buf.data.is_empty() && buf.len != 0 {
                    break;
                }
                let len = buf.data.len();
                if len > ready {
                    let readable = (available_codestream + ready).min(len);
                    section_buffers.push(IoSliceMut::new(&mut buf.data[ready..readable]));
                    available_codestream = available_codestream.saturating_sub(readable - ready);
                    if available_codestream == 0 {
                        break;
                    }
                }
                ready = ready.saturating_sub(len);
            }
            let num = input.read(&mut section_buffers[..])?;
            if num == 0 {
                break;
            }
            self.ready_section_data += num;
            total += num;
            buf.mark_consumed(num as u64);
            self.dequeue_ready_sections();
        }
        Ok(())
    }

    // Returns whether we modified the pixels.
    #[allow(clippy::too_many_arguments)]
    fn process_single_section(
        frame: &mut Frame,
        buf: &[u8],
        is_complete: bool,
        output_buffers: &mut Option<&mut [JxlOutputBuffer<'_>]>,
        output_profile: &JxlColorProfile,
        pixel_format: &JxlPixelFormat,
        do_flush: bool,
        parallel_runner: &mut dyn JxlParallelRunner,
    ) -> Result<bool> {
        let mut br = frame.decoder_state.bit_reader(buf);
        frame.decode_lf_global(&mut br, !is_complete)?;
        {
            let lf_splitter = frame.lf_image.as_mut().map(LfImageSplitter::new);
            let hf_meta_splitter = frame.hf_meta.as_mut().map(HfMetaSplitter::new);
            Frame::decode_lf_group(
                &frame.header,
                &frame.decoder_state,
                frame.lf_global.as_ref().unwrap(),
                0,
                &mut br,
                lf_splitter.as_ref(),
                hf_meta_splitter.as_ref(),
            )?;
        }
        frame.post_decode_lf_group(0);
        frame.decode_hf_global(&mut br)?;
        frame.finalize_lf(parallel_runner)?;
        frame.decode_and_render_hf_groups(
            output_buffers,
            pixel_format,
            vec![(0, vec![(0, br)])],
            do_flush,
            output_profile,
            parallel_runner,
        )
    }

    /// Total remaining bytes needed to complete all queued sections of the current frame,
    /// or `None` if the value does not fit in `usize`.
    pub fn remaining_bytes_needed(&self) -> Option<usize> {
        self.section_size
            .checked_sub(self.ready_section_data as u64)
            .and_then(|n| usize::try_from(n).ok())
    }

    fn finish_partial_head_section<'a>(&mut self, mut raw: &'a [u8]) -> Result<&'a [u8]> {
        if self.ready_section_data > 0 {
            let head = self.sections.front_mut().unwrap();
            let head_rem = head.len - self.ready_section_data;
            head.data.truncate(self.ready_section_data);
            head.data.try_reserve_exact(head_rem)?;
            head.data.extend_from_slice(&raw[..head_rem]);
            raw = &raw[head_rem..];
            self.ready_section_data += head_rem;
            self.dequeue_ready_sections();
        }
        Ok(raw)
    }

    // Returns:
    // Ok(None) if the frame is complete
    // Ok(Some(len)) if we need `len` bytes to make progress
    // Err(_) if there was an error.
    #[inline(never)]
    pub(super) fn process_sections(
        &mut self,
        borrowed: Option<&[u8]>,
        mut output_buffers: Option<&mut [JxlOutputBuffer<'_>]>,
        output_profile: &JxlColorProfile,
        pixel_format: &JxlPixelFormat,
        parallel_runner: &mut dyn JxlParallelRunner,
    ) -> Result<Option<usize>> {
        let mut borrowed_sections: Vec<Option<&[u8]>> = Vec::new();
        if let Some(raw) = borrowed {
            let mut raw = self.finish_partial_head_section(raw)?;
            if !self.sections.is_empty() {
                let frame = self.frame.as_ref().unwrap();
                let num_sections = self.ready_sections.len();
                borrowed_sections = Vec::new_with_capacity(num_sections)?;
                borrowed_sections.resize(num_sections, None);
                for s in self.sections.drain(..) {
                    let (slice, rest) = raw.split_at(s.len);
                    raw = rest;
                    if let Some(replay) = &mut self.replay {
                        replay.record_borrowed_section(s.section, slice)?;
                    }
                    borrowed_sections[frame.get_section_idx(s.section)] = Some(slice);
                    if let Section::Lf { group } = s.section {
                        self.ready_lf_groups.push(group);
                    }
                }
                self.section_size = 0;
            }
            debug_assert!(raw.is_empty());
        }

        let data_for_next_section = self
            .sections
            .front()
            .map(|x| x.len - self.ready_section_data);

        fn get_section<'a>(
            owned: &'a [Option<Arc<Vec<u8>>>],
            borrowed: &[Option<&'a [u8]>],
            idx: usize,
        ) -> Option<&'a [u8]> {
            owned[idx]
                .as_deref()
                .map(Vec::as_slice)
                .or_else(|| borrowed.get(idx).copied().flatten())
        }

        let frame = self.frame.as_mut().unwrap();
        let frame_header = frame.header();
        let num_groups = frame_header.num_groups();
        let num_passes = frame_header.passes.num_passes as usize;
        if num_groups == 1 && num_passes == 1 {
            // Single-group special case.
            let Some(buf) = get_section(&self.ready_sections, &borrowed_sections, 0) else {
                return Ok(data_for_next_section);
            };
            assert!(self.sections.is_empty());
            self.pixels_dirty |= Self::process_single_section(
                frame,
                buf,
                true,
                &mut output_buffers,
                output_profile,
                pixel_format,
                false,
                parallel_runner,
            )?;
            self.ready_sections[0] = None;
            return Ok(None);
        }

        let lf_global_idx = frame.get_section_idx(Section::LfGlobal);
        if let Some(buf) = get_section(&self.ready_sections, &borrowed_sections, lf_global_idx) {
            frame.decode_lf_global(&mut frame.decoder_state.bit_reader(buf), false)?;
            self.ready_sections[lf_global_idx] = None;
            self.section_state.lf_global_done = true;
        }

        if !self.section_state.lf_global_done {
            return Ok(data_for_next_section);
        }

        let processed_lf = !self.ready_lf_groups.is_empty();
        if processed_lf {
            {
                let lf_splitter = frame.lf_image.as_mut().map(LfImageSplitter::new);
                let hf_meta_splitter = frame.hf_meta.as_mut().map(HfMetaSplitter::new);
                let header = &frame.header;
                let decoder_state = &frame.decoder_state;
                let lf_global = frame.lf_global.as_ref().unwrap();
                let ready_sections = &self.ready_sections;
                let ready_lf_groups = &self.ready_lf_groups;

                parallel_runner.run_ordered(
                    ready_lf_groups.len(),
                    None,
                    &|i: usize| -> Result<()> {
                        let group = ready_lf_groups[i];
                        // For multi-group frames, `Section::Lf { group }` is at index `1 + group`.
                        let data =
                            get_section(ready_sections, &borrowed_sections, 1 + group).unwrap();
                        Frame::decode_lf_group(
                            header,
                            decoder_state,
                            lf_global,
                            group,
                            &mut decoder_state.bit_reader(data),
                            lf_splitter.as_ref(),
                            hf_meta_splitter.as_ref(),
                        )?;
                        Ok(())
                    },
                )?;
            }
            for group in self.ready_lf_groups.drain(..) {
                let idx = frame.get_section_idx(Section::Lf { group });
                debug_assert_eq!(idx, 1 + group);
                self.ready_sections[idx] = None;
                frame.post_decode_lf_group(group);
                self.section_state.remaining_lf -= 1;
            }
        }
        if self.section_state.remaining_lf != 0 {
            return Ok(data_for_next_section);
        }

        // The LF preview needs only the LF groups, so don't wait for HfGlobal.
        if processed_lf {
            frame.finalize_lf(parallel_runner)?;
        }

        let hf_global_idx = frame.get_section_idx(Section::HfGlobal);
        if let Some(buf) = get_section(&self.ready_sections, &borrowed_sections, hf_global_idx) {
            frame.decode_hf_global(&mut frame.decoder_state.bit_reader(buf))?;
            self.ready_sections[hf_global_idx] = None;
            self.section_state.hf_global_done = true;
        }

        if !self.section_state.hf_global_done {
            return Ok(data_for_next_section);
        }

        let mut group_readers = vec![];
        let mut processed_owned = vec![];
        {
            let ready_sections = &self.ready_sections;
            let mut check_group = |g: usize| {
                let mut sections = vec![];
                loop {
                    let pass = self.section_state.completed_passes[g] as usize;
                    if pass >= num_passes {
                        break;
                    }
                    let idx = frame.get_section_idx(Section::Hf { group: g, pass });
                    let Some(data) = get_section(ready_sections, &borrowed_sections, idx) else {
                        break;
                    };
                    if ready_sections[idx].is_some() {
                        processed_owned.push(idx);
                    }
                    self.section_state.completed_passes[g] += 1;
                    sections.push((pass, frame.decoder_state.bit_reader(data)));
                }
                if !sections.is_empty() {
                    group_readers.push((g, sections));
                }
            };

            if !borrowed_sections.is_empty() {
                for g in 0..num_groups {
                    check_group(g);
                }
                self.candidate_hf_sections.clear();
            } else if self.candidate_hf_sections.len() * 4 < num_groups {
                for g in self.candidate_hf_sections.drain() {
                    check_group(g);
                }
                // Processing sections in order is more efficient because it lets us flush
                // the pipeline faster.
                group_readers.sort_unstable_by_key(|x| x.0);
            } else {
                for g in 0..num_groups {
                    if self.candidate_hf_sections.contains(&g) {
                        check_group(g);
                    }
                }
                self.candidate_hf_sections.clear();
            }
        }

        self.pixels_dirty |= frame.decode_and_render_hf_groups(
            &mut output_buffers,
            pixel_format,
            group_readers,
            false,
            output_profile,
            parallel_runner,
        )?;

        for idx in processed_owned {
            self.ready_sections[idx] = None;
        }

        Ok(data_for_next_section)
    }

    pub fn do_flush(
        &mut self,
        output_buffers: &mut [JxlOutputBuffer<'_>],
        output_profile: &JxlColorProfile,
        pixel_format: &JxlPixelFormat,
        parallel_runner: &mut dyn JxlParallelRunner,
    ) -> Result<()> {
        let Some(frame) = self.frame.as_mut() else {
            return Ok(());
        };
        validate_output_buffers(output_buffers, Some(pixel_format))?;
        let frame_header = frame.header();

        let has_partial_lf = self
            .sections
            .front()
            .is_some_and(|s| s.section == Section::LfGlobal)
            && 2 * self.ready_section_data > 3 * self.section_state.lf_global_flush_len
            && frame_header.encoding == Encoding::Modular
            && matches!(
                frame_header.frame_type,
                FrameType::RegularFrame | FrameType::LFFrame
            );

        if has_partial_lf {
            self.section_state.lf_global_flush_len = self.ready_section_data;
            let section = &self.sections[0].data[..self.ready_section_data];
            // These are partial renders, so we ignore any errors.
            if frame_header.num_groups() == 1 && frame_header.passes.num_passes == 1 {
                if let Ok(dirty) = Self::process_single_section(
                    frame,
                    section,
                    false,
                    &mut Some(output_buffers),
                    output_profile,
                    pixel_format,
                    true,
                    parallel_runner,
                ) {
                    self.pixels_dirty |= dirty;
                    return Ok(());
                }
            } else {
                let _ = frame.decode_lf_global(&mut frame.decoder_state.bit_reader(section), true);
            }
        }

        if frame.can_do_early_rendering() || self.section_state.remaining_lf == 0 {
            self.pixels_dirty |= frame.decode_and_render_hf_groups(
                &mut Some(output_buffers),
                pixel_format,
                vec![],
                true,
                output_profile,
                parallel_runner,
            )?;
        }
        Ok(())
    }
}

impl CodestreamParser {
    pub fn get_and_clear_pixels_dirty(&mut self) -> bool {
        let r = self.frame_info.pixels_dirty;
        self.frame_info.pixels_dirty = false;
        r
    }
}
