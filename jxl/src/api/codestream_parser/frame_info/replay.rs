// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::collections::{BTreeMap, BTreeSet};

use super::FrameInfo;
use crate::api::codestream_parser::FrameDecodeContext;
use crate::api::{JxlOutputBuffer, JxlParallelRunner};
use crate::error::{Error, Result};
use crate::frame::{Frame, FrameCache, Section};
use crate::headers::frame_header::FrameHeader;
use crate::headers::toc::Toc;
use crate::image::BufferRecycler;
use crate::util::sync::Arc;

struct RecordedFrame {
    cache: FrameCache,
    header: FrameHeader,
    toc: Toc,
    frame_counters_before: (usize, usize),
    dependencies: Vec<usize>,
    sections: Vec<(Section, Arc<Vec<u8>>)>,
    ref_count: usize,
}

#[derive(Default)]
pub(super) struct ReplayCache {
    frames: BTreeMap<usize, Box<RecordedFrame>>,
    next_id: usize,
    slots: [Option<usize>; 8],
    in_progress_frame: Option<Box<RecordedFrame>>,
    rerender_target: Option<usize>,
}

impl ReplayCache {
    fn reachable(&self, roots: impl IntoIterator<Item = usize>) -> BTreeSet<usize> {
        let mut stack: Vec<_> = roots.into_iter().collect();
        let mut live = BTreeSet::new();
        while let Some(id) = stack.pop() {
            if live.insert(id) {
                stack.extend(&self.frames[&id].dependencies);
            }
        }
        live
    }

    fn last_uses(&self, ids: &BTreeSet<usize>) -> BTreeMap<usize, usize> {
        let mut last_use = BTreeMap::new();
        for &id in ids {
            for &dep in &self.frames[&id].dependencies {
                last_use.insert(dep, id);
            }
        }
        last_use
    }

    fn increase_ref(&mut self, id: usize) {
        self.frames.get_mut(&id).unwrap().ref_count += 1;
    }

    fn decrease_ref(&mut self, id: usize) {
        let mut stack = vec![id];
        while let Some(id) = stack.pop() {
            let frame = self.frames.get_mut(&id).unwrap();
            frame.ref_count -= 1;
            if frame.ref_count == 0 {
                let removed = self.frames.remove(&id).unwrap();
                stack.extend(removed.dependencies);
            }
        }
    }

    pub(super) fn clear_target(&mut self) {
        let Some(id) = self.rerender_target.take() else {
            return;
        };

        // Clear uncompressed data when the frame becomes reference-only.
        let frame = self.frames.get_mut(&id).unwrap();
        frame.cache = FrameCache::default();
        self.decrease_ref(id);
    }

    pub(super) fn begin(&mut self, frame: &Frame, frame_counters_before: (usize, usize)) {
        let dependencies = frame
            .header()
            .used_slots()
            .into_iter()
            .zip(self.slots)
            .filter_map(|(used, id)| if used { id } else { None })
            .collect();
        self.in_progress_frame = Some(Box::new(RecordedFrame {
            cache: FrameCache::default(),
            header: frame.header().clone(),
            toc: frame.toc().clone(),
            frame_counters_before,
            dependencies,
            sections: vec![],
            ref_count: 0,
        }));
    }

    pub(super) fn finish(&mut self, is_rerender_target: bool, keep_slots: bool, cache: FrameCache) {
        let Some(mut frame) = self.in_progress_frame.take() else {
            return;
        };
        let stored_slot = keep_slots.then(|| frame.header.stored_slot()).flatten();
        let initial_refs = usize::from(is_rerender_target) + usize::from(stored_slot.is_some());

        // Retain dependencies and insert the new frame before releasing replaced roots,
        // in case this frame both depends on and overwrites the same slot.
        let id = if initial_refs > 0 {
            let id = self.next_id;
            self.next_id += 1;
            for &dep in &frame.dependencies {
                self.increase_ref(dep);
            }
            frame.cache = cache;
            frame.ref_count = initial_refs;
            self.frames.insert(id, frame);
            Some(id)
        } else {
            None
        };

        if keep_slots {
            if let Some(slot) = stored_slot
                && let Some(old_id) = self.slots[slot].replace(id.unwrap())
            {
                self.decrease_ref(old_id);
            }
        } else {
            for old_id in std::mem::take(&mut self.slots).into_iter().flatten() {
                self.decrease_ref(old_id);
            }
        }

        self.clear_target();
        self.rerender_target = is_rerender_target.then(|| id.unwrap());
    }

    pub(super) fn reset(&mut self, keep: [bool; 8]) {
        self.in_progress_frame = None;
        self.clear_target();
        for (idx, keep) in keep.into_iter().enumerate() {
            if !keep && let Some(old_id) = self.slots[idx].take() {
                self.decrease_ref(old_id);
            }
        }
    }

    pub(super) fn record_section(&mut self, section: Section, data: Vec<u8>) -> Arc<Vec<u8>> {
        let data = Arc::new(data);
        if let Some(frame) = &mut self.in_progress_frame {
            frame.sections.push((section, data.clone()));
        }
        data
    }

    pub(super) fn record_borrowed_section(&mut self, section: Section, data: &[u8]) -> Result<()> {
        if let Some(frame) = &mut self.in_progress_frame {
            let mut owned = Vec::new();
            owned.try_reserve_exact(data.len())?;
            owned.extend_from_slice(data);
            frame.sections.push((section, Arc::new(owned)));
        }
        Ok(())
    }
}

struct FrameReplayer<'a> {
    replay: &'a ReplayCache,
    frame_info: Box<FrameInfo>,
    slots: [Option<usize>; 8],
    ctx: &'a FrameDecodeContext<'a>,
}

impl<'a> FrameReplayer<'a> {
    fn new(
        replay: &'a ReplayCache,
        buffer_recycler: Arc<BufferRecycler>,
        ctx: &'a FrameDecodeContext<'a>,
    ) -> Self {
        Self {
            replay,
            frame_info: FrameInfo::with_buffer_recycler_boxed(buffer_recycler),
            slots: [None; 8],
            ctx,
        }
    }

    fn replay_frame(
        &mut self,
        id: usize,
        last_use: &BTreeMap<usize, usize>,
        buffers: Option<&mut [JxlOutputBuffer]>,
        runner: &mut dyn JxlParallelRunner,
    ) -> Result<()> {
        let recorded = &self.replay.frames[&id];
        let keep_slots = self.slots.map(|slot| {
            slot.is_some_and(|dep_id| last_use.get(&dep_id).is_some_and(|&last| last >= id))
        });

        // Frame counters need to be restored in order to seed noise correctly.
        self.frame_info.frame_header = Some(recorded.header.clone());
        self.frame_info.frame_counters = recorded.frame_counters_before;
        self.frame_info.keep_slots = keep_slots;
        let frame = self
            .frame_info
            .create_frame(recorded.toc.clone(), self.ctx)?;
        frame.set_cache(recorded.cache.clone());
        if let Some(slot) = recorded.header.stored_slot() {
            self.slots[slot] = Some(id);
        }
        for (section, data) in &recorded.sections {
            self.frame_info.insert_ready_section(*section, data.clone());
        }
        let need_more = self.frame_info.process_sections(
            None,
            buffers,
            self.ctx.output_profile,
            self.ctx.pixel_format,
            runner,
        )?;
        debug_assert!(need_more.is_none());
        Ok(())
    }
}

impl FrameInfo {
    #[cold]
    #[inline(never)]
    pub(in crate::api::codestream_parser) fn rebuild_decoder_state(
        &mut self,
        ctx: &FrameDecodeContext<'_>,
        runner: &mut dyn JxlParallelRunner,
    ) -> Result<()> {
        let Some(cache) = self.replay.as_deref() else {
            self.frame = None;
            self.finalized_decoder_state = None;
            return Ok(());
        };

        let replay_ids = cache.reachable(cache.slots.into_iter().flatten());
        if replay_ids.is_empty() {
            self.frame = None;
            self.finalized_decoder_state = None;
            return Ok(());
        }

        let mut last_use = cache.last_uses(&replay_ids);
        for id in cache.slots.into_iter().flatten() {
            last_use.insert(id, usize::MAX);
        }
        let keep_slots = cache.slots.map(|s| s.is_some());

        let mut replayer = FrameReplayer::new(cache, self.buffer_recycler.clone(), ctx);
        for id in replay_ids {
            replayer.replay_frame(id, &last_use, None, runner)?;
        }

        let mut decoder_state = replayer.frame_info.frame.take().unwrap().finalize()?;
        decoder_state.keep_slots(keep_slots);
        self.frame = None;
        self.finalized_decoder_state = Some(decoder_state);
        Ok(())
    }

    pub(in crate::api::codestream_parser) fn rerender_frame(
        &self,
        ctx: &FrameDecodeContext<'_>,
        buffers: &mut [JxlOutputBuffer],
        runner: &mut dyn JxlParallelRunner,
    ) -> Result<()> {
        let Some(cache) = self.replay.as_deref() else {
            return Err(Error::ApiUsageError(
                "no completed frame available for repeated decoding",
            ));
        };
        let Some(target_id) = cache.rerender_target else {
            return Err(Error::ApiUsageError(
                "no completed frame available for repeated decoding",
            ));
        };

        let mut replay_ids = cache.reachable([target_id]);
        let last_use = cache.last_uses(&replay_ids);
        let last = replay_ids.pop_last();
        debug_assert_eq!(last, Some(target_id));

        let mut replayer = FrameReplayer::new(cache, self.buffer_recycler.clone(), ctx);
        for id in replay_ids {
            replayer.replay_frame(id, &last_use, None, runner)?;
        }
        replayer.replay_frame(target_id, &last_use, Some(buffers), runner)
    }
}
