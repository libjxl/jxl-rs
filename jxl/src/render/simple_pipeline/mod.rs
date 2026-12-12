// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use super::internal::{RenderPipelineShared, Stage};
use super::{RenderPipeline, RenderPipelineInOutStage, RenderPipelineInPlaceStage};
use crate::api::JxlOutputBuffer;
use crate::error::Result;
use crate::image::{Image, ImageDataType, Rect};
use crate::render::buffer_splitter::BufferSplitter;
use crate::render::internal::ChannelInfo;
use crate::util::ShiftRightCeil;
use crate::util::sync::Mutex;
use crate::util::sync::atomic::Ordering;
use crate::util::tracing_wrappers::*;

mod downsample;
mod extend;
mod run_stage;
mod save;

/// A RenderPipeline that waits for all input to be ready before doing any rendering, and
/// prioritizes simplicity over memory usage and computational efficiency.
/// Eventually meant to be used only for verification purposes.
pub struct SimpleRenderPipeline {
    shared: RenderPipelineShared<Image<f64>>,
    input_buffers: Mutex<Vec<Image<f64>>>,
}

impl SimpleRenderPipeline {
    #[instrument(skip_all, err)]
    fn do_render(&self, buffer_splitter: &BufferSplitter) -> Result<()> {
        let ready = self
            .shared
            .group_chan_complete
            .iter()
            .flat_map(|x| x.iter())
            .all(|x| x.load(Ordering::Relaxed));
        if !ready {
            debug!("not yet ready");
            return Ok(());
        }
        debug!("ready to render");

        // We explicitly lock the mutex until the end of the function call to
        // avoid concurrent calls to BufferSplitter.
        let buffers = self.input_buffers.lock().unwrap();
        let mut current_buffers = clone_images(&buffers)?;

        let mut current_size = self.shared.input_size;

        for (i, stage) in self.shared.stages.iter().enumerate() {
            debug!("running stage {i}: {stage}");
            let mut output_buffers = clone_images(&current_buffers)?;
            if stage.shift() != (0, 0) || matches!(stage, Stage::Extend(_)) {
                // Extend's size is already in downsampled resolution.
                current_size = stage.new_size(current_size);
                for (c, info) in self.shared.channel_info[i + 1].iter().enumerate() {
                    if stage.uses_channel(c) {
                        let (dx, dy) = if matches!(stage, Stage::Extend(_)) {
                            (0, 0)
                        } else {
                            info.downsample
                        };
                        let xsize = current_size.0.shrc(dx);
                        let ysize = current_size.1.shrc(dy);
                        debug!("reallocating channel {c} to new size {xsize}x{ysize}");
                        output_buffers[c] = Image::new((xsize, ysize))?;
                    }
                }
            }
            match stage {
                Stage::InOut(stage) => {
                    let input_buf: Vec<_> = current_buffers
                        .iter()
                        .enumerate()
                        .filter(|x| stage.uses_channel(x.0))
                        .map(|x| x.1)
                        .collect();
                    let mut output_buf = vec![];
                    for (c, buf) in output_buffers.iter_mut().enumerate() {
                        if stage.uses_channel(c) {
                            let mut tmp = Image::new((0, 0)).unwrap();
                            std::mem::swap(&mut tmp, buf);
                            output_buf.push(tmp);
                        }
                    }
                    let mut state = stage.init_local_state()?;
                    stage.run_stage_on(
                        self.shared.chunk_size,
                        &input_buf,
                        &mut output_buf,
                        state.as_deref_mut(),
                    );
                    let repl_iter = (0..self.shared.num_channels())
                        .filter(|c| stage.uses_channel(*c))
                        .zip(output_buf);
                    for (c, chan) in repl_iter {
                        output_buffers[c] = chan;
                    }
                }
                Stage::Downsample(stage) => {
                    stage.run_simple(&current_buffers, &mut output_buffers)?;
                }
                Stage::InPlace(stage) => {
                    let mut output_buf: Vec<_> = output_buffers
                        .iter_mut()
                        .enumerate()
                        .filter(|x| stage.uses_channel(x.0))
                        .map(|x| x.1)
                        .collect();
                    let mut state = stage.init_local_state()?;
                    stage.run_stage_on(
                        self.shared.chunk_size,
                        &mut output_buf,
                        state.as_deref_mut(),
                    );
                }
                Stage::Extend(e) => {
                    e.extend_simple(
                        self.shared.chunk_size,
                        &current_buffers[..e.num_channels],
                        &mut output_buffers[..e.num_channels],
                    );
                }
                Stage::Save(stage) => {
                    let canvas = stage.output_viewport.unwrap_or_else(|| Rect {
                        origin: (0, 0),
                        size: output_buffers[stage.channels[0]].size(),
                    });
                    stage.save_simple(
                        &output_buffers,
                        &mut buffer_splitter.get_full_buffers(),
                        canvas,
                    )?;
                }
            }
            current_buffers = output_buffers;
        }

        Ok(())
    }
}

fn clone_images<T: ImageDataType>(images: &[Image<T>]) -> Result<Vec<Image<T>>> {
    Ok(images
        .iter()
        .map(|x| x.try_clone())
        .collect::<std::result::Result<Vec<_>, _>>()?)
}

impl RenderPipeline for SimpleRenderPipeline {
    type Buffer = Image<f64>;

    fn new_from_shared(shared: RenderPipelineShared<Self::Buffer>) -> Result<Self> {
        let input_buffers = shared.channel_info[0]
            .iter()
            .map(|x| {
                let xsize = shared.input_size.0.shrc(x.downsample.0);
                let ysize = shared.input_size.1.shrc(x.downsample.1);
                Image::new((xsize, ysize))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(Self {
            shared,
            input_buffers: Mutex::new(input_buffers),
        })
    }

    fn input_downsample(&self, channel: usize) -> (u8, u8) {
        self.shared.channel_info[0][channel].downsample
    }

    fn set_buffer_for_group<T: ImageDataType>(
        &self,
        channel: usize,
        group_id: usize,
        complete: bool,
        buf: Image<T>,
        buffer_splitter: &BufferSplitter,
    ) -> Result<()> {
        debug!(
            "filling data for group {}, channel {}, using type {:?}",
            group_id,
            channel,
            T::DATA_TYPE_ID,
        );
        if self.shared.channel_is_used[channel] {
            let (gx, gy) = self.shared.group_offset(group_id);
            let (gw, gh) = self.shared.group_size(group_id);
            let ChannelInfo {
                ty,
                downsample: (dx, dy),
            } = self.shared.channel_info[0][channel];
            assert_eq!(ty, T::DATA_TYPE_ID);
            let gx = gx >> dx;
            let gy = gy >> dy;
            let gw = gw.shrc(dx);
            let gh = gh.shrc(dy);

            let mut buffers = self.input_buffers.lock().unwrap();
            let (sx, sy) = buffers[channel].size();
            let sx = sx.min(gx + gw);
            let sy = sy.min(gy + gh);
            for y in gy..sy {
                let row_in = buf.row(y - gy);
                let row_out = buffers[channel].row_mut(y);
                for x in gx..sx {
                    row_out[x] = row_in[x - gx].to_f64();
                }
            }
            self.shared.group_chan_complete[group_id][channel].store(complete, Ordering::Relaxed);
        }

        self.do_render(buffer_splitter)
    }

    fn check_buffer_sizes(&self, _buffers: &mut [Option<JxlOutputBuffer>]) -> Result<()> {
        // This will be checked during rendering.
        Ok(())
    }

    fn render_outside_frame(&mut self, _buffer_splitter: &BufferSplitter) -> Result<()> {
        // Nothing to do in the simple pipeline.
        Ok(())
    }

    fn mark_group_to_rerender(&mut self, _g: usize) {}

    fn box_inout_stage<S: RenderPipelineInOutStage>(
        stage: S,
    ) -> Box<dyn super::RunInOutStage<Self::Buffer>> {
        Box::new(stage)
    }

    fn box_inplace_stage<S: RenderPipelineInPlaceStage>(
        stage: S,
    ) -> Box<dyn super::RunInPlaceStage<Self::Buffer>> {
        Box::new(stage)
    }

    fn used_channel_mask(&self) -> &[bool] {
        &self.shared.channel_is_used
    }
}
