// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::api::codestream_parser::{CodestreamParser, check_size_limit};
use crate::api::{
    Endianness, JxlBasicInfo, JxlBitDepth, JxlColorEncoding, JxlColorProfile, JxlColorType,
    JxlDataFormat, JxlDecoderOptions, JxlExtraChannel, JxlPixelFormat, ToneMapping,
};
use crate::bit_reader::BitReader;
use crate::error::{Error, Result};
use crate::headers::color_encoding::ColorSpace;
use crate::headers::{FileHeader, JxlHeader, Orientation};
use crate::icc::IncrementalIccReader;
use crate::image::Rect;

pub struct ImageInfo {
    file_header: Option<FileHeader>,
    basic_info: Option<JxlBasicInfo>,
    embedded_color_profile: Option<JxlColorProfile>,
    icc_parser: Option<IncrementalIccReader>,
}

impl ImageInfo {
    pub fn new() -> Self {
        Self {
            file_header: None,
            basic_info: None,
            embedded_color_profile: None,
            icc_parser: None,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.file_header.is_some() && self.embedded_color_profile.is_some()
    }

    pub fn has_preview(&self) -> bool {
        self.file_header
            .as_ref()
            .unwrap()
            .image_metadata
            .preview
            .is_some()
    }

    pub fn file_header(&self) -> &FileHeader {
        self.file_header.as_ref().unwrap()
    }

    pub fn basic_info(&self) -> &JxlBasicInfo {
        self.basic_info.as_ref().unwrap()
    }

    pub fn embedded_color_profile(&self) -> &JxlColorProfile {
        self.embedded_color_profile.as_ref().unwrap()
    }

    fn is_gray(&self) -> bool {
        self.file_header().image_metadata.color_encoding.color_space == ColorSpace::Gray
    }

    fn xyb_encoded(&self) -> bool {
        self.file_header().image_metadata.xyb_encoded
    }

    #[inline(never)]
    pub fn parse_file_header(
        &mut self,
        decode_options: &JxlDecoderOptions,
        downsampling_shift: u8,
        br: &mut BitReader,
        bits: &mut usize,
        level5_limits: bool,
    ) -> Result<()> {
        let file_header = FileHeader::read(br)?;
        let num_ec = file_header.image_metadata.extra_channel_info.len();
        let max_num_ec = if level5_limits { 4 } else { 256 };
        if num_ec > max_num_ec {
            return Err(Error::level_limit(
                level5_limits,
                "extra channels",
                num_ec as u64,
                max_num_ec as u64,
            ));
        }

        let size = file_header.codestream_image_size();
        check_size_limit(
            decode_options.sample_limit,
            size,
            file_header.image_metadata.extra_channel_info.len(),
            0,
        )?;
        if let Some(preview) = &file_header.image_metadata.preview {
            check_size_limit(
                decode_options.sample_limit,
                (preview.xsize() as usize, preview.ysize() as usize),
                file_header.image_metadata.extra_channel_info.len(),
                0,
            )?;
        }
        let data = &file_header.image_metadata;
        let mut basic_info = JxlBasicInfo {
            // Will be set by `update_size` below
            size,
            bit_depth: if data.bit_depth.floating_point_sample() {
                JxlBitDepth::Float {
                    bits_per_sample: data.bit_depth.bits_per_sample(),
                    exponent_bits_per_sample: data.bit_depth.exponent_bits_per_sample(),
                }
            } else {
                JxlBitDepth::Int {
                    bits_per_sample: data.bit_depth.bits_per_sample(),
                }
            },
            orientation: if decode_options.adjust_orientation {
                Orientation::Identity
            } else {
                data.orientation
            },
            extra_channels: data
                .extra_channel_info
                .iter()
                .map(|info| JxlExtraChannel {
                    ec_type: info.ec_type,
                    alpha_associated: info.alpha_associated(),
                })
                .collect(),
            animation: data
                .animation
                .as_ref()
                .map(|anim| crate::api::JxlAnimation {
                    tps_numerator: anim.tps_numerator,
                    tps_denominator: anim.tps_denominator,
                    num_loops: anim.num_loops,
                    have_timecodes: anim.have_timecodes,
                }),
            uses_original_profile: !data.xyb_encoded,
            tone_mapping: ToneMapping {
                intensity_target: data.tone_mapping.intensity_target,
                min_nits: data.tone_mapping.min_nits,
                relative_to_max_display: data.tone_mapping.relative_to_max_display,
                linear_below: data.tone_mapping.linear_below,
            },
            preview_size: data
                .preview
                .as_ref()
                .map(|p| (p.xsize() as usize, p.ysize() as usize)),
        };
        basic_info.update_size(
            &file_header,
            decode_options.adjust_orientation,
            downsampling_shift,
            Rect {
                origin: (0, 0),
                size,
            },
        );
        self.basic_info = Some(basic_info);
        self.file_header = Some(file_header);
        *bits = br.total_bits_read();
        Ok(())
    }

    #[inline(never)]
    pub fn parse_color_encoding(
        &mut self,
        br: &mut BitReader,
        bits: &mut usize,
        level5_limits: bool,
    ) -> Result<()> {
        // Parse (or extract from file header) the ICC profile.
        let embedded_color_profile = if self.file_header().image_metadata.color_encoding.want_icc {
            if self.icc_parser.is_none() {
                self.icc_parser = Some(IncrementalIccReader::new(br, level5_limits)?);
            }
            let icc_parser = self.icc_parser.as_mut().unwrap();
            *bits = br.total_bits_read();
            for _ in 0..icc_parser.remaining() {
                match icc_parser.read_one(br) {
                    Ok(()) => *bits = br.total_bits_read(),
                    Err(Error::OutOfBounds(c)) => {
                        // Estimate >= one bit per remaining character to read.
                        return Err(Error::OutOfBounds(c + icc_parser.remaining() / 8));
                    }
                    Err(e) => return Err(e),
                }
            }
            let icc_result = self.icc_parser.take().unwrap().finalize(br);
            JxlColorProfile::Icc(icc_result?)
        } else {
            JxlColorProfile::Simple(JxlColorEncoding::from_internal(
                &self.file_header().image_metadata.color_encoding,
            )?)
        };
        self.embedded_color_profile = Some(embedded_color_profile);
        br.jump_to_byte_boundary()?;
        *bits = br.total_bits_read();
        Ok(())
    }
}

impl CodestreamParser {
    pub(in crate::api) fn update_size(&mut self, options: &JxlDecoderOptions) {
        let Some(file_header) = &self.image_info.file_header else {
            return;
        };
        let Some(basic_info) = &mut self.image_info.basic_info else {
            return;
        };
        basic_info.update_size(
            file_header,
            options.adjust_orientation,
            self.downsampling_shift,
            self.crop_region,
        );
    }

    pub fn update_default_output_options(&mut self) {
        assert!(self.image_info.is_complete());

        // Only set default pixel_format if not already configured
        if self.pixel_format.is_none() {
            self.pixel_format = Some(JxlPixelFormat {
                color_type: if self.image_info.is_gray() {
                    JxlColorType::Grayscale
                } else {
                    JxlColorType::Rgb
                },
                color_data_format: Some(JxlDataFormat::F32 {
                    endianness: Endianness::native(),
                }),
                extra_channel_format: vec![
                    Some(JxlDataFormat::F32 {
                        endianness: Endianness::native()
                    });
                    self.image_info
                        .file_header()
                        .image_metadata
                        .extra_channel_info
                        .len()
                ],
            });
        }

        let embedded_color_profile = self.image_info.embedded_color_profile.as_ref().unwrap();
        let pixel_format = self.pixel_format.as_ref().unwrap();

        // Determine default output color profile following libjxl logic:
        // - For XYB: use embedded if can_output_to(), else:
        //   - if float samples are requested: linear sRGB,
        //   - else: sRGB
        // - For non-XYB: use embedded color profile
        let output_color_profile = if self.image_info.xyb_encoded() {
            // Use embedded if we can output to it, otherwise fall back to sRGB
            let base_encoding = if embedded_color_profile.can_output_to() {
                match &embedded_color_profile {
                    JxlColorProfile::Simple(enc) => enc.clone(),
                    JxlColorProfile::Icc(_) => {
                        unreachable!("can_output_to returns false for ICC")
                    }
                }
            } else {
                let data_format = pixel_format
                    .color_data_format
                    .unwrap_or(JxlDataFormat::U8 { bit_depth: 8 });
                let is_float = matches!(
                    data_format,
                    JxlDataFormat::F32 { .. }
                        | JxlDataFormat::F16 { .. }
                        | JxlDataFormat::Custom { .. }
                );
                if is_float {
                    JxlColorEncoding::linear_srgb(self.image_info.is_gray())
                } else {
                    JxlColorEncoding::srgb(self.image_info.is_gray())
                }
            };

            JxlColorProfile::Simple(base_encoding)
        } else {
            embedded_color_profile.clone()
        };
        self.output_color_profile = Some(output_color_profile);
    }
}
