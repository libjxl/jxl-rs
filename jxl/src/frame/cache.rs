// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use super::modular::ModularChannelCache;
use super::{Frame, GroupCoefficients};
use crate::headers::frame_header::{Encoding, FrameHeader};
use crate::util::sync::{Arc, Mutex};

/// Per-group cache of decoded VarDCT coefficients, populated once all passes of a group complete.
pub(super) type VarDctCoeffCache = Vec<Mutex<Option<GroupCoefficients>>>;

#[derive(Clone, Default)]
pub(crate) struct FrameCache {
    coeff_cache: Option<Arc<VarDctCoeffCache>>,
    channel_cache: Option<Arc<ModularChannelCache>>,
}

impl std::fmt::Debug for FrameCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameCache")
            .field("coeff_cache", &self.coeff_cache.as_ref().map(|_| ()))
            .field("channel_cache", &self.channel_cache.as_ref().map(|_| ()))
            .finish()
    }
}

impl FrameCache {
    fn new(header: &FrameHeader) -> Self {
        Self {
            channel_cache: (header.encoding == Encoding::Modular || header.num_extra_channels > 0)
                .then(Arc::default),
            coeff_cache: (header.encoding == Encoding::VarDCT).then(|| {
                Arc::new(
                    (0..header.num_groups())
                        .map(|_| Default::default())
                        .collect(),
                )
            }),
        }
    }

    pub(super) fn vardct_coeff_cache(&self) -> Option<&VarDctCoeffCache> {
        self.coeff_cache.as_deref()
    }

    pub(super) fn modular_channel_cache(&self) -> Option<&ModularChannelCache> {
        self.channel_cache.as_deref()
    }
}

impl Frame {
    pub(crate) fn init_cache(&mut self) {
        self.cache = FrameCache::new(&self.header);
    }

    pub(crate) fn take_cache(&mut self) -> FrameCache {
        std::mem::take(&mut self.cache)
    }

    pub(crate) fn set_cache(&mut self, cache: FrameCache) {
        self.cache = cache;
    }
}
