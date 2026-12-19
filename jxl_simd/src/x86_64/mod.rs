// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![allow(unsafe_code)]
#![allow(clippy::identity_op)]

#[cfg(feature = "avx")]
pub(super) mod avx;
#[cfg(feature = "avx512")]
pub(super) mod avx512;
#[cfg(feature = "sse42")]
pub(super) mod sse42;

#[cfg(any(feature = "sse42", feature = "avx", feature = "avx512"))]
pub(super) const TARGET_SCALAR: u8 = 1;
#[cfg(any(feature = "sse42", feature = "avx", feature = "avx512"))]
pub(super) const TARGET_SSE42: u8 = 2;
#[cfg(any(feature = "sse42", feature = "avx", feature = "avx512"))]
pub(super) const TARGET_AVX: u8 = 3;
#[cfg(any(feature = "sse42", feature = "avx", feature = "avx512"))]
pub(super) const TARGET_AVX512: u8 = 4;

#[cfg(any(feature = "sse42", feature = "avx", feature = "avx512"))]
static CHOSEN_TARGET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(any(feature = "sse42", feature = "avx", feature = "avx512"))]
#[cold]
#[inline(never)]
fn init_chosen_target() -> u8 {
    use crate::SimdDescriptor;
    let target = {
        #[cfg(feature = "avx512")]
        if crate::Avx512Descriptor::new().is_some() {
            TARGET_AVX512
        } else if crate::AvxDescriptor::new().is_some() {
            TARGET_AVX
        } else if crate::Sse42Descriptor::new().is_some() {
            TARGET_SSE42
        } else {
            TARGET_SCALAR
        }
        #[cfg(all(feature = "avx", not(feature = "avx512")))]
        if crate::AvxDescriptor::new().is_some() {
            TARGET_AVX
        } else if crate::Sse42Descriptor::new().is_some() {
            TARGET_SSE42
        } else {
            TARGET_SCALAR
        }
        #[cfg(all(feature = "sse42", not(feature = "avx"), not(feature = "avx512")))]
        if crate::Sse42Descriptor::new().is_some() {
            TARGET_SSE42
        } else {
            TARGET_SCALAR
        }
    };
    CHOSEN_TARGET.store(target, std::sync::atomic::Ordering::Relaxed);
    target
}

/// Returns the cached highest supported x86_64 SIMD target tag.
#[cfg(any(feature = "sse42", feature = "avx", feature = "avx512"))]
#[inline(always)]
pub fn chosen_target() -> u8 {
    #[cfg(feature = "avx512")]
    if cfg!(all(target_feature = "avx512f", target_feature = "avx512bw")) {
        return TARGET_AVX512;
    }
    #[cfg(all(feature = "avx", not(feature = "avx512")))]
    if cfg!(all(
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "f16c"
    )) {
        return TARGET_AVX;
    }
    #[cfg(all(feature = "sse42", not(feature = "avx"), not(feature = "avx512")))]
    if cfg!(target_feature = "sse4.2") {
        return TARGET_SSE42;
    }
    let t = CHOSEN_TARGET.load(std::sync::atomic::Ordering::Relaxed);
    if t != 0 { t } else { init_chosen_target() }
}

#[macro_export]
macro_rules! simd_function {
    (
        $dname:ident,
        $descr:ident: $descr_ty:ident,
        $(#[$($attr:meta)*])*
        $pub:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty )? $body: block
    ) => {
        #[inline(always)]
        $(#[$($attr)*])*
        $pub fn $name<$descr_ty: $crate::SimdDescriptor>($descr: $descr_ty, $($arg: $ty),*) $(-> $ret)? $body
        #[allow(unsafe_code)]
        $(#[$($attr)*])*
        $pub fn $dname($($arg: $ty),*) $(-> $ret)? {
            #[allow(unused)]
            use $crate::SimdDescriptor;
            $crate::simd_dispatch_x86_64!($name($($arg: $ty),*) $(-> $ret)?; ($($arg),*))
        }
    };
}

#[cfg(feature = "avx512")]
#[doc(hidden)]
#[macro_export]
macro_rules! simd_dispatch_x86_64 {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty )?; ($($val:expr),* $(,)?)) => {
        match $crate::__x86_64_chosen_target() {
            4 => {
                // SAFETY: chosen_target() verified Avx512Descriptor::new().is_some().
                let d = unsafe { $crate::Avx512Descriptor::new_unchecked() };
                if cfg!(all(target_feature = "avx512f", target_feature = "avx512bw")) {
                    $name(d, $($val),*)
                } else {
                    #[target_feature(enable = "avx512f,avx512bw")]
                    fn avx512(d: $crate::Avx512Descriptor, $($arg: $ty),*) $(-> $ret)? {
                        $name(d, $($val),*)
                    }
                    // SAFETY: chosen_target() verified avx512f and avx512bw.
                    unsafe { avx512(d, $($arg),*) }
                }
            }
            3 => {
                // SAFETY: chosen_target() verified AvxDescriptor::new().is_some().
                let d = unsafe { $crate::AvxDescriptor::new_unchecked() };
                if cfg!(all(target_feature = "avx2", target_feature = "fma", target_feature = "f16c")) {
                    $name(d, $($val),*)
                } else {
                    #[target_feature(enable = "avx2,fma,f16c")]
                    fn avx(d: $crate::AvxDescriptor, $($arg: $ty),*) $(-> $ret)? {
                        $name(d, $($val),*)
                    }
                    // SAFETY: chosen_target() verified avx2, fma and f16c.
                    unsafe { avx(d, $($arg),*) }
                }
            }
            2 => {
                // SAFETY: chosen_target() verified Sse42Descriptor::new().is_some().
                let d = unsafe { $crate::Sse42Descriptor::new_unchecked() };
                if cfg!(target_feature = "sse4.2") {
                    $name(d, $($val),*)
                } else {
                    #[target_feature(enable = "sse4.2")]
                    fn sse42(d: $crate::Sse42Descriptor, $($arg: $ty),*) $(-> $ret)? {
                        $name(d, $($val),*)
                    }
                    // SAFETY: chosen_target() verified sse4.2.
                    unsafe { sse42(d, $($arg),*) }
                }
            }
            _ => $name($crate::ScalarDescriptor::new().unwrap(), $($val),*),
        }
    };
}

#[cfg(all(feature = "avx", not(feature = "avx512")))]
#[doc(hidden)]
#[macro_export]
macro_rules! simd_dispatch_x86_64 {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty )?; ($($val:expr),* $(,)?)) => {
        match $crate::__x86_64_chosen_target() {
            3 => {
                // SAFETY: chosen_target() verified AvxDescriptor::new().is_some().
                let d = unsafe { $crate::AvxDescriptor::new_unchecked() };
                if cfg!(all(target_feature = "avx2", target_feature = "fma", target_feature = "f16c")) {
                    $name(d, $($val),*)
                } else {
                    #[target_feature(enable = "avx2,fma,f16c")]
                    fn avx(d: $crate::AvxDescriptor, $($arg: $ty),*) $(-> $ret)? {
                        $name(d, $($val),*)
                    }
                    // SAFETY: chosen_target() verified avx2, fma and f16c.
                    unsafe { avx(d, $($arg),*) }
                }
            }
            2 => {
                // SAFETY: chosen_target() verified Sse42Descriptor::new().is_some().
                let d = unsafe { $crate::Sse42Descriptor::new_unchecked() };
                if cfg!(target_feature = "sse4.2") {
                    $name(d, $($val),*)
                } else {
                    #[target_feature(enable = "sse4.2")]
                    fn sse42(d: $crate::Sse42Descriptor, $($arg: $ty),*) $(-> $ret)? {
                        $name(d, $($val),*)
                    }
                    // SAFETY: chosen_target() verified sse4.2.
                    unsafe { sse42(d, $($arg),*) }
                }
            }
            _ => $name($crate::ScalarDescriptor::new().unwrap(), $($val),*),
        }
    };
}

#[cfg(all(feature = "sse42", not(feature = "avx"), not(feature = "avx512")))]
#[doc(hidden)]
#[macro_export]
macro_rules! simd_dispatch_x86_64 {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty )?; ($($val:expr),* $(,)?)) => {
        match $crate::__x86_64_chosen_target() {
            2 => {
                // SAFETY: chosen_target() verified Sse42Descriptor::new().is_some().
                let d = unsafe { $crate::Sse42Descriptor::new_unchecked() };
                if cfg!(target_feature = "sse4.2") {
                    $name(d, $($val),*)
                } else {
                    #[target_feature(enable = "sse4.2")]
                    fn sse42(d: $crate::Sse42Descriptor, $($arg: $ty),*) $(-> $ret)? {
                        $name(d, $($val),*)
                    }
                    // SAFETY: chosen_target() verified sse4.2.
                    unsafe { sse42(d, $($arg),*) }
                }
            }
            _ => $name($crate::ScalarDescriptor::new().unwrap(), $($val),*),
        }
    };
}

#[cfg(not(any(feature = "sse42", feature = "avx", feature = "avx512")))]
#[doc(hidden)]
#[macro_export]
macro_rules! simd_dispatch_x86_64 {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty )?; ($($val:expr),* $(,)?)) => {
        $name($crate::ScalarDescriptor::new().unwrap(), $($val),*)
    };
}

#[cfg(feature = "sse42")]
#[doc(hidden)]
#[macro_export]
macro_rules! simd_function_body_sse42 {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty )?; ($($val:expr),* $(,)?)) => {
        if cfg!(target_feature = "sse4.2") {
            // SAFETY: we just checked for sse4.2.
            let d = unsafe { $crate::Sse42Descriptor::new_unchecked() };
            return $name(d, $($val),*);
        } else if let Some(d) = $crate::Sse42Descriptor::new() {
            #[target_feature(enable = "sse4.2")]
            fn sse42(d: $crate::Sse42Descriptor, $($arg: $ty),*) $(-> $ret)? {
                $name(d, $($val),*)
            }
            // SAFETY: we just checked for sse4.2.
            return unsafe { sse42(d, $($arg),*) };
        }
    };
}

#[cfg(feature = "avx")]
#[doc(hidden)]
#[macro_export]
macro_rules! simd_function_body_avx {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty )?; ($($val:expr),* $(,)?)) => {
        if cfg!(all(target_feature = "avx2", target_feature = "fma", target_feature = "f16c")) {
            // SAFETY: we just checked for avx2, fma and f16c.
            let d = unsafe { $crate::AvxDescriptor::new_unchecked() };
            return $name(d, $($val),*);
        } else if let Some(d) = $crate::AvxDescriptor::new() {
            #[target_feature(enable = "avx2,fma,f16c")]
            fn avx(d: $crate::AvxDescriptor, $($arg: $ty),*) $(-> $ret)? {
                $name(d, $($val),*)
            }
            // SAFETY: we just checked for avx2, fma and f16c.
            return unsafe { avx(d, $($arg),*) };
        }
    };
}

#[cfg(feature = "avx512")]
#[doc(hidden)]
#[macro_export]
macro_rules! simd_function_body_avx512 {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty )?; ($($val:expr),* $(,)?)) => {
        if cfg!(all(target_feature = "avx512f", target_feature = "avx512bw")) {
            // SAFETY: we just checked for avx512f and avx512bw.
            let d = unsafe { $crate::Avx512Descriptor::new_unchecked() };
            return $name(d, $($val),*);
        } else if let Some(d) = $crate::Avx512Descriptor::new() {
            #[target_feature(enable = "avx512f,avx512bw")]
            fn avx512(d: $crate::Avx512Descriptor, $($arg: $ty),*) $(-> $ret)? {
                $name(d, $($val),*)
            }
            // SAFETY: we just checked for avx512f and avx512bw.
            return unsafe { avx512(d, $($arg),*) };
        }
    };
}

#[cfg(not(feature = "sse42"))]
#[doc(hidden)]
#[macro_export]
macro_rules! simd_function_body_sse42 {
    ($($ignore:tt)*) => {};
}

#[cfg(not(feature = "avx"))]
#[doc(hidden)]
#[macro_export]
macro_rules! simd_function_body_avx {
    ($($ignore:tt)*) => {};
}

#[cfg(not(feature = "avx512"))]
#[doc(hidden)]
#[macro_export]
macro_rules! simd_function_body_avx512 {
    ($($ignore:tt)*) => {};
}

#[macro_export]
macro_rules! test_all_instruction_sets {
    (
        $name:ident
    ) => {
        paste::paste! {
            #[test]
            fn [<$name _scalar>]() {
                use $crate::SimdDescriptor;
                $name($crate::ScalarDescriptor::new().unwrap())
            }
        }

        $crate::test_sse42!($name);
        $crate::test_avx!($name);
        $crate::test_avx512!($name);
    };
}

#[cfg(feature = "sse42")]
#[doc(hidden)]
#[macro_export]
macro_rules! test_sse42 {
    ($name:ident) => {
        paste::paste! {
            #[allow(unsafe_code)]
            #[test]
            fn [<$name _sse42>]() {
                use $crate::SimdDescriptor;
                let Some(d) = $crate::Sse42Descriptor::new() else { return; };
                #[target_feature(enable = "sse4.2")]
                fn inner(d: $crate::Sse42Descriptor) {
                    $name(d)
                }
                // SAFETY: we just checked for sse4.2.
                return unsafe { inner(d) };
            }
        }
    };
}

#[cfg(feature = "avx")]
#[doc(hidden)]
#[macro_export]
macro_rules! test_avx {
    ($name:ident) => {
        paste::paste! {
            #[allow(unsafe_code)]
            #[test]
            fn [<$name _avx>]() {
                use $crate::SimdDescriptor;
                let Some(d) = $crate::AvxDescriptor::new() else { return; };
                #[target_feature(enable = "avx2,fma,f16c")]
                fn inner(d: $crate::AvxDescriptor) {
                    $name(d)
                }
                // SAFETY: we just checked for avx2, fma and f16c.
                return unsafe { inner(d) };
            }
        }
    };
}

#[cfg(feature = "avx512")]
#[doc(hidden)]
#[macro_export]
macro_rules! test_avx512 {
    ($name:ident) => {
        paste::paste! {
            #[allow(unsafe_code)]
            #[test]
            fn [<$name _avx512>]() {
                use $crate::SimdDescriptor;
                let Some(d) = $crate::Avx512Descriptor::new() else { return; };
                #[target_feature(enable = "avx512f,avx512bw")]
                fn inner(d: $crate::Avx512Descriptor) {
                    $name(d)
                }
                // SAFETY: we just checked for avx512f and avx512bw.
                return unsafe { inner(d) };
            }
        }
    };
}

#[cfg(not(feature = "sse42"))]
#[doc(hidden)]
#[macro_export]
macro_rules! test_sse42 {
    ($name:ident) => {};
}

#[cfg(not(feature = "avx"))]
#[doc(hidden)]
#[macro_export]
macro_rules! test_avx {
    ($name:ident) => {};
}

#[cfg(not(feature = "avx512"))]
#[doc(hidden)]
#[macro_export]
macro_rules! test_avx512 {
    ($name:ident) => {};
}

#[macro_export]
macro_rules! bench_all_instruction_sets {
    (
        $name:ident,
        $criterion:ident
    ) => {
        #[allow(unused)]
        use $crate::SimdDescriptor;
        // `simd_function_body_*` does early return; wrap it with an immediately-invoked closure
        (|| {
            $crate::simd_function_body_avx512!(
                $name($criterion: &mut ::criterion::BenchmarkGroup<'_, impl ::criterion::measurement::Measurement>);
                ($criterion, "avx512")
            );
        })();
        (|| {
            $crate::simd_function_body_avx!(
                $name($criterion: &mut ::criterion::BenchmarkGroup<'_, impl ::criterion::measurement::Measurement>);
                ($criterion, "avx")
            );
        })();
        (|| {
            $crate::simd_function_body_sse42!(
                $name($criterion: &mut ::criterion::BenchmarkGroup<'_, impl ::criterion::measurement::Measurement>);
                ($criterion, "sse42")
            );
        })();
        $name(
            $crate::ScalarDescriptor::new().unwrap(),
            $criterion,
            "scalar",
        );
    };
}
