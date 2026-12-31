// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:Infer
// SPDX-License-Identifier: Apache-2.0

//! The device layer (infer DESIGN.md \u00a72, invariant 7): compute selection is
//! boot-time and honest, and the GPU is picked up automatically whenever it
//! is available.
//!
//! Two independent facts are reported, never conflated:
//!
//! - **build support** - was an accelerator backend COMPILED into this
//!   binary? (`cfg!(feature = "...")`.) On a default build this is false
//!   everywhere, so the binary is portable to any host.
//! - **device presence** - does the host actually expose a usable device
//!   right now? Probed by CREATING the device (candle's `cuda_is_available`
//!   only reflects the compiled feature, not a live GPU, so it is not a
//!   presence test).
//!
//! Selection prefers a present accelerator and falls back to the CPU
//! baseline. A CUDA-built binary still boots on a GPU-less host: cudarc
//! loads the driver with `dlopen` at runtime, so the create attempt fails
//! cleanly and the process serves on CPU - the fleet never depends on
//! specific hardware.

use candle_core::Device;

/// What the process booted with - the honest posture `/v1/health` reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DevicePosture {
    /// The device the engine runs on (`cpu` | `cuda` | `metal`).
    pub device: &'static str,
    /// True when a present accelerator compiled in was found and selected.
    pub accelerated: bool,
    /// True when this BINARY was compiled with an accelerator backend,
    /// independent of whether the host has one. A default build reports
    /// false; a CUDA/Metal build reports true even on a device-less host.
    pub build_supports_accel: bool,
}

/// Whether this binary was compiled with any accelerator backend.
pub fn build_supports_accel() -> bool {
    cfg!(any(feature = "cuda", feature = "metal"))
}

/// Bind the accelerator context to the CALLING thread (DESIGN.md §8
/// invariant 11).
///
/// A CUDA context is thread-bound: cudarc's `CudaSlice::drop` frees device
/// memory without binding the context, so a tensor dropped on a thread that
/// never bound it records a sticky `CUDA_ERROR_INVALID_CONTEXT` that
/// poisons the next request (the alternating ok/fail symptom). Generation
/// runs on a thread spawned per request and embeddings on a blocking-pool
/// thread; every task that touches a tensor calls this first.
///
/// A no-op on the CPU device and on a build without an accelerator feature.
pub fn bind_thread(device: &Device) {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(d) = device {
        // The stream's context is the exact one the device's tensors were
        // allocated from. binding is idempotent and cheap.
        let ctx = d.cuda_stream().context().clone();
        if let Err(e) = ctx.bind_to_thread() {
            tracing::warn!(error = %e, "infer: CUDA context bind to thread failed");
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = device;
}

/// Select the device at boot (DESIGN.md \u00a72).
///
/// Order: CUDA, then Metal, then the CPU baseline. Each accelerator is
/// attempted by CREATING it - the create call is the true presence probe
/// (a missing GPU/driver yields `Err`, never a panic), and a failure falls
/// straight through to the next candidate. On a build with no accelerator
/// feature the probes are compiled out and this ALWAYS answers CPU, so the
/// fleet never depends on specific hardware (invariant 7).
pub fn select() -> (Device, DevicePosture) {
    #[cfg(feature = "cuda")]
    {
        // Creating the device is the presence probe (cudarc dlopens the
        // driver; a GPU-less host returns Err here, not in a cfg check).
        match Device::new_cuda(0) {
            Ok(d) => {
                tracing::info!("infer: CUDA device selected");
                return (
                    d,
                    DevicePosture {
                        device: "cuda",
                        accelerated: true,
                        build_supports_accel: true,
                    },
                );
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "infer: CUDA backend compiled in but no usable device - cpu baseline"
                );
            }
        }
    }
    #[cfg(feature = "metal")]
    {
        match Device::new_metal(0) {
            Ok(d) => {
                tracing::info!("infer: Metal device selected");
                return (
                    d,
                    DevicePosture {
                        device: "metal",
                        accelerated: true,
                        build_supports_accel: true,
                    },
                );
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "infer: Metal backend compiled in but no usable device - cpu baseline"
                );
            }
        }
    }
    (
        Device::Cpu,
        DevicePosture {
            device: "cpu",
            accelerated: false,
            build_supports_accel: build_supports_accel(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The baseline build (no accelerator features) always selects CPU and
    /// reports that it carries no accelerator backend.
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[test]
    fn cpu_baseline_always_available() {
        let (d, p) = select();
        assert!(matches!(d, Device::Cpu));
        assert_eq!(p.device, "cpu");
        assert!(!p.accelerated);
        assert!(
            !p.build_supports_accel,
            "a default build compiles no backend"
        );
        assert_eq!(build_supports_accel(), p.build_supports_accel);
    }

    /// A build WITH a backend compiled in reports build support even when
    /// no device is present (the fleet-portability signal): selection
    /// still lands on CPU here because the CI/dev host has no GPU, but the
    /// posture must not lie about what the binary can do.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    #[test]
    fn accelerated_build_reports_capability() {
        let (_d, p) = select();
        assert!(
            p.build_supports_accel,
            "an accelerated build reports its backend"
        );
        if p.accelerated {
            assert_ne!(p.device, "cpu");
        } else {
            assert_eq!(p.device, "cpu");
        }
    }

    /// Binding a CPU device to a thread is a no-op and never panics
    /// (DESIGN.md §8 invariant 11); it is safe to call from any task.
    #[test]
    fn bind_thread_is_a_noop_on_cpu() {
        bind_thread(&Device::Cpu);
        // Calling twice must also be harmless (idempotent by contract).
        bind_thread(&Device::Cpu);
    }

    /// build_supports_accel() and the posture agree on a default build:
    /// both report no backend. On an accelerated build both report true.
    #[test]
    fn build_support_is_consistent() {
        let cap = build_supports_accel();
        let (_d, p) = select();
        assert_eq!(cap, p.build_supports_accel);
        // A selected accelerator implies the binary carried a backend.
        if p.accelerated {
            assert!(p.build_supports_accel);
        }
    }
}
