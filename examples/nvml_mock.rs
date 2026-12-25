//! A stand-in for the NVIDIA driver's NVML library in the tests: the calls gpu-switch makes, answered for one
//! device from the fake card `ninfer-mock` keeps in `$NINFER_MOCK_GPU_DIR`.
#![allow(non_snake_case)]

#[path = "../crates/nvml-mock/src/gpu_claims.rs"]
mod gpu_claims;
include!("../crates/nvml-mock/src/nvml_body.rs");
