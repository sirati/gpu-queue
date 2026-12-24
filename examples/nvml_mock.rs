//! A stand-in for the NVIDIA driver's NVML library in the tests: the calls gpu-switch makes, answered for one
//! device from the fake card `ninfer-mock` keeps in `$NINFER_MOCK_GPU_DIR`. A computing card draws near its cap
//! and an idle one idles, its SM clock and the reason limiting it following; each computing process has a
//! utilisation sample dated now, as the driver renews it, its memory share half its SM share; the energy counter
//! grows at a steady 100 W since the epoch.
//! A test makes the card fail through control files in the same directory: `lost`, under which every device call
//! answers GPU_IS_LOST (15); `absent`, under which the count is 0; `fail`, naming one NVML function that answers
//! GPU_IS_LOST; and `unsupported`, naming one that answers NOT_SUPPORTED (3).
#![allow(non_snake_case)]

use std::ffi::{c_char, c_int, c_uint, c_ulonglong};
use std::time::{SystemTime, UNIX_EPOCH};

use nvml_wrapper_sys::bindings::{
    nvmlClockType_enum_NVML_CLOCK_SM as CLOCK_SM, nvmlClockType_t,
    nvmlClocksThrottleReasonGpuIdle as GPU_IDLE, nvmlClocksThrottleReasonSwPowerCap as SW_POWER_CAP,
    nvmlDevice_t, nvmlMemory_v2_t, nvmlProcessInfo_t, nvmlProcessUtilizationSample_t,
    nvmlReturn_enum_NVML_ERROR_INSUFFICIENT_SIZE as INSUFFICIENT_SIZE,
    nvmlReturn_enum_NVML_ERROR_INVALID_ARGUMENT as INVALID_ARGUMENT,
    nvmlReturn_enum_NVML_ERROR_GPU_IS_LOST as GPU_IS_LOST,
    nvmlReturn_enum_NVML_ERROR_NOT_FOUND as NOT_FOUND,
    nvmlReturn_enum_NVML_ERROR_NOT_SUPPORTED as NOT_SUPPORTED, nvmlReturn_enum_NVML_SUCCESS as SUCCESS,
    nvmlReturn_t, nvmlTemperatureSensors_t, nvmlUtilization_t,
};

#[path = "../src/bin/mock/gpu_claims.rs"]
mod gpu_claims;
use gpu_claims::{gpu_state, GpuProc};

const MIB: u64 = 1 << 20;
const NAME: &[u8] = b"Mock GPU\0";
const UUID: &[u8] = b"GPU-00000000-0000-0000-0000-00000000c0de\0";

/// The code a test's control file forces on NVML's `function`, if any.
fn forced(function: &str) -> Option<nvmlReturn_t> {
    let dir = gpu_claims::gpu_dir()?;
    let names = |file: &str| std::fs::read_to_string(dir.join(file)).is_ok_and(|text| text.trim() == function);
    let device_call = function.starts_with("nvmlDevice") && function != "nvmlDeviceGetCount_v2";
    [
        (device_call && dir.join("lost").exists(), GPU_IS_LOST),
        (names("fail"), GPU_IS_LOST),
        (names("unsupported"), NOT_SUPPORTED),
    ]
    .into_iter()
    .find_map(|(applies, code)| applies.then_some(code))
}

/// Answers what a control file forces on the enclosing function, before its own answer.
macro_rules! forced {
    ($function:literal) => {
        if let Some(code) = forced($function) {
            return code;
        }
    };
}

/// The one device's handle: not null, never dereferenced.
fn device() -> nvmlDevice_t {
    std::ptr::NonNull::dangling().as_ptr()
}

fn computing(processes: &[(u32, GpuProc)]) -> bool {
    processes.iter().any(|(_, process)| process.sm > 0)
}

/// The processes of `kind` (`C` or `G`) with their memory.
fn running(kind: char) -> Vec<nvmlProcessInfo_t> {
    gpu_state()
        .0
        .into_iter()
        .filter(|(_, process)| process.kind.contains(kind))
        .map(|(pid, process)| nvmlProcessInfo_t {
            pid,
            usedGpuMemory: process.mem * MIB,
            gpuInstanceId: u32::MAX,
            computeInstanceId: u32::MAX,
        })
        .collect()
}

/// `entries` into the caller's buffer of `*count` entries as NVML answers: `empty` when there are none, the count
/// alone when the buffer is missing or too short.
///
/// # Safety
/// `count` points to a count; `buffer` is null or holds `*count` entries.
unsafe fn answer<T>(
    entries: Vec<T>,
    count: *mut c_uint,
    buffer: *mut T,
    empty: nvmlReturn_t,
) -> nvmlReturn_t {
    let room = *count as usize;
    *count = entries.len() as c_uint;
    match (entries.is_empty(), buffer.is_null() || room < entries.len()) {
        (true, _) => empty,
        (false, true) => INSUFFICIENT_SIZE,
        (false, false) => {
            std::ptr::copy_nonoverlapping(entries.as_ptr(), buffer, entries.len());
            SUCCESS
        }
    }
}

#[no_mangle]
pub extern "C" fn nvmlInit_v2() -> nvmlReturn_t {
    forced!("nvmlInit_v2");
    SUCCESS
}

#[no_mangle]
pub extern "C" fn nvmlShutdown() -> nvmlReturn_t {
    forced!("nvmlShutdown");
    SUCCESS
}

/// # Safety
/// `count` points to a count.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetCount_v2(count: *mut c_uint) -> nvmlReturn_t {
    forced!("nvmlDeviceGetCount_v2");
    *count = match gpu_claims::gpu_dir().is_some_and(|dir| dir.join("absent").exists()) {
        true => 0,
        false => 1,
    };
    SUCCESS
}

/// # Safety
/// `handle` points to a handle.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetHandleByIndex_v2(
    index: c_uint,
    handle: *mut nvmlDevice_t,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetHandleByIndex_v2");
    match index {
        0 => {
            *handle = device();
            SUCCESS
        }
        _ => INVALID_ARGUMENT,
    }
}

/// # Safety
/// As `answer`.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetComputeRunningProcesses_v3(
    _: nvmlDevice_t,
    count: *mut c_uint,
    infos: *mut nvmlProcessInfo_t,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetComputeRunningProcesses_v3");
    answer(running('C'), count, infos, SUCCESS)
}

/// # Safety
/// As `answer`.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetGraphicsRunningProcesses_v3(
    _: nvmlDevice_t,
    count: *mut c_uint,
    infos: *mut nvmlProcessInfo_t,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetGraphicsRunningProcesses_v3");
    answer(running('G'), count, infos, SUCCESS)
}

/// # Safety
/// As `answer`.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetProcessUtilization(
    _: nvmlDevice_t,
    samples: *mut nvmlProcessUtilizationSample_t,
    count: *mut c_uint,
    last_seen: c_ulonglong,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetProcessUtilization");
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as c_ulonglong;
    let recent = gpu_state()
        .0
        .into_iter()
        .filter(|(_, process)| process.sm > 0 && now > last_seen)
        .map(|(pid, process)| nvmlProcessUtilizationSample_t {
            pid,
            timeStamp: now,
            smUtil: process.sm,
            memUtil: process.sm / 2,
            encUtil: 0,
            decUtil: 0,
        })
        .collect();
    answer(recent, count, samples, NOT_FOUND)
}

/// # Safety
/// `utilization` points to a utilisation.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetUtilizationRates(
    _: nvmlDevice_t,
    utilization: *mut nvmlUtilization_t,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetUtilizationRates");
    let (gpu, memory) = match computing(&gpu_state().0) {
        true => (100, 50),
        false => (0, 0),
    };
    (*utilization).gpu = gpu;
    (*utilization).memory = memory;
    SUCCESS
}

/// # Safety
/// `memory` points to a memory record.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetMemoryInfo_v2(
    _: nvmlDevice_t,
    memory: *mut nvmlMemory_v2_t,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetMemoryInfo_v2");
    let (processes, total) = gpu_state();
    let used: u64 = processes.iter().map(|(_, process)| process.mem).sum();
    (*memory).total = total * MIB;
    (*memory).reserved = 0;
    (*memory).used = used * MIB;
    (*memory).free = total.saturating_sub(used) * MIB;
    SUCCESS
}

/// # Safety
/// `power` points to a power in milliwatts.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetPowerUsage(
    _: nvmlDevice_t,
    power: *mut c_uint,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetPowerUsage");
    *power = match computing(&gpu_state().0) {
        true => 580_250,
        false => 35_500,
    };
    SUCCESS
}

/// # Safety
/// `limit` points to a power in milliwatts.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetEnforcedPowerLimit(
    _: nvmlDevice_t,
    limit: *mut c_uint,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetEnforcedPowerLimit");
    *limit = 600_000;
    SUCCESS
}

/// # Safety
/// `temperature` points to degrees Celsius.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetTemperature(
    _: nvmlDevice_t,
    _: nvmlTemperatureSensors_t,
    temperature: *mut c_uint,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetTemperature");
    *temperature = match computing(&gpu_state().0) {
        true => 75,
        false => 40,
    };
    SUCCESS
}

/// # Safety
/// `name` holds `length` bytes.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetName(
    _: nvmlDevice_t,
    name: *mut c_char,
    length: c_uint,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetName");
    let custom = gpu_claims::gpu_dir()
        .and_then(|dir| std::fs::read_to_string(dir.join("name")).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let bytes_owned;
    let bytes: &[u8] = if let Some(mut s) = custom {
        s.push('\0');
        bytes_owned = s.into_bytes();
        &bytes_owned
    } else {
        NAME
    };
    match (length as usize) < bytes.len() {
        true => INSUFFICIENT_SIZE,
        false => {
            std::ptr::copy_nonoverlapping(bytes.as_ptr().cast(), name, bytes.len());
            SUCCESS
        }
    }
}

/// # Safety
/// `major` and `minor` point to output integers.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetCudaComputeCapability(
    _: nvmlDevice_t,
    major: *mut c_int,
    minor: *mut c_int,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetCudaComputeCapability");
    let parsed = gpu_claims::gpu_dir()
        .and_then(|dir| std::fs::read_to_string(dir.join("compute_cap")).ok())
        .and_then(|s| {
            let (maj, min) = s.trim().split_once('.')?;
            Some((maj.parse::<c_int>().ok()?, min.parse::<c_int>().ok()?))
        });
    let (maj, min) = parsed.unwrap_or((12, 0));
    *major = maj;
    *minor = min;
    SUCCESS
}

/// # Safety
/// `cores` points to a core count.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetNumGpuCores(
    _: nvmlDevice_t,
    cores: *mut c_uint,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetNumGpuCores");
    let sm = gpu_claims::gpu_dir()
        .and_then(|dir| std::fs::read_to_string(dir.join("sm_count")).ok())
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(170);
    *cores = sm.saturating_mul(128);
    SUCCESS
}

/// # Safety
/// `gen` points to a link generation.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetMaxPcieLinkGeneration(
    _: nvmlDevice_t,
    gen: *mut c_uint,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetMaxPcieLinkGeneration");
    *gen = 5;
    SUCCESS
}

/// # Safety
/// `width` points to a link width.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetMaxPcieLinkWidth(
    _: nvmlDevice_t,
    width: *mut c_uint,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetMaxPcieLinkWidth");
    *width = 16;
    SUCCESS
}

/// # Safety
/// `uuid` holds `length` bytes.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetUUID(
    _: nvmlDevice_t,
    uuid: *mut c_char,
    length: c_uint,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetUUID");
    match (length as usize) < UUID.len() {
        true => INSUFFICIENT_SIZE,
        false => {
            std::ptr::copy_nonoverlapping(UUID.as_ptr().cast(), uuid, UUID.len());
            SUCCESS
        }
    }
}

/// # Safety
/// `clock` points to a clock in MHz.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetClockInfo(
    _: nvmlDevice_t,
    kind: nvmlClockType_t,
    clock: *mut c_uint,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetClockInfo");
    if kind != CLOCK_SM {
        return NOT_SUPPORTED;
    }
    *clock = match computing(&gpu_state().0) {
        true => 2_700,
        false => 210,
    };
    SUCCESS
}

/// # Safety
/// `reasons` points to a reason mask.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetCurrentClocksThrottleReasons(
    _: nvmlDevice_t,
    reasons: *mut c_ulonglong,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetCurrentClocksThrottleReasons");
    *reasons = match computing(&gpu_state().0) {
        true => SW_POWER_CAP,
        false => GPU_IDLE,
    } as c_ulonglong;
    SUCCESS
}

/// # Safety
/// `energy` points to an energy in millijoules.
#[no_mangle]
pub unsafe extern "C" fn nvmlDeviceGetTotalEnergyConsumption(
    _: nvmlDevice_t,
    energy: *mut c_ulonglong,
) -> nvmlReturn_t {
    forced!("nvmlDeviceGetTotalEnergyConsumption");
    let since_epoch = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    *energy = (since_epoch.as_millis() * 100) as c_ulonglong;
    SUCCESS
}
