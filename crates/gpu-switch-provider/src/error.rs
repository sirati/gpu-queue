//! Typed errors returned by `gpu-switch` external provider sessions and hubs.

use std::fmt;
use std::time::Duration;

#[derive(Debug)]
pub enum ProviderError {
    Io(std::io::Error),
    Json(serde_json::Error),
    HandshakeRejected(String),
    UnsupportedProtocol {
        got: u64,
        expected: u64,
    },
    CommandRejected {
        op: String,
        gpu_id: Option<String>,
        error: String,
    },
    InvalidRegistration(String),
    Disconnected(String),
    Timeout {
        op: String,
        timeout: Duration,
    },
    BackendConflict(String),
}

impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "gpu-switch I/O error: {err}"),
            Self::Json(err) => write!(f, "gpu-switch JSON codec error: {err}"),
            Self::HandshakeRejected(msg) => {
                write!(f, "gpu-switch external_provider handshake rejected: {msg}")
            }
            Self::UnsupportedProtocol { got, expected } => write!(
                f,
                "unsupported gpu-switch external_gpu_protocol {got} (expected {expected})"
            ),
            Self::CommandRejected {
                op,
                gpu_id: Some(id),
                error,
            } => write!(f, "gpu-switch rejected {op} for {id}: {error}"),
            Self::CommandRejected {
                op,
                gpu_id: None,
                error,
            } => write!(f, "gpu-switch rejected {op}: {error}"),
            Self::InvalidRegistration(msg) => write!(f, "invalid external GPU registration: {msg}"),
            Self::Disconnected(msg) => write!(f, "gpu-switch provider session disconnected: {msg}"),
            Self::Timeout { op, timeout } => write!(
                f,
                "timed out waiting for gpu-switch ack for {op} after {:.1}s",
                timeout.as_secs_f64()
            ),
            Self::BackendConflict(msg) => write!(f, "external GPU backend conflict: {msg}"),
        }
    }
}

impl std::error::Error for ProviderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Json(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ProviderError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<serde_json::Error> for ProviderError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}
