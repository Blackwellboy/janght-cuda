pub mod api;
pub mod cli;
pub mod driver;
pub mod dsml;
pub mod ffi;
pub mod http;
pub mod json_fsm;
pub mod params;
pub mod template;
pub mod tokenizer;
pub mod vision;

/// Run work that blocks its thread (picture decoding, waiting for the engine) without holding up the
/// other connections: on the server's runtime its worker's tasks first move to another thread.
pub(crate) fn blocking<R>(f: impl FnOnce() -> R) -> R {
    use tokio::runtime::{Handle, RuntimeFlavor};
    match Handle::try_current() {
        Ok(h) if h.runtime_flavor() == RuntimeFlavor::MultiThread => tokio::task::block_in_place(f),
        _ => f(),
    }
}
