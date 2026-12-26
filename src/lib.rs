// Native builds expose providers to the executable. WebAssembly builds reuse the dashboard.
#[cfg(not(target_arch = "wasm32"))]
pub mod clock;
#[cfg(not(target_arch = "wasm32"))]
pub mod collection;
pub mod model;

#[cfg(not(target_arch = "wasm32"))]
pub mod providers;

#[cfg(not(target_arch = "wasm32"))]
use clock::NativeClock;
#[cfg(not(target_arch = "wasm32"))]
use collection::Collector;
#[cfg(not(target_arch = "wasm32"))]
use providers::{NativeProvider, NvidiaProvider};

#[cfg(not(target_arch = "wasm32"))]
pub fn native_collector() -> Collector<NativeClock> {
    Collector::new(
        NativeClock,
        vec![
            Box::new(NativeProvider::new()),
            Box::new(NvidiaProvider::native()),
        ],
    )
}
#[cfg(not(target_arch = "wasm32"))]
pub mod counters;
#[cfg(target_arch = "wasm32")]
#[path = "main.rs"]
mod dashboard;
