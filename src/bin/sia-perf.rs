//! Optional capability boundary. No user-supplied paths, CPU IDs, perf events or commands.
use sia::counters::*;
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut engine = Engine::default();
    match std::env::args_os()
        .nth(1)
        .as_deref()
        .and_then(|s| s.to_str())
    {
        Some("--pipe") => {
            let mut input = io::stdin().lock();
            let mut output = io::stdout().lock();
            let mut mask = [0];
            while input.read_exact(&mut mask).is_ok() && mask[0] < 64 {
                let mut packet = [0u8; 48];
                for (bytes, v) in packet
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(engine.sample(mask[0]))
                {
                    bytes.copy_from_slice(&v.unwrap_or(f64::NAN).to_le_bytes());
                }
                output.write_all(&packet)?;
                output.flush()?;
            }
        }
        Some("--check") => {
            println!(
                "IMC units: {}   Package energy PMU: {}",
                controllers().map_or(0, |v| v.len()),
                package().is_some()
            );
            engine.sample(63);
            std::thread::sleep(std::time::Duration::from_secs(1));
            for (name, v) in [
                "RAM MB/s",
                "Package W",
                "Cache miss %",
                "Branch miss %",
                "IPC",
                "Cache MPKI",
            ]
            .into_iter()
            .zip(engine.sample(63))
            {
                println!(
                    "{name}: {}",
                    v.map(|n| format!("{:.3}", if name == "RAM MB/s" { n / 1e6 } else { n }))
                        .unwrap_or_else(|| "unavailable".into())
                );
            }
        }
        _ => eprintln!("Usage: sia-perf --check | --pipe"),
    }
    Ok(())
}
