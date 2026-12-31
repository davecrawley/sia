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
        #[cfg(target_os = "linux")]
        Some("--pi") => {
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open("/dev/vcio")?;
            let mut input = io::stdin().lock();
            let mut output = io::stdout().lock();
            let mut mask = [0];
            while input.read_exact(&mut mask).is_ok() && mask[0] < 32 {
                for v in firmware::sample(&file, mask[0]) {
                    output.write_all(&v.unwrap_or(f64::NAN).to_le_bytes())?;
                }
                output.flush()?;
            }
        }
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
// Fixed Raspberry Pi mailbox queries. No client-controlled command strings.
#[cfg(target_os = "linux")]
mod firmware {
    use std::{fs::File, os::fd::AsRawFd};
    fn query(file: &File, cmd: &'static str) -> Option<String> {
        // VCIO_IOC_MBOX_PROPERTY is _IOWR(100,0,char *), including on armhf.
        let request = 0xc0006400u64 | ((std::mem::size_of::<usize>() as u64) << 16);
        let mut packet = [0u32; 1031];
        packet[0] = 4124;
        packet[2] = 0x30080;
        packet[3] = 4100;
        for (i, b) in cmd.bytes().enumerate() {
            packet[6 + i / 4] |= (b as u32) << (8 * (i % 4));
        }
        // SAFETY: the live, aligned buffer includes the header, 4096-byte payload and terminator.
        if unsafe { libc::ioctl(file.as_raw_fd(), request as _, packet.as_mut_ptr()) } < 0
            || packet[1] != 0x80000000
            || packet[5] != 0
        {
            return None;
        }
        let bytes = packet[6..1030]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .take_while(|b| *b != 0)
            .collect();
        String::from_utf8(bytes).ok()
    }
    fn number(s: &str) -> Option<f64> {
        let s = s.split_once('=')?.1.trim();
        if let Some(hex) = s.strip_prefix("0x") {
            return u32::from_str_radix(hex, 16).ok().map(f64::from);
        }
        s.split(|c: char| !c.is_ascii_digit() && c != '.')
            .next()?
            .parse()
            .ok()
    }
    // Pi 5 only. Count matched output rails once and exclude the input supply.
    fn rails(s: &str) -> Option<f64> {
        let mut map = std::collections::BTreeMap::new();
        for line in s.lines() {
            let Some(key) = line.split_whitespace().next() else {
                continue;
            };
            let Some((rail, kind)) = key.rsplit_once('_') else {
                continue;
            };
            if let Some(v) = number(line) {
                map.insert((rail, kind), v);
            }
        }
        let mut sum = 0.;
        let mut pairs = 0;
        for (&(rail, k), a) in &map {
            if k == "A" {
                if let Some(v) = map.get(&(rail, "V")) {
                    sum += a * v;
                    pairs += 1;
                }
            }
        }
        (pairs > 0).then_some(sum)
    }
    pub fn sample(file: &File, mask: u8) -> [Option<f64>; 6] {
        let mut v = [None; 6];
        for (i, cmd) in [
            "get_throttled",
            "measure_temp pmic",
            "measure_clock v3d",
            "measure_volts core",
            "pmic_read_adc",
        ]
        .into_iter()
        .enumerate()
        {
            if mask & (1 << i) != 0 {
                v[i] = query(file, cmd).and_then(|s| if i == 4 { rails(&s) } else { number(&s) });
            }
        }
        v
    }
    #[test]
    fn firmware_formats() {
        assert_eq!(number("throttled=0x50005"), Some(327685.));
        assert_eq!(number("frequency(46)=52088380"), Some(52088380.));
        assert_eq!(number("temp=35.3'C"), Some(35.3));
        assert_eq!(
            rails("CORE_A current(0)=2A\nCORE_V volt(0)=1.2V\nEXT5V_V volt(1)=5V"),
            Some(2.4)
        );
    }
}
