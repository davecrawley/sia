// One blocking sampling thread. The UI and each socket retain at most the newest
// snapshot. Without recording, no viewer means no Source, timer, AI worker or perf helper.
use super::*;
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};
use std::{
    io::Read,
    net::{IpAddr, TcpListener},
    sync::{Arc, Condvar, Mutex},
    thread,
};
use tokio::{
    sync::{watch, Semaphore},
    time::timeout,
};

// A blocked sampler must never hold the HTTP runtime hostage. A separate
// thread can still raise the alarm if the single-threaded runtime itself stalls.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
static HTTP_TICKS: AtomicU64 = AtomicU64::new(0);
static SAMPLE_TICKS: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct Progress {
    last: u64,
    unchanged: u8,
}

impl Progress {
    fn stalled(&mut self, value: u64, idle: bool) -> bool {
        if idle || value != self.last {
            self.unchanged = 0;
        } else {
            self.unchanged = self.unchanged.saturating_add(1);
        }
        self.last = value;
        self.unchanged >= 9
    }
}

fn supervise() {
    thread::spawn(|| {
        let mut http = Progress::default();
        let mut sample = Progress::default();
        loop {
            thread::sleep(Duration::from_secs(10));
            if http.stalled(HTTP_TICKS.load(Relaxed), false) {
                fail("SIA web runtime stalled for 90 seconds. Exiting for service restart.");
            }
            // Odd values span a read. Even values include arbitrary idle time.
            let tick = SAMPLE_TICKS.load(Relaxed);
            if sample.stalled(tick, tick % 2 == 0) {
                fail("SIA sensor read stalled for 90 seconds. Exiting for service restart.");
            }
        }
    });
}

#[test]
fn watchdog_ignores_idle_and_resets_after_progress() {
    let mut p = Progress::default();
    for _ in 0..100 { assert!(!p.stalled(0, true)); }
    for _ in 0..9 { assert!(!p.stalled(1, false)); }
    assert!(!p.stalled(3, false));
    for _ in 0..8 { assert!(!p.stalled(3, false)); }
    assert!(p.stalled(3, false));
    assert!(!p.stalled(4, true));
}

static STOP_INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static EXIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
extern "C" fn request_stop(_: libc::c_int) {
    EXIT.store(true, std::sync::atomic::Ordering::Relaxed);
}
type Latest = Option<Arc<Frame>>;
struct Client {
    interest: Interest,
    tx: watch::Sender<Latest>,
    ctx: Option<egui::Context>,
}
#[derive(Default)]
struct Registry {
    next: u64,
    clients: BTreeMap<u64, Client>,
}
#[derive(Default, Clone)]
pub struct Hub(Arc<(Mutex<Registry>, Condvar)>);
pub struct Subscription {
    hub: Hub,
    id: u64,
    rx: watch::Receiver<Latest>,
    sent: Interest,
}
impl Drop for Subscription {
    fn drop(&mut self) {
        let (registry, wake) = &*self.hub.0;
        registry.lock().unwrap().clients.remove(&self.id);
        wake.notify_one();
    }
}
impl Subscription {
    fn update(&mut self, interest: Interest) {
        if interest != self.sent {
            self.hub
                .0
                 .0
                .lock()
                .unwrap()
                .clients
                .get_mut(&self.id)
                .unwrap()
                .interest = interest.clone();
            self.sent = interest;
        }
    }
}
impl Hub {
    pub fn subscribe(&self, interest: Interest, ctx: Option<egui::Context>) -> Subscription {
        let (tx, rx) = watch::channel(None);
        let (registry, wake) = &*self.0;
        let mut r = registry.lock().unwrap();
        let id = r.next;
        r.next += 1;
        r.clients.insert(
            id,
            Client {
                interest: interest.clone(),
                tx,
                ctx,
            },
        );
        wake.notify_one();
        Subscription {
            hub: self.clone(),
            id,
            rx,
            sent: interest,
        }
    }
    fn run(self) {
        let (registry, wake) = &*self.0;
        let mut source = None;
        let mut next = Instant::now();
        loop {
            if EXIT.load(std::sync::atomic::Ordering::Relaxed) {
                record::stop();
                std::process::exit(0);
            }
            let mut r = registry.lock().unwrap();
            if r.clients.is_empty() && !record::enabled() {
                drop(r);
                source = None;
                next = Instant::now();
                let guard = registry.lock().unwrap();
                if STOP_INSTALLED.load(std::sync::atomic::Ordering::Relaxed) {
                    drop(wake.wait_timeout(guard, Duration::from_secs(1)).unwrap());
                } else {
                    drop(wake.wait_while(guard, |r| r.clients.is_empty()).unwrap());
                }
                continue;
            }
            let delay = next.saturating_duration_since(Instant::now());
            if !delay.is_zero() {
                drop(wake.wait_timeout(r, delay).unwrap());
                continue;
            }
            let interests = r
                .clients
                .values()
                .map(|c| c.interest.clone())
                .collect::<Vec<_>>();
            let before = r.next;
            drop(r);
            next = Instant::now() + Duration::from_secs(1);
            SAMPLE_TICKS.fetch_add(1, Relaxed);
            let frame = Arc::new(
                source
                    .get_or_insert_with(source::Source::default)
                    .read(&interests),
            );
            SAMPLE_TICKS.fetch_add(1, Relaxed);
            r = registry.lock().unwrap();
            let mut local = None;
            for (_, client) in r.clients.range(..before) {
                client.tx.send_replace(Some(frame.clone()));
                if client.ctx.is_some() {
                    local = client.ctx.clone();
                }
            }
            drop(r);
            if let Some(ctx) = local {
                ctx.request_repaint();
            }
        }
    }
}
impl App {
    pub fn exchange(&mut self, _ctx: &egui::Context) {
        if !self
            .stream
            .as_ref()
            .is_some_and(|s| s.rx.has_changed().unwrap_or(false))
        {
            return;
        }
        let interest = self.interest();
        let sub = self.stream.as_mut().unwrap();
        sub.update(interest);
        if sub.rx.has_changed().unwrap_or(false) {
            let latest = sub.rx.borrow_and_update().clone();
            if let Some(frame) = latest {
                self.ingest(&frame);
            }
        }
    }
}

#[derive(Clone)]
struct Host {
    supervised: bool,
    hub: Hub,
    key: String,
    slots: Arc<Semaphore>,
}
async fn upgrade(State(host): State<Host>, headers: HeaderMap, ws: WebSocketUpgrade) -> Response {
    let origin = headers.get("origin").and_then(|v| v.to_str().ok());
    let authority = headers.get("host").and_then(|v| v.to_str().ok());
    if !matches!((origin,authority),(Some(o),Some(a)) if o.strip_prefix("http://")==Some(a)||o.strip_prefix("https://")==Some(a))
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let Ok(permit) = host.slots.clone().try_acquire_owned() else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    ws.read_buffer_size(4096)
        .write_buffer_size(0)
        .max_frame_size(65536)
        .max_message_size(65536)
        .on_upgrade(move |sock| async move {
            let _permit = permit;
            session(sock, host).await;
        })
}
async fn send(sock: &mut WebSocket, msg: Message) -> Option<()> {
    timeout(Duration::from_secs(4), sock.send(msg))
        .await
        .ok()?
        .ok()
}
fn encode(tag: u8, value: &impl serde::Serialize) -> Option<Message> {
    let mut bytes = vec![tag];
    bincode::serialize_into(&mut bytes, value).ok()?;
    Some(Message::Binary(bytes.into()))
}
async fn session(mut sock: WebSocket, host: Host) -> Option<()> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(8);
    let Message::Text(key) = tokio::time::timeout_at(deadline, sock.recv())
        .await
        .ok()??
        .ok()?
    else {
        return None;
    };
    if key.as_str() != host.key {
        return None;
    }
    send(&mut sock, Message::Text("ready".into())).await?;
    let Message::Text(first) = tokio::time::timeout_at(deadline, sock.recv())
        .await
        .ok()??
        .ok()?
    else {
        return None;
    };
    let mut sub = host.hub.subscribe(serde_json::from_str(&first).ok()?, None);
    let mut schema: Option<Arc<Schema>> = None;
    let mut last_seen = Instant::now();
    let mut ping = last_seen;
    loop {
        tokio::select! {
            msg=sock.recv()=>match msg?.ok()?{
                Message::Text(value)=>sub.update(serde_json::from_str(&value).ok()?),
                Message::Pong(_)=>last_seen=Instant::now(),
                Message::Ping(_)=>(),
                _=>return None,
            },
            changed=sub.rx.changed()=>{
                changed.ok()?;
                let frame=sub.rx.borrow_and_update().clone()?;
                if last_seen.elapsed()>Duration::from_secs(16){return None}
                if ping.elapsed()>=Duration::from_secs(5){
                    send(&mut sock,Message::Ping(Default::default())).await?;
                    ping=Instant::now();
                }
                if schema.as_ref()!=Some(&frame.schema){
                    send(&mut sock,encode(0,frame.schema.as_ref())?).await?;
                    schema=Some(frame.schema.clone());
                }
                send(&mut sock,encode(1,&frame.data)?).await?;
            }
        }
    }
}
fn asset(mime: &'static str, data: &'static [u8]) -> impl IntoResponse {
    (
        [
            ("content-encoding", "gzip"),
            ("content-type", mime),
            ("cache-control", "no-cache"),
        ],
        data,
    )
}
fn routes(host: Host) -> Router {
    Router::new()
        .route(
            "/",
            get(|| async {
                (
                    [
                        ("content-type", "text/html; charset=utf-8"),
                        ("cache-control", "no-store"),
                        ("referrer-policy", "no-referrer"),
                        ("x-frame-options", "DENY"),
                    ],
                    include_str!("../web/index.html"),
                )
            }),
        )
        .route(
            "/viewer.js",
            get(|| async { asset("text/javascript", include_bytes!("../web/viewer.js.gz")) }),
        )
        .route(
            "/viewer_bg.wasm",
            get(|| async {
                asset(
                    "application/wasm",
                    include_bytes!("../web/viewer_bg.wasm.gz"),
                )
            }),
        )
        .route("/live", get(upgrade))
        .with_state(host)
}
fn serve(listener: TcpListener, host: Host) {
    tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()
        .unwrap()
        .block_on(async {
            if host.supervised {
                supervise();
                tokio::spawn(async {
                    loop {
                        HTTP_TICKS.fetch_add(1, Relaxed);
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                });
            }
            axum::serve(
                tokio::net::TcpListener::from_std(listener).unwrap(),
                routes(host),
            )
            .await
            .unwrap()
        })
}
fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(2)
}
// Prefer the private LAN on the lowest-metric default route. A robot
// connected directly by Ethernet may have no default gateway at all.
fn default_lan() -> IpAddr {
    use std::net::Ipv4Addr;
    let routes = std::fs::read_to_string("/proc/net/route").unwrap_or_default();
    let mut candidates = Vec::new();
    let mut head = std::ptr::null_mut();
    // SAFETY: getifaddrs supplies a linked list valid through freeifaddrs.
    // Copy only live IPv4 entries, after checking pointers and address family.
    unsafe {
        if libc::getifaddrs(&mut head) == 0 {
            let mut item = head;
            while let Some(entry) = item.as_ref() {
                item = entry.ifa_next;
                if entry.ifa_name.is_null()
                    || entry.ifa_addr.is_null()
                    || entry.ifa_flags & libc::IFF_UP as u32 == 0
                    || (*entry.ifa_addr).sa_family as i32 != libc::AF_INET
                {
                    continue;
                }
                let name = std::ffi::CStr::from_ptr(entry.ifa_name).to_string_lossy();
                let ip = Ipv4Addr::from(
                    (*entry.ifa_addr.cast::<libc::sockaddr_in>())
                        .sin_addr
                        .s_addr
                        .to_ne_bytes(),
                );
                if !(ip.is_private() || ip.is_link_local()) {
                    continue;
                }
                let metric = routes
                    .lines()
                    .filter_map(|line| {
                        let mut f = line.split_whitespace();
                        if f.next()? != name || f.next()? != "00000000" {
                            return None;
                        }
                        f.nth(4)?.parse::<u32>().ok()
                    })
                    .min();
                let physical = std::path::Path::new("/sys/class/net")
                    .join(name.as_ref())
                    .join("device")
                    .exists();
                if physical || metric.is_some() {
                    candidates.push((!physical, metric.unwrap_or(u32::MAX), ip));
                }
            }
            libc::freeifaddrs(head);
        }
    }
    candidates
        .into_iter()
        .min()
        .map(|(_, _, ip)| ip)
        .unwrap_or(Ipv4Addr::LOCALHOST)
        .into()
}
fn local_name(host: &str) -> Option<String> {
    let label = host.trim().split('.').next()?.to_ascii_lowercase();
    if label.is_empty()
        || label == "localhost"
        || label.len() > 63
        || label.starts_with('-')
        || label.ends_with('-')
        || !label
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-')
    {
        return None;
    }
    Some(format!("{label}.local"))
}
pub fn launch() -> Hub {
    let mut args = std::env::args().skip(1).peekable();
    let mut path = None;
    let mut bind: Option<IpAddr> = None;
    let mut require_key = false;
    let mut port = 8888u16;
    let mut mode = None;
    let mut network = false;
    const HELP: &str = "SIA - System Information Analyzer © David Crawley 2026
Usage: sia-analyzer [options]

Operating modes
  (default)         Display graphs locally only.
  --headless        Serve the dashboard to browsers without a local window.
  --serve           Display graphs locally and serve the browser dashboard.

Options
  --diagnostics     Print runtime and sensor access information, then exit.
  --version         Print the installed version.
  --record [FILE]   Record AI averages in FILE (default ~/sia/model-stats.csv).
  --port PORT       Change the browser port (default 8888).
  --bind IP         Listen only on this computer's specified IP (default automatic LAN selection).
  --require-key     Require the random key included in the printed viewer URLs.
  -h, --help        Show this help and exit.

Use browser modes on a trusted network. HTTP is unencrypted.";
    while let Some(a) = args.next() {
        match a.as_str() {
            "--version" => {
                println!("sia-analyzer {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--diagnostics" => {
                println!("SIA {} on {}", env!("CARGO_PKG_VERSION"), std::env::consts::ARCH);
                for path in ["/proc/pressure/memory", "/dev/vcio", "/sys/class/hwmon",
                    "/usr/local/libexec/sia-perf", "/usr/libexec/sia-perf"] {
                    println!("{path} present={}", std::path::Path::new(path).exists());
                }
                #[cfg(feature = "nvidia")]
                match nvml_wrapper::Nvml::init() {
                    Ok(n) => println!("NVML devices {:?}", n.device_count()),
                    Err(e) => eprintln!("NVML unavailable: {e:?}"),
                }
                std::process::exit(0);
            }
            "--serve" | "--headless" if mode.is_none() => mode = Some(a == "--headless"),
            "--record" if path.is_none() => {
                path = Some(if args.peek().is_some_and(|s| !s.starts_with('-')) {
                    std::path::PathBuf::from(args.next().unwrap())
                } else {
                    record::default_path()
                        .unwrap_or_else(|| fail("Set HOME or specify --record FILE"))
                });
            }
            "--require-key" => {
                network = true;
                require_key = true;
            }
            "--bind" => {
                network = true;
                bind = Some(
                    args.next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or_else(|| fail(HELP)),
                )
            }
            "--port" => {
                network = true;
                port = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| fail(HELP))
            }
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0)
            }
            _ => fail(HELP),
        }
    }
    if network && mode.is_none() {
        fail(HELP)
    }
    if let Some(file) = path {
        record::start(file).unwrap_or_else(|e| fail(&format!("Cannot record AI statistics: {e}")));
    }
    let hub = Hub::default();
    let worker = hub.clone();
    thread::spawn(move || {
        if mode == Some(true) {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker.run())).is_err() {
                fail("SIA sampling thread panicked. Exiting for service restart.");
            }
        } else {
            worker.run();
        }
    });
    if let Some(headless) = mode {
        let ip = bind.unwrap_or_else(default_lan);
        let listener = TcpListener::bind((ip, port))
            .unwrap_or_else(|e| fail(&format!("Cannot bind {ip}:{port}: {e}")));
        listener.set_nonblocking(true).unwrap();
        let key = if require_key {
            let mut secret = [0u8; 16];
            std::fs::File::open("/dev/urandom")
                .and_then(|mut f| f.read_exact(&mut secret))
                .unwrap_or_else(|_| fail("Cannot generate session key"));
            format!("{:032x}", u128::from_be_bytes(secret))
        } else {
            String::new()
        };
        let suffix = if require_key {
            format!("#{key}")
        } else {
            String::new()
        };
        let port = listener.local_addr().unwrap().port();
        let display = if ip.is_unspecified() && ip.is_ipv4() {
            default_lan()
        } else {
            ip
        };
        eprintln!(
            "SIA viewer http://{}{suffix}",
            std::net::SocketAddr::new(display, port)
        );
        if !ip.is_loopback() {
            if let Some(name) = std::fs::read_to_string("/proc/sys/kernel/hostname")
                .ok()
                .and_then(|h| local_name(&h))
            {
                eprintln!("Or with mDNS http://{name}:{port}{suffix}");
            }
            if require_key {
                eprintln!("Unencrypted HTTP. Keep the link private.")
            } else {
                eprintln!("No authentication. Anyone who can reach this port can view measurements. Use a trusted LAN only.")
            }
        } else if bind.is_none() {
            eprintln!(
                "No private LAN detected. Local access only. Use --bind IP to choose an interface."
            )
        }
        let host = Host {
            supervised: headless,
            hub: hub.clone(),
            key,
            slots: Arc::new(Semaphore::new(4)),
        };
        if headless {
            if record::enabled() {
                STOP_INSTALLED.store(true, std::sync::atomic::Ordering::Relaxed);
                // Signal handlers only set an atomic flag. The active sampler
                // performs the final sync at its next tick, outside signal context.
                unsafe {
                    for sig in [libc::SIGINT, libc::SIGTERM] {
                        libc::signal(sig, request_stop as *const () as libc::sighandler_t);
                    }
                }
            }
            serve(listener, host);
            std::process::exit(0)
        }
        thread::spawn(move || serve(listener, host));
    }
    hub
}

#[test]
fn hostname_is_a_single_local_label() {
    assert_eq!(local_name("Aspirin\n").as_deref(), Some("aspirin.local"));
    assert_eq!(
        local_name("Aspirin.local").as_deref(),
        Some("aspirin.local")
    );
    assert_eq!(local_name("localhost"), None);
    assert_eq!(local_name("bad/name"), None);
}
