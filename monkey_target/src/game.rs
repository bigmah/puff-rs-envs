//! One copy of the game: the flying repo's headless build (build-rl/monkey_target.wasm, from
//! its rl/ directory) running on wasmtime. Every copy's state is its wasm memory, so a game
//! is saved by copying that memory and loaded by copying it back.
//!
//! The game reads its files from the disc's directory (assets/files of the flying checkout)
//! through two imports; they are read once, and every copy shares them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use wasmtime::{Caller, Engine, Extern, Instance, Linker, Memory, Module, Store, TypedFunc};

/// What a frame of the round looks like: the game's step while the flight is on
pub const STEP_FLYING: i32 = 11;
/// The A button
pub const PAD_A: i32 = 0x100;

/// Where the game's files are: the flying checkout, beside this repo or wherever FLYING says
pub fn flying_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("FLYING") {
        return PathBuf::from(dir);
    }
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    here.join("../../flying")
}

struct Shared {
    engine: Engine,
    module: Module,
    files: HashMap<String, Arc<Vec<u8>>>,
}

static SHARED: OnceLock<Shared> = OnceLock::new();

fn shared() -> &'static Shared {
    SHARED.get_or_init(|| {
        let flying = flying_dir();
        let wasm = flying.join("build-rl/monkey_target.wasm");
        let assets = flying.join("assets/files");
        if !wasm.exists() {
            crate::fail(&format!(
                "No headless game at {}: build it in the flying checkout (branch rl-env) with\n    make monkey-target-game",
                wasm.display()
            ));
        }
        let mut config = wasmtime::Config::new();
        config.cranelift_opt_level(wasmtime::OptLevel::Speed);
        let engine = Engine::new(&config).unwrap_or_else(|e| crate::fail(&format!("wasmtime: {e}")));
        let module = Module::from_file(&engine, &wasm).unwrap_or_else(|e| crate::fail(&format!("{}: {e}", wasm.display())));
        let mut files = HashMap::new();
        read_dir(&assets, "", &mut files);
        if files.is_empty() {
            crate::fail(&format!("No game files at {}", assets.display()));
        }
        Shared { engine, module, files }
    })
}

/// The disc's files by their path from its root, lower case (the GameCube's file table
/// ignores case)
fn read_dir(dir: &Path, rel: &str, out: &mut HashMap<String, Arc<Vec<u8>>>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let path = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
        if entry.path().is_dir() {
            read_dir(&entry.path(), &path, out);
        } else if let Ok(bytes) = std::fs::read(entry.path()) {
            out.insert(path.to_lowercase(), Arc::new(bytes));
        }
    }
}

/// The host side of a copy: whether its printing is shown
struct Host {
    quiet: bool,
    line: Vec<u8>,
}

fn memory(caller: &mut Caller<'_, Host>) -> Memory {
    match caller.get_export("memory") {
        Some(Extern::Memory(m)) => m,
        _ => panic!("the game has no memory export"),
    }
}

fn c_string(data: &[u8], at: i32) -> String {
    let start = at as u32 as usize;
    let end = data[start..].iter().position(|&b| b == 0).map_or(data.len(), |n| start + n);
    String::from_utf8_lossy(&data[start..end]).to_lowercase()
}

fn linker(engine: &Engine) -> Linker<Host> {
    let mut l = Linker::new(engine);
    l.func_wrap("env", "rl_host_file_size", |mut c: Caller<'_, Host>, path: i32| -> i32 {
        let mem = memory(&mut c);
        let name = c_string(mem.data(&c), path);
        shared().files.get(&name).map_or(-1, |f| f.len() as i32)
    })
    .unwrap();
    l.func_wrap(
        "env",
        "rl_host_file_read",
        |mut c: Caller<'_, Host>, path: i32, offset: i32, dst: i32, len: i32| -> i32 {
            let mem = memory(&mut c);
            let name = c_string(mem.data(&c), path);
            let Some(file) = shared().files.get(&name) else { return -1 };
            let offset = (offset as u32 as usize).min(file.len());
            let n = (len as u32 as usize).min(file.len() - offset);
            let dst = dst as u32 as usize;
            mem.data_mut(&mut c)[dst..dst + n].copy_from_slice(&file[offset..offset + n]);
            n as i32
        },
    )
    .unwrap();
    l.func_wrap("env", "emscripten_notify_memory_growth", |_: i32| {}).unwrap();
    // WASI, the little of it the C library asks for: no environment, and its printing
    l.func_wrap("wasi_snapshot_preview1", "environ_sizes_get", |mut c: Caller<'_, Host>, count: i32, size: i32| -> i32 {
        let mem = memory(&mut c);
        let data = mem.data_mut(&mut c);
        data[count as usize..count as usize + 4].copy_from_slice(&0u32.to_le_bytes());
        data[size as usize..size as usize + 4].copy_from_slice(&0u32.to_le_bytes());
        0
    })
    .unwrap();
    l.func_wrap("wasi_snapshot_preview1", "environ_get", |_: i32, _: i32| -> i32 { 0 }).unwrap();
    l.func_wrap("wasi_snapshot_preview1", "fd_close", |_: i32| -> i32 { 0 }).unwrap();
    l.func_wrap("wasi_snapshot_preview1", "fd_seek", |_: i32, _: i64, _: i32, _: i32| -> i32 { 0 }).unwrap();
    l.func_wrap(
        "wasi_snapshot_preview1",
        "fd_write",
        |mut c: Caller<'_, Host>, _fd: i32, iovs: i32, n: i32, written: i32| -> i32 {
            let mem = memory(&mut c);
            let mut total = 0u32;
            let mut bytes = Vec::new();
            {
                let data = mem.data(&c);
                for i in 0..n as usize {
                    let at = iovs as usize + i * 8;
                    let p = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
                    let len = u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap()) as usize;
                    bytes.extend_from_slice(&data[p..p + len]);
                    total += len as u32;
                }
            }
            let host = c.data_mut();
            if !host.quiet {
                host.line.extend_from_slice(&bytes);
                while let Some(nl) = host.line.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = host.line.drain(..=nl).collect();
                    eprint!("  game: {}", String::from_utf8_lossy(&line));
                }
            }
            mem.data_mut(&mut c)[written as usize..written as usize + 4].copy_from_slice(&total.to_le_bytes());
            0
        },
    )
    .unwrap();
    l
}

/// A saved game: its memory, as 64 KB pages, the ones that are all zeroes left out
pub struct Saved {
    len: usize,
    pages: Vec<(usize, Box<[u8]>)>,
}

const PAGE: usize = 65536;

pub struct Game {
    store: Store<Host>,
    memory: Memory,
    frames: TypedFunc<i32, ()>,
    step: TypedFunc<(i32, i32, i32, i32), i32>,
    info: TypedFunc<i32, i32>,
    flight: TypedFunc<(), i32>,
    fe_state: TypedFunc<(), i32>,
    fe_start: TypedFunc<(i32, i32, i32, i32, i32, i32, i32, i32), ()>,
    courses_clear: TypedFunc<(), ()>,
    courses_add: TypedFunc<i32, i32>,
    seed: TypedFunc<i32, ()>,
    round_frame: TypedFunc<(), i32>,
    raycast: TypedFunc<(f32, f32, f32), i32>,
}

/// A scoring zone of the course: its points and the middle of where it was found
#[derive(Clone, Copy, Debug)]
pub struct Zone {
    pub points: i32,
    pub x: f32,
    pub z: f32,
    /// How many grid points it covered
    pub cells: usize,
}

impl Game {
    /// A new copy, booted to Monkey Target's menu
    pub fn boot(quiet: bool) -> Game {
        let s = shared();
        let mut store = Store::new(&s.engine, Host { quiet, line: Vec::new() });
        let instance: Instance = linker(&s.engine)
            .instantiate(&mut store, &s.module)
            .unwrap_or_else(|e| crate::fail(&format!("the game would not start: {e}")));
        let memory = instance.get_memory(&mut store, "memory").expect("memory");
        macro_rules! f {
            ($name:literal) => {
                instance
                    .get_typed_func(&mut store, $name)
                    .unwrap_or_else(|e| crate::fail(&format!("the game has no {}: {e}", $name)))
            };
        }
        let init: TypedFunc<(), ()> = f!("_initialize");
        let boot: TypedFunc<(), ()> = f!("rl_boot");
        let mut game = Game {
            frames: f!("rl_frames"),
            step: f!("rl_step"),
            info: f!("port_fe_info"),
            flight: f!("rl_flight"),
            fe_state: f!("port_fe_state"),
            fe_start: f!("port_fe_start"),
            courses_clear: f!("port_courses_clear"),
            courses_add: f!("port_courses_add_classic"),
            seed: f!("port_rl_seed"),
            round_frame: f!("port_rl_round_frame"),
            raycast: f!("port_debug_raycast"),
            store,
            memory,
        };
        init.call(&mut game.store, ()).unwrap();
        boot.call(&mut game.store, ()).unwrap();
        for _ in 0..20_000 {
            if game.fe_state.call(&mut game.store, ()).unwrap() == 1 {
                return game;
            }
            game.frames(1);
        }
        crate::fail("the game never reached Monkey Target's menu");
    }

    pub fn frames(&mut self, n: i32) {
        self.frames.call(&mut self.store, n).unwrap();
    }

    /// From the menu: a game of one round on a course (0..2, the game's own three) whose
    /// random numbers start from seed, run to the frame the flight can be steered on.
    /// Returns the frames since the round began.
    pub fn start_round(&mut self, course: i32, seed: u32) -> i32 {
        self.courses_clear.call(&mut self.store, ()).unwrap();
        self.courses_add.call(&mut self.store, course).unwrap();
        self.seed.call(&mut self.store, seed as i32).unwrap();
        self.fe_start.call(&mut self.store, (1, 0, 0, 0, 0, 1, 1, 0)).unwrap();
        for _ in 0..20_000 {
            if self.round_frame.call(&mut self.store, ()).unwrap() >= 1 && self.info(0) == STEP_FLYING {
                return self.round_frame();
            }
            self.frames(1);
        }
        crate::fail("the round never started");
    }

    pub fn round_frame(&mut self) -> i32 {
        self.round_frame.call(&mut self.store, ()).unwrap()
    }

    /// port_fe_info: 0 the step, 4 the score, 16 wings, 17 flags, 18 the ball's state ...
    pub fn info(&mut self, what: i32) -> i32 {
        self.info.call(&mut self.store, what).unwrap()
    }

    /// Up to n frames with the stick at (x, y) and buttons on the first; stops when the
    /// flight ends. Returns the frames run.
    pub fn step(&mut self, buttons: i32, x: i32, y: i32, n: i32) -> i32 {
        self.step.call(&mut self.store, (buttons, x, y, n)).unwrap()
    }

    /// The flight's numbers (rl_flight in rl/rl_api.c)
    pub fn flight(&mut self) -> [f32; 29] {
        let at = self.flight.call(&mut self.store, ()).unwrap() as usize;
        let data = &self.memory.data(&self.store)[at..at + 29 * 4];
        std::array::from_fn(|i| f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap()))
    }

    /// The course's scoring zones as they are now: what lies under a grid of points from
    /// above, by the flags of the triangle hit (the score is in them, as the game reads it)
    pub fn zones(&mut self) -> Vec<Zone> {
        let mut sums: std::collections::BTreeMap<i32, (f64, f64, usize)> = Default::default();
        let step = 10.0;
        let mut z = -3000.0;
        while z <= 500.0 {
            let mut x = -1500.0;
            while x <= 1500.0 {
                let flags = self.raycast.call(&mut self.store, (x, 300.0, z)).unwrap() as u32;
                if flags & 0x8000 != 0 {
                    let points = ((flags & 0x7FFE) >> 1) as i32;
                    let e = sums.entry(points).or_default();
                    e.0 += x as f64;
                    e.1 += z as f64;
                    e.2 += 1;
                }
                x += step;
            }
            z += step;
        }
        sums.into_iter()
            .map(|(points, (sx, sz, n))| Zone { points, x: (sx / n as f64) as f32, z: (sz / n as f64) as f32, cells: n })
            .collect()
    }

    pub fn save(&self) -> Saved {
        let data = self.memory.data(&self.store);
        let pages = data
            .chunks(PAGE)
            .enumerate()
            .filter(|(_, p)| p.iter().any(|&b| b != 0))
            .map(|(i, p)| (i, p.to_vec().into_boxed_slice()))
            .collect();
        Saved { len: data.len(), pages }
    }

    pub fn load(&mut self, saved: &Saved) {
        let have = self.memory.data_size(&self.store);
        if have < saved.len {
            self.memory.grow(&mut self.store, ((saved.len - have) / PAGE) as u64).unwrap();
        }
        let data = self.memory.data_mut(&mut self.store);
        let mut next = 0;
        for (i, page) in &saved.pages {
            data[next..i * PAGE].fill(0);
            data[i * PAGE..i * PAGE + page.len()].copy_from_slice(page);
            next = i * PAGE + page.len();
        }
        data[next..].fill(0);
    }
}
