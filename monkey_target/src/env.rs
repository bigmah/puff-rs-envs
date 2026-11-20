//! Monkey Target: fly the ball off the ramp and land it on the course's targets for the most
//! points, as fast as possible. One env is one copy of the game (game.rs), playing one round
//! of one course again and again.
//!
//! An episode is a round from the frame the ball can first be steered (on the ramp, after
//! the countdown) to the frame the game finishes it: when the ball has come to rest and its
//! points are counted, or it has sunk. Each starts from one of [env] starts saved starts, a
//! round seeded from start_seed + i: the seed is the round's wind (and every other random
//! number), so starts differ in their wind.
//!
//! Actions, every [env] frames_per_step frames: the stick's x and y (five places each, out to
//! the edge a GameCube stick reaches) and the wings, spread or folded. The env presses A (on
//! the step's first frame) when the wings are not as asked and the game would take it: off
//! the ramp, once the ball is in the air, to spread them (the game would take it on the
//! ramp too, where the ball then never takes off); in the air to fold them, which is for
//! good (the ball drops).
//!
//! Reward: the score as it comes (bananas in the air, then the target's points), over
//! [env] score_scale; and when the round scores anything, a bonus for finishing it sooner,
//! time_bonus * (1 - frames / max_frames), worth less than a point, so the fastest flight
//! is only preferred between flights of the same score.
//!
//! Help finding the targets at all, each off with 0. A random flight scores nothing, so the
//! score alone says nothing about where to go:
//!
//!   - [env] progress: each step, progress * (d - d') / 1000 for the ball's coming closer
//!     (across the sea) to the course's best zone. Over a round it adds up to how much closer
//!     the ball ended than it began: where it came down, as the landing bonus below, but paid
//!     as it flies, so a step toward the target is rewarded at once. It changes the
//!     objective, a little (0.2: 0.37 for a flight from the ramp to the target, where the
//!     bullseye is 1.0), and the runs on file are ranked by the game's score alone.
//!   - [env] landing: when a round ends, landing * (1 - d / landing_radius) for coming down
//!     within landing_radius of the course's best zone (d the distance across the sea): the
//!     same, once, at the end.
//!   - [env] approach: potential-based shaping, approach * (gamma * phi(s') - phi(s)), phi
//!     minus the distance to that zone in thousands. It changes no flight's ranking (Ng,
//!     Harada and Russell, 1999), only how soon credit arrives; with poor values early on
//!     it leans toward ending rounds early, which is why it is off by default.
//!
//! The zones are found by looking down at the course (game.rs, zones).
//!
//! Every round's score and length is checked against the best on file, and the best go to
//! runs/monkey_target/course<N>/: best.json (the highest score, and the fastest at it) and
//! score_<S>.json (the fastest round at each score). A run is its seed and the pad on every
//! frame from the round's start: the page replays it (?replay=, flying's rl/ README).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use pufferl::env::{Agents, Config, Env, Log};

use crate::game::{Game, Saved, Zone, PAD_A};

/// Places of the stick on each axis, out to the edge the page's own pad reaches (84 of 127)
const STICK: [i32; 5] = [-84, -42, 0, 42, 84];
/// Ball states (field80_0x154): 1 setup, 2 ramp, 3..4 wings spreading/spread, 5..7 folding
/// and falling, 8..9 rolling to rest, 10..12 done
const BALL_STATES: usize = 13;
/// Player flags that show in the observation
const FLAGS: [u32; 6] = [0x2, 0x8, 0x20, 0x200, 0x800, 0x1000];
pub const OBS: usize = 30 + BALL_STATES;

struct Start {
    seed: u32,
    /// Frames from the round's start to this one
    round_frame: i32,
    saved: Saved,
}

struct Starts {
    course: i32,
    starts: Vec<Start>,
    /// The zone worth the most points
    goal: Zone,
}

static STARTS: OnceLock<Starts> = OnceLock::new();

/// The starts every env shares, made once: a game booted to the menu, then for each seed the
/// round started from there and saved at its first steerable frame
fn starts(course: i32, count: usize, first_seed: u32) -> &'static Starts {
    let s = STARTS.get_or_init(|| {
        let t = std::time::Instant::now();
        let mut game = Game::boot(true);
        let menu = game.save();
        let starts = (0..count)
            .map(|i| {
                game.load(&menu);
                let seed = first_seed.wrapping_add(i as u32);
                let round_frame = game.start_round(course, seed);
                Start { seed, round_frame, saved: game.save() }
            })
            .collect();
        let zones = game.zones();
        let goal = *zones.iter().max_by_key(|z| z.points).unwrap_or_else(|| crate::fail("no scoring zones on the course"));
        eprintln!("monkey_target: {count} starts of course {} saved in {:.1} s", course + 1, t.elapsed().as_secs_f64());
        for z in &zones {
            eprintln!("    zone {:>5} points at x {:>7.1} z {:>8.1} ({} cells)", z.points, z.x, z.z, z.cells);
        }
        Starts { course, starts, goal }
    });
    if s.course != course {
        crate::fail("[env] course must be the same for every env");
    }
    s
}

/// A round flown: its seed and port 1's pad on each frame from the round's start (the pads
/// before the ball can be steered are untouched, zero)
#[derive(Clone)]
pub struct Run {
    pub course: i32,
    pub seed: u32,
    pub score: i32,
    /// Frames from the first steerable one to the round's end
    pub frames: i32,
    pub inputs: Vec<u32>,
}

impl Run {
    pub fn to_json(&self) -> String {
        let inputs: Vec<String> = self.inputs.iter().map(|v| v.to_string()).collect();
        format!(
            "{{\"game\": \"monkey_target\", \"course\": {}, \"seed\": {}, \"score\": {}, \"frames\": {}, \"seconds\": {:.2}, \"inputs\": [{}]}}\n",
            self.course,
            self.seed,
            self.score,
            self.frames,
            self.frames as f64 / 60.0,
            inputs.join(",")
        )
    }
}

/// The best rounds of every env in this process, and where they are written
struct Records {
    dir: PathBuf,
    best: Option<(i32, i32)>,
    by_score: HashMap<i32, i32>,
}

static RECORDS: OnceLock<Mutex<Records>> = OnceLock::new();

fn records(course: i32) -> &'static Mutex<Records> {
    RECORDS.get_or_init(|| {
        let dir = PathBuf::from(format!("runs/monkey_target/course{}", course + 1));
        let _ = std::fs::create_dir_all(&dir);
        // What is on file already: a new run has to beat it
        let mut best = None;
        let mut by_score = HashMap::new();
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for e in entries.flatten() {
                let Ok(text) = std::fs::read_to_string(e.path()) else { continue };
                let (Some(score), Some(frames)) = (json_int(&text, "score"), json_int(&text, "frames")) else { continue };
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with("score_") {
                    by_score.insert(score, frames);
                }
                if better((score, frames), best) {
                    best = Some((score, frames));
                }
            }
        }
        Mutex::new(Records { dir, best, by_score })
    })
}

fn json_int(text: &str, key: &str) -> Option<i32> {
    let at = text.find(&format!("\"{key}\":"))? + key.len() + 3;
    let rest = text[at..].trim_start();
    let end = rest.find(|c: char| c != '-' && !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// Higher score first, then fewer frames
fn better(a: (i32, i32), b: Option<(i32, i32)>) -> bool {
    match b {
        None => true,
        Some(b) => a.0 > b.0 || (a.0 == b.0 && a.1 < b.1),
    }
}

fn record(run: &Run) {
    let mut r = records(run.course).lock().unwrap();
    let key = (run.score, run.frames);
    if r.by_score.get(&run.score).is_none_or(|&f| run.frames < f) {
        r.by_score.insert(run.score, run.frames);
        let _ = std::fs::write(r.dir.join(format!("score_{}.json", run.score)), run.to_json());
    }
    if better(key, r.best) {
        r.best = Some(key);
        let _ = std::fs::write(r.dir.join("best.json"), run.to_json());
        eprintln!(
            "monkey_target: best round now {} points in {} frames ({:.2} s), seed {}",
            run.score,
            run.frames,
            run.frames as f64 / 60.0,
            run.seed
        );
    }
}

pub struct MonkeyTarget {
    game: Game,
    starts: &'static Starts,
    course: i32,
    frames_per_step: i32,
    max_frames: i32,
    score_scale: f32,
    time_bonus: f32,
    approach: f32,
    gamma: f32,
    landing: f32,
    landing_radius: f32,
    progress: f32,
    /// The ball's distance to the best zone after the last step
    distance: f32,
    /// The episode's potential (shaping) and its true return so far
    phi: f32,
    ret: f64,
    rng: u64,
    /// This episode: its start, frames, score so far and inputs
    start: usize,
    frames: i32,
    score: i32,
    inputs: Vec<u32>,
    log: Log,
}

impl MonkeyTarget {
    pub fn new(config: &Config, index: usize) -> Self {
        let course = config.num_or("course", 1.0) as i32 - 1;
        if !(0..3).contains(&course) {
            crate::fail("[env] course is 1, 2 or 3 (the game's own courses)");
        }
        let count = config.num_or("starts", 32.0).max(1.0) as usize;
        let first_seed = config.num_or("start_seed", 1.0) as u32;
        let starts = starts(course, count, first_seed);
        let mut game = Game::boot(true);
        game.load(&starts.starts[0].saved);
        Self {
            game,
            starts,
            course,
            frames_per_step: config.num_or("frames_per_step", 6.0).max(1.0) as i32,
            max_frames: config.num_or("max_frames", 3600.0) as i32,
            score_scale: config.num_or("score_scale", 1000.0) as f32,
            time_bonus: config.num_or("time_bonus", 0.0005) as f32,
            approach: config.num_or("approach", 0.0) as f32,
            landing: config.num_or("landing", 0.0) as f32,
            progress: config.num_or("progress", 0.2) as f32,
            distance: 0.0,
            landing_radius: config.num_or("landing_radius", 2000.0) as f32,
            gamma: config.num_or("gamma", 0.999) as f32,
            phi: 0.0,
            ret: 0.0,
            rng: (index as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            start: 0,
            frames: 0,
            score: 0,
            inputs: Vec::new(),
            log: Log::default(),
        }
    }

    fn next(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn begin(&mut self, obs: &mut [f32]) {
        self.start = (self.next() % self.starts.starts.len() as u64) as usize;
        let start = &self.starts.starts[self.start];
        self.game.load(&start.saved);
        self.frames = 0;
        self.score = self.game.info(4);
        self.inputs.clear();
        // The pads read before the ball could be steered: untouched
        self.inputs.resize((start.round_frame - 1).max(0) as usize, 0);
        self.ret = 0.0;
        self.observe(obs);
        self.phi = self.potential();
        self.distance = -self.phi * 1000.0;
    }

    /// Minus the distance across the sea from the ball to the best zone, in thousands
    fn potential(&mut self) -> f32 {
        let f = self.game.flight();
        let g = self.starts.goal;
        -((f[0] - g.x).powi(2) + (f[2] - g.z).powi(2)).sqrt() / 1000.0
    }

    fn observe(&mut self, obs: &mut [f32]) {
        let f = self.game.flight();
        let ball_state = self.game.info(18).clamp(0, BALL_STATES as i32 - 1) as usize;
        let flags = f[10] as u32;
        let angle = f[27] * std::f32::consts::PI / 32768.0;
        let head = [
            f[0] / 500.0,
            (f[1] - 50.0) / 100.0,
            f[2] / 1000.0,
            f[3] * 2.0,
            f[4] * 2.0,
            f[5] * 2.0,
            f[6] * 20.0,
            f[7] * 20.0,
            f[8] * 20.0,
            f[9] / 20.0,
            f[12] * 20.0,
            f[13],
            f[18] / 120.0,
            f[19] / 120.0,
            f[22],
            f[25],
            f[26],
            angle.sin(),
            angle.cos(),
            self.frames as f32 / self.max_frames as f32,
            self.score as f32 / self.score_scale,
            (self.starts.goal.x - f[0]) / 500.0,
            (self.starts.goal.z - f[2]) / 1000.0,
            ((self.starts.goal.x - f[0]).powi(2) + (self.starts.goal.z - f[2]).powi(2)).sqrt() / 1000.0,
        ];
        obs[..head.len()].copy_from_slice(&head);
        for (i, bit) in FLAGS.iter().enumerate() {
            obs[head.len() + i] = if flags & bit != 0 { 1.0 } else { 0.0 };
        }
        let states = &mut obs[head.len() + FLAGS.len()..];
        states.fill(0.0);
        states[ball_state] = 1.0;
        for v in obs.iter_mut() {
            *v = v.clamp(-10.0, 10.0);
        }
    }
}

impl Env for MonkeyTarget {
    type Obs = f32;

    fn obs_size(&self) -> usize {
        OBS
    }

    fn act_sizes(&self) -> Vec<usize> {
        vec![STICK.len(), STICK.len(), 2]
    }

    fn reset(&mut self, mut agents: Agents<'_, f32>) {
        self.begin(agents.observation(0));
    }

    fn step(&mut self, mut agents: Agents<'_, f32>) {
        let x = STICK[agents.action(0, 0)];
        let y = STICK[agents.action(0, 1)];
        // The wings as asked: A when they are not, and the game would take it (on the ramp or
        // in the air, ball state 2, to spread them; spread, state 4, to fold them)
        // Spreading them is only asked for off the ground: the game takes it on the ramp too,
        // once the ball rolls, and there it never takes off.
        let spread = agents.action(0, 2) == 1;
        let grounded = self.game.flight()[28] != 0.0;
        let a = match self.game.info(18) {
            2 if spread && !grounded => PAD_A,
            4 if !spread => PAD_A,
            _ => 0,
        };
        let n = self.frames_per_step.min(self.max_frames - self.frames).max(1);
        let ran = self.game.step(a, x, y, n);
        for i in 0..ran {
            let buttons = if i == 0 { a as u32 } else { 0 };
            self.inputs.push(buttons | ((x as u8 as u32) << 16) | ((y as u8 as u32) << 24));
        }
        self.frames += ran;
        let score = self.game.info(4);
        let mut reward = (score - self.score) as f32 / self.score_scale;
        self.score = score;
        let finished = self.game.info(0) != crate::game::STEP_FLYING;
        let over = finished || self.frames >= self.max_frames;
        if finished && score > 0 {
            reward += self.time_bonus * (1.0 - self.frames as f32 / self.max_frames as f32).max(0.0);
        }
        self.ret += reward as f64;
        // The distance across the sea to the best zone: where the ball came down, at the end
        let distance = -self.potential() * 1000.0;
        reward += self.progress * (self.distance - distance) / 1000.0;
        self.distance = distance;
        if finished && self.landing > 0.0 {
            reward += self.landing * (1.0 - distance / self.landing_radius).max(0.0);
        }
        // Shaping: the potential is zero once the round is over
        let phi = if over { 0.0 } else { self.potential() };
        reward += self.approach * (self.gamma * phi - self.phi);
        self.phi = phi;
        if over {
            agents.terminals[0] = 1.0;
            agents.rewards[0] = reward;
            if finished {
                record(&Run {
                    course: self.course,
                    seed: self.starts.starts[self.start].seed,
                    score,
                    frames: self.frames,
                    inputs: std::mem::take(&mut self.inputs),
                });
            }
            let ret = self.ret;
            self.log.episode(&[
                ("score", score as f64),
                ("perf", if score >= 100 { 1.0 } else { 0.0 }),
                ("finished", if finished { 1.0 } else { 0.0 }),
                ("seconds", self.frames as f64 / 60.0),
                ("distance", distance as f64),
                ("episode_return", ret),
                ("episode_length", self.frames as f64 / self.frames_per_step as f64),
            ]);
            self.begin(agents.observation(0));
            return;
        }
        agents.rewards[0] = reward;
        self.observe(agents.observation(0));
    }

    fn log(&mut self) -> &mut Log {
        &mut self.log
    }
}
