//! pufferl for Monkey Target (Super Monkey Ball 2), on the flying repo's headless game.
//!
//!     monkey-target train monkey_target [--env.course 1] [...]
//!     monkey-target eval monkey_target latest
//!     monkey-target bench                    frames a second, one game and one per core
//!     monkey-target check runs/monkey_target/course1/best.json
//!                                            replays a run in a fresh game: same score?

mod env;
mod game;

use pufferl::{cli, Envs};

pub fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("bench") => bench(),
        Some("check") => check(args.get(2).map(String::as_str).unwrap_or("runs/monkey_target/course1/best.json")),
        _ => cli::main(Envs::new().add("monkey_target", include_str!("../config/monkey_target.ini"), |config, i| {
            env::MonkeyTarget::new(config, i)
        })),
    }
}

/// Plays a run file's inputs from its seed, as the page will, and says what it scored
fn check(path: &str) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let num = |key: &str| -> i64 {
        let at = text.find(&format!("\"{key}\":")).unwrap_or_else(|| fail(&format!("{path} has no {key}"))) + key.len() + 3;
        let rest = text[at..].trim_start();
        rest[..rest.find(|c: char| c != '-' && !c.is_ascii_digit()).unwrap()].parse().unwrap()
    };
    let inputs: Vec<u32> = {
        let key = text.find("\"inputs\"").unwrap_or_else(|| fail(&format!("{path} has no inputs")));
        let at = text[key..].find('[').unwrap() + key + 1;
        let end = text[at..].find(']').unwrap() + at;
        text[at..end].split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().unwrap()).collect()
    };
    let (course, seed, score, frames) = (num("course"), num("seed") as u32, num("score"), num("frames"));
    let mut g = game::Game::boot(true);
    let at = g.start_round(course as i32, seed);
    // start_round ran the frames before the ball can be steered with untouched pads, as the
    // run's first inputs are: play the rest
    let mut played = 0;
    for &v in &inputs[(at - 1) as usize..] {
        let (buttons, x, y) = ((v & 0xFFFF) as i32, (v >> 16) as u8 as i8 as i32, (v >> 24) as u8 as i8 as i32);
        played += g.step(buttons, x, y, 1);
        if g.info(0) != game::STEP_FLYING {
            break;
        }
    }
    let got = g.info(4);
    println!("{path}: course {} seed {seed}: on file {score} points in {frames} frames; replayed {got} points in {played} frames", course + 1);
    if got as i64 != score || played as i64 != frames {
        fail("the replay differs");
    }
}

/// Frames a second: one game, then one on every core
fn bench() {
    let run = |seconds: f64| -> (u64, f64) {
        let mut g = game::Game::boot(true);
        g.start_round(0, 1);
        let saved = g.save();
        let t = std::time::Instant::now();
        let (mut frames, mut rounds) = (0u64, 0u64);
        let mut rng = 1u32;
        while t.elapsed().as_secs_f64() < seconds {
            // Fly: down the ramp, wings out, a random stick, fold them at a random moment
            let fold = 900 + (rng % 900) as i32;
            let mut r = 0;
            loop {
                rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let a = if r == 280 || r == fold { 0x100 } else { 0 };
                let (x, y) = if r < 280 { (0, 84) } else { (((rng >> 16) % 5) as i32 * 42 - 84, ((rng >> 20) % 5) as i32 * 42 - 84) };
                let n = g.step(a, x, y, 4);
                r += n;
                frames += n as u64;
                if g.info(0) != game::STEP_FLYING || r > 3600 {
                    break;
                }
            }
            rounds += 1;
            let l = std::time::Instant::now();
            g.load(&saved);
            if rounds == 1 {
                eprintln!("a load: {:.2} ms", l.elapsed().as_secs_f64() * 1000.0);
            }
        }
        (frames, rounds as f64 / t.elapsed().as_secs_f64())
    };
    let t = std::time::Instant::now();
    let (frames, rps) = run(5.0);
    println!("one game: {:.0} frames/s, {rps:.1} rounds/s ({:.1} s)", frames as f64 / t.elapsed().as_secs_f64(), t.elapsed().as_secs_f64());
    let cores = std::thread::available_parallelism().map_or(8, |n| n.get());
    let t = std::time::Instant::now();
    let total: u64 = std::thread::scope(|s| {
        let hs: Vec<_> = (0..cores).map(|_| s.spawn(|| run(5.0).0)).collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    println!("{cores} games: {:.0} frames/s", total as f64 / t.elapsed().as_secs_f64());
}
