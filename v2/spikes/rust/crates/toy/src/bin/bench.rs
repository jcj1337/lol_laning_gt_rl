//! Ticks per second of the toy scene, on one core and on several.
use rayon::prelude::*;
use std::time::Instant;
use toy::State;

const TICKS: u32 = 300_000;

fn run_one() -> (f64, u32, u8) {
    let mut s = State::new();
    let start = Instant::now();
    for t in 0..TICKS {
        s.step([((t / 50) % 3) as i8 - 1, ((t / 70) % 3) as i8 - 1]);
    }
    let secs = start.elapsed().as_secs_f64();
    (TICKS as f64 / secs, s.deaths, s.digest()[0])
}

fn median(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

fn main() {
    run_one();
    let single: Vec<_> = (0..5).map(|_| run_one()).collect();
    let (m, lo, hi) = median(single.iter().map(|r| r.0).collect());
    println!("single core: {m:.0} ticks/s (range {lo:.0} to {hi:.0}), deaths per run {}, digest byte {}", single[0].1, single[0].2);
    assert!(single.iter().all(|r| r.1 == single[0].1 && r.2 == single[0].2 && r.1 > 0));

    for threads in [5usize, 6, 12] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let totals: Vec<f64> = (0..5)
            .map(|_| {
                let start = Instant::now();
                let n: u32 = pool.install(|| (0..threads).into_par_iter().map(|_| { run_one(); TICKS }).sum());
                n as f64 / start.elapsed().as_secs_f64()
            })
            .collect();
        let (m, lo, hi) = median(totals);
        println!("{threads} threads: {m:.0} ticks/s total (range {lo:.0} to {hi:.0}), {:.0} per thread", m / threads as f64);
    }
}
