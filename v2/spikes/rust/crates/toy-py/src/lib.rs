//! S0 batching spike: many toy games stepped from Python on Rust-owned threads.
//!
//! Python allocates NumPy arrays and passes their addresses. Rust writes observations,
//! rewards and flags straight into them with the GIL released. The real bindings will
//! use typed array arguments instead of raw addresses.

use pyo3::prelude::*;
use rayon::prelude::*;
use toy::{State, OBS_LEN};

#[pyclass]
struct Batch {
    games: Vec<Box<State>>,
    limits: Vec<u32>,
    pool: rayon::ThreadPool,
    game_length: u32,
}

struct Raw<T>(*mut T);
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}

#[pymethods]
impl Batch {
    #[new]
    fn new(n_games: usize, threads: usize, game_length: u32) -> PyResult<Self> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        // Stagger the first cut so that games do not all end on the same step.
        let limits = (0..n_games).map(|g| 1 + (g as u32 * 7919) % game_length).collect();
        Ok(Batch { games: (0..n_games).map(|_| State::new()).collect(), limits, pool, game_length })
    }

    #[getter]
    fn obs_len(&self) -> usize {
        OBS_LEN
    }

    /// Advance every game by `k` ticks.
    ///
    /// `actions`: int8, shape (n_games, 2). `obs` and `final_obs`: float32, shape
    /// (n_games, 2, OBS_LEN). `reward`: float32, shape (n_games,). `done`: uint8, shape
    /// (n_games,). When a game is cut, `final_obs` holds its last observation and `obs`
    /// holds the first observation of the new game.
    fn step(&mut self, py: Python<'_>, actions: usize, obs: usize, final_obs: usize, reward: usize, done: usize, k: u32) -> u64 {
        let (actions, obs, final_obs) = (Raw(actions as *mut i8), Raw(obs as *mut f32), Raw(final_obs as *mut f32));
        let (reward, done) = (Raw(reward as *mut f32), Raw(done as *mut u8));
        let game_length = self.game_length;
        let (games, limits, pool) = (&mut self.games, &mut self.limits, &self.pool);
        py.detach(|| {
            pool.install(|| {
                games.par_iter_mut().zip(limits.par_iter_mut()).enumerate().map(|(g, (s, limit))| {
                    let (actions, obs, final_obs, reward, done) = (&actions, &obs, &final_obs, &reward, &done);
                    // Safety: each game writes only its own rows of arrays that Python keeps alive.
                    unsafe {
                        let a = [*actions.0.add(2 * g), *actions.0.add(2 * g + 1)];
                        let before = s.deaths;
                        for _ in 0..k {
                            s.step(a);
                        }
                        *reward.0.add(g) = (s.deaths - before) as f32;
                        let row = |p: *mut f32, team: usize| std::slice::from_raw_parts_mut(p.add((2 * g + team) * OBS_LEN), OBS_LEN);
                        let cut = s.tick >= *limit;
                        *done.0.add(g) = cut as u8;
                        if cut {
                            s.observe(0, row(final_obs.0, 0));
                            s.observe(1, row(final_obs.0, 1));
                            **s = *State::new();
                            *limit = game_length;
                        }
                        s.observe(0, row(obs.0, 0));
                        s.observe(1, row(obs.0, 1));
                    }
                    k as u64
                }).sum()
            })
        })
    }

    fn total_deaths(&self) -> u64 {
        self.games.iter().map(|s| s.deaths as u64).sum()
    }
}

#[pymodule]
fn lanesim_spike(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Batch>()
}
