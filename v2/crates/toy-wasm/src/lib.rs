//! The toy scene behind a plain C interface, for the native-against-browser digest test.
use std::sync::Mutex;
use toy::State;

static STATE: Mutex<Option<Box<State>>> = Mutex::new(None);
static DIGEST: Mutex<[u8; 32]> = Mutex::new([0; 32]);

#[no_mangle]
pub extern "C" fn toy_init() {
    *STATE.lock().unwrap() = Some(State::new());
}

/// Step `n` ticks with the same command script as the native `toy-digests` binary.
#[no_mangle]
pub extern "C" fn toy_step(n: u32) {
    let mut guard = STATE.lock().unwrap();
    let s = guard.as_mut().unwrap();
    for _ in 0..n {
        let t = s.tick;
        s.step([((t / 50) % 3) as i8 - 1, ((t / 70) % 3) as i8 - 1]);
    }
}

#[no_mangle]
pub extern "C" fn toy_digest() -> *const u8 {
    let mut d = DIGEST.lock().unwrap();
    *d = STATE.lock().unwrap().as_ref().unwrap().digest();
    d.as_ptr()
}

#[no_mangle]
pub extern "C" fn toy_unit_x(i: u32) -> f32 {
    STATE.lock().unwrap().as_ref().unwrap().units[i as usize].pos[0]
}

#[no_mangle]
pub extern "C" fn toy_unit_y(i: u32) -> f32 {
    STATE.lock().unwrap().as_ref().unwrap().units[i as usize].pos[1]
}

#[no_mangle]
pub extern "C" fn toy_unit_alive(i: u32) -> u32 {
    STATE.lock().unwrap().as_ref().unwrap().units[i as usize].alive as u32
}
