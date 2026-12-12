//! Print a state digest every 100 ticks for 30,000 ticks, with a fixed command script.
use toy::State;

fn main() {
    let mut s = State::new();
    for t in 0..30_000u32 {
        s.step([((t / 50) % 3) as i8 - 1, ((t / 70) % 3) as i8 - 1]);
        if (t + 1) % 100 == 0 {
            println!("{}", s.digest().iter().map(|b| format!("{b:02x}")).collect::<String>());
        }
    }
    eprintln!("deaths {} shots {} hits {}", s.deaths, s.shots, s.hits);
}
