//! P0 acceptance re-run entry point (doc ch. 23, re-run 2026-12-07):
//! replays the scripted P0 suite on current state, adds the robot-slice
//! determinization trial (5 probabilistic runs, then the compiled macro),
//! and prints the report with the 2026-11-14 baseline comparison.
//! Deterministic, no model, no clock, no I/O. Exit 0 when the whole
//! re-run passes, 1 otherwise.
//!
//!     cargo run --bin p0_acceptance

use loom::validation::run_p0_rerun;

fn main() {
    let report = run_p0_rerun();
    println!("{}", report.render());
    std::process::exit(if report.verdict() { 0 } else { 1 });
}
