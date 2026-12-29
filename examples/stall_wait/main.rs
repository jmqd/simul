//! How long will you wait for a toilet stall?
//!
//! Combines published stall-time measurements with what you can see: the number
//! of stalls and the people ahead of you. A long line can mean that many people
//! came or that this washroom is slow, so the line also updates the estimate of
//! how long people take here. `README.md` lists the data and the assumptions.
//!
//! Run `cargo run --release --features parallel --example stall_wait -- --help`
//! for the options.
#![allow(
    clippy::redundant_pub_crate,
    reason = "crate-wide deny(unreachable_pub) requires pub(crate) inside binary modules"
)]

mod config;
mod model;
mod usage;

use std::error::Error;
use std::process::ExitCode;

use config::{Request, Table, View};
use model::{LOAD_PRIOR, Match, Scene, estimate};

/// Standard normal quantile that bounds the central 80%.
const Z_80: f64 = 1.2816;
/// Effective matching washrooms per estimate; puts the typical wait within
/// about 3% of its converged value.
const MATCHES: f64 = 2_000.0;
/// Line lengths compared by `--sweep`.
const SWEEP: [u32; 7] = [0, 1, 2, 3, 5, 10, 20];

/// Parses the command line, runs it, and reports any error on stderr.
fn main() -> ExitCode {
    match config::parse(std::env::args().skip(1)).and_then(|request| {
        request.map_or_else(
            || {
                println!("{}", config::HELP);
                Ok(())
            },
            |request| run(&request),
        )
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Prints the requested view.
fn run(request: &Request) -> Result<(), Box<dyn Error>> {
    match request.view {
        View::OneLine => {
            println!("Stalls: {}", request.title);
            report(&request.scene, request.seed)
        }
        View::Sweep => {
            println!("Stalls: {}", request.title);
            sweep(request.scene, request.seed)
        }
        View::Tsv(table) => tsv(table, request.scene, request.seed),
    }
}

/// Prints one table as tab-separated values.
fn tsv(table: Table, scene: Scene, seed: u64) -> Result<(), Box<dyn Error>> {
    let time = scene.profile.time;

    match table {
        Table::Stays => {
            println!("secs\tpercent_per_15_secs");

            for secs in (5..=900).step_by(5).map(f64::from) {
                println!("{secs}\t{:.4}", 100.0 * 15.0 * time.density(secs));
            }
        }
        Table::Mean => {
            let mean = time.mean_secs();
            let spread = (Z_80 * scene.profile.site_sd).exp();
            println!("mean\tlow\thigh");
            println!("{mean:.1}\t{:.1}\t{:.1}", mean / spread, mean * spread);
        }
        Table::Wait => {
            println!("ahead\tlow\ttypical\thigh");

            for ahead in SWEEP {
                let estimate = estimate(&Scene { ahead, ..scene }, seed, MATCHES)?;
                let [low, typical, high] =
                    [0.1, 0.5, 0.9].map(|p| estimate.quantile(p, |m| m.wait_secs));
                println!("{ahead}\t{low}\t{typical}\t{high}");
            }
        }
    }

    Ok(())
}

/// Seconds as minutes and seconds.
fn clock(secs: f64) -> String {
    let secs = secs.round();
    format!("{:.0}:{:02.0}", (secs / 60.0).floor(), secs % 60.0)
}

/// The wait if every stay took the published mean.
fn rule_of_thumb(scene: &Scene) -> f64 {
    f64::from(scene.ahead + 1) * (scene.profile.time.mean_secs() + scene.turnover_secs)
        / f64::from(scene.stalls)
}

/// Answers for one line length.
fn report(scene: &Scene, seed: u64) -> Result<(), Box<dyn Error>> {
    let estimate = estimate(scene, seed, MATCHES)?;
    let wait = |p| clock(estimate.quantile(p, |m: &Match| m.wait_secs));
    println!(
        "{} stalls, all taken; {} ahead of you\n",
        scene.stalls, scene.ahead
    );
    println!("Your wait (min:sec)");
    println!("  typical        {}", wait(0.5));
    println!("  80% of cases   {} to {}", wait(0.1), wait(0.9));
    println!(
        "  over 5 min     {:.0}%",
        100.0 * estimate.chance_over(300.0)
    );
    println!(
        "  over 10 min    {:.0}%",
        100.0 * estimate.chance_over(600.0)
    );
    println!("  rule of thumb  {}\n", clock(rule_of_thumb(scene)));

    let mean = scene.profile.time.mean_secs();
    let (load, load_sd) = LOAD_PRIOR;
    let per_min = 60.0 * f64::from(scene.stalls) / mean;
    println!("What the line tells you       before (80% range)    after (80% range)");
    let row = |label: &str, prior: f64, sd: f64, value: &dyn Fn(&Match) -> f64, digits: usize| {
        let spread = (Z_80 * sd).exp();
        let cell = |middle: f64, low: f64, high: f64| {
            format!("{middle:.digits$} ({low:.digits$}-{high:.digits$})")
        };
        println!(
            "  {label:<28}{:<22}{}",
            cell(prior, prior / spread, prior * spread),
            cell(
                estimate.quantile(0.5, value),
                estimate.quantile(0.1, value),
                estimate.quantile(0.9, value)
            ),
        );
    };
    row(
        "mean stall time here, sec",
        mean,
        scene.profile.site_sd,
        &|m| m.slowness * mean,
        0,
    );
    row(
        "arrivals per minute",
        load * per_min,
        load_sd,
        &|m| m.load * per_min,
        1,
    );
    println!(
        "\n{:.0} effective matches among {} simulated washrooms",
        estimate.effective_matches(),
        estimate.simulated()
    );

    Ok(())
}

/// Shows how the answer moves with the length of the line.
fn sweep(scene: Scene, seed: u64) -> Result<(), Box<dyn Error>> {
    println!("{} stalls, all taken\n", scene.stalls);
    println!("ahead  typical wait  80% of cases     rule of thumb  mean stall time here");
    let mean = scene.profile.time.mean_secs();

    for ahead in SWEEP {
        let scene = Scene { ahead, ..scene };
        let estimate = estimate(&scene, seed, MATCHES)?;
        let wait = |p| clock(estimate.quantile(p, |m| m.wait_secs));
        println!(
            "{ahead:>5}  {:>12}  {:<15}  {:>13}  {:.0} s, was {mean:.0} s",
            wait(0.5),
            format!("{} to {}", wait(0.1), wait(0.9)),
            clock(rule_of_thumb(&scene)),
            estimate.quantile(0.5, |m| m.slowness * mean),
        );
    }

    Ok(())
}
