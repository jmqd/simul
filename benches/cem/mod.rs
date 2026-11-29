//! Optimizer fixtures shared by the Criterion and instruction-count benchmarks.
#![allow(dead_code, reason = "each benchmark uses a subset of the fixtures")]
#![allow(
    clippy::redundant_pub_crate,
    reason = "crate-wide deny(unreachable_pub) requires pub(crate) inside binary modules"
)]

use rand::rngs::StdRng;
use rand::{RngExt as _, SeedableRng as _};
use simul::experiment::{
    CrossEntropyConfig, CrossEntropyDimension, CrossEntropyOptimizer, CrossEntropySample,
    simulated_annealing_search_with_rng,
};

/// Number of normalized coordinates in the toy objective.
pub(crate) const DIMENSIONS: usize = 5;
/// Candidates in each complete-search CEM generation.
const POPULATION_SIZE: usize = 24;
/// Generations in each complete CEM search.
const GENERATIONS: usize = 20;
/// Objective evaluations allotted to every complete optimizer search.
pub(crate) const SEARCH_EVALUATIONS: usize = POPULATION_SIZE * GENERATIONS;
/// Global optimum around which the bounded toy objective is shaped.
const TARGET: [f64; DIMENSIONS] = [0.08, 0.72, 0.24, 0.81, 0.35];

/// Creates the deterministic optimizer used by overhead and search benchmarks.
pub(crate) fn optimizer(learning_rate: f64) -> CrossEntropyOptimizer<DIMENSIONS> {
    CrossEntropyOptimizer::new(
        CrossEntropyConfig::new([0.5; DIMENSIONS], [0.3; DIMENSIONS])
            .with_dimensions([
                CrossEntropyDimension::Circular,
                CrossEntropyDimension::Linear,
                CrossEntropyDimension::Linear,
                CrossEntropyDimension::Linear,
                CrossEntropyDimension::Linear,
            ])
            .with_minimum_standard_deviation([0.005; DIMENSIONS])
            .with_elite_fraction(0.25)
            .with_learning_rate(learning_rate),
    )
    .unwrap_or_else(|error| panic!("benchmark configuration is invalid: {error}"))
}

/// Multimodal bounded objective with one circular coordinate.
#[inline]
pub(crate) fn objective(point: &[f64; DIMENSIONS]) -> f64 {
    let circular_error = (point[0] - TARGET[0] + 0.5).rem_euclid(1.0) - 0.5;
    let squared_error = point[1..].iter().zip(&TARGET[1..]).fold(
        circular_error * circular_error,
        |sum, (actual, target)| {
            let difference = actual - target;
            difference.mul_add(difference, sum)
        },
    );
    let ripple = (point[1] * 24.0).cos() * (point[3] * 18.0).cos();
    0.03_f64.mul_add(ripple, -squared_error)
}

/// Cheap objective used to expose optimizer overhead in one-generation benchmarks.
#[inline]
pub(crate) fn quadratic_objective(point: &[f64; DIMENSIONS]) -> f64 {
    -point.iter().zip(TARGET).fold(0.0, |sum, (actual, target)| {
        let difference = actual - target;
        difference.mul_add(difference, sum)
    })
}

/// Panics unless the optimizer accepts a scored population.
pub(crate) fn tell(
    optimizer: &mut CrossEntropyOptimizer<DIMENSIONS>,
    samples: &mut [CrossEntropySample<DIMENSIONS>],
) {
    if let Err(error) = optimizer.tell(samples) {
        panic!("benchmark population is invalid: {error}");
    }
}

/// Runs seeded ask/evaluate/tell generations of a compile-time population size.
fn run_generations<const POPULATION: usize>(
    learning_rate: f64,
    generations: usize,
    objective: impl Fn(&[f64; DIMENSIONS]) -> f64,
) -> CrossEntropyOptimizer<DIMENSIONS> {
    let mut optimizer = optimizer(learning_rate);
    let mut rng = StdRng::seed_from_u64(42);
    let mut samples = [CrossEntropySample::new([0.0; DIMENSIONS], f64::NAN); POPULATION];
    for _ in 0..generations {
        for sample in &mut samples {
            sample.point = optimizer.ask(&mut rng);
            sample.score = objective(&sample.point);
        }
        tell(&mut optimizer, &mut samples);
    }
    optimizer
}

/// Executes one ask/evaluate/tell generation of a compile-time population size.
pub(crate) fn cross_entropy_generation<const POPULATION: usize>()
-> CrossEntropyOptimizer<DIMENSIONS> {
    run_generations::<POPULATION>(0.6, 1, quadratic_objective)
}

/// Executes a complete fixed-budget CEM search.
pub(crate) fn cross_entropy_search(learning_rate: f64) -> CrossEntropyOptimizer<DIMENSIONS> {
    run_generations::<POPULATION_SIZE>(learning_rate, GENERATIONS, objective)
}

/// Reflects a normalized linear coordinate at its bounds.
#[inline]
fn reflect(value: f64) -> f64 {
    let reflected = value.rem_euclid(2.0);
    if reflected <= 1.0 {
        reflected
    } else {
        2.0 - reflected
    }
}

/// Executes simulated annealing over the CEM objective and evaluation budget.
pub(crate) fn annealing_search() -> Option<[f64; DIMENSIONS]> {
    let mut rng = StdRng::seed_from_u64(42);
    simulated_annealing_search_with_rng(
        &mut rng,
        |_| [0.5_f64; DIMENSIONS],
        |current, rng| {
            let mut proposal = *current;
            for (dimension, value) in proposal.iter_mut().enumerate() {
                let perturbed = *value + rng.random_range(-0.15..0.15);
                *value = if dimension == 0 {
                    perturbed.rem_euclid(1.0)
                } else {
                    reflect(perturbed)
                };
            }
            proposal
        },
        objective,
        |proposal| 0.2 * 0.01_f64.powf(f64::from(proposal) / SEARCH_EVALUATIONS as f64),
        u32::try_from(SEARCH_EVALUATIONS - 1)
            .unwrap_or_else(|_| panic!("benchmark evaluation budget exceeds u32")),
    )
}
