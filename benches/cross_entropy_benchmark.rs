use std::hint::black_box;

use criterion::measurement::WallTime;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
};
use simul::experiment::{CrossEntropyOptimizer, CrossEntropySample};

mod cem;
use cem::DIMENSIONS;

/// Reusable finite standard-normal quantiles for the caller-supplied sampling path.
const STANDARD_NORMAL_VARIATES: [f64; 16] = [
    -1.534, -1.151, -0.887, -0.674, -0.488, -0.319, -0.157, -0.052, 0.052, 0.157, 0.319, 0.488,
    0.674, 0.887, 1.151, 1.534,
];

/// Returns the best score an optimizer has observed.
fn best_score(optimizer: &CrossEntropyOptimizer<DIMENSIONS>) -> f64 {
    optimizer.best().map_or(f64::NAN, |sample| sample.score)
}

/// Executes one ask/evaluate/tell generation of a compile-time population size.
fn run_generation<const POPULATION: usize>() -> f64 {
    best_score(&cem::cross_entropy_generation::<POPULATION>())
}

/// Executes one generation through the deterministic caller-supplied sampling path.
fn run_callback_generation<const POPULATION: usize>() -> f64 {
    let mut optimizer = cem::optimizer(0.6);
    let mut samples = [CrossEntropySample::new([0.0; DIMENSIONS], f64::NAN); POPULATION];
    let standard_normal_variates = black_box(&STANDARD_NORMAL_VARIATES);
    for (sample_index, sample) in samples.iter_mut().enumerate() {
        let offset = sample_index * DIMENSIONS;
        let point = optimizer.ask_with_standard_normal(|dimension| {
            standard_normal_variates[(offset + dimension) % standard_normal_variates.len()]
        });
        sample.point = match point {
            Ok(point) => point,
            Err(error) => panic!("benchmark standard-normal variate is invalid: {error}"),
        };
        sample.score = cem::quadratic_objective(&sample.point);
    }
    cem::tell(&mut optimizer, &mut samples);
    best_score(&optimizer)
}

/// Executes a complete fixed-budget CEM search.
fn run_cross_entropy_search(learning_rate: f64) -> f64 {
    best_score(&cem::cross_entropy_search(learning_rate))
}

/// Executes simulated annealing over the same objective and evaluation budget.
fn run_annealing_search() -> f64 {
    cem::annealing_search()
        .as_ref()
        .map_or(f64::NAN, cem::objective)
}

/// Registers both one-generation benchmarks for a compile-time population size.
fn bench_generation<const POPULATION: usize>(group: &mut BenchmarkGroup<'_, WallTime>) {
    let population = POPULATION as u64;
    group.throughput(Throughput::Elements(population));
    group.bench_function(
        BenchmarkId::new("ask_quadratic_tell", population),
        |bench| bench.iter(|| black_box(run_generation::<POPULATION>())),
    );
    group.bench_function(
        BenchmarkId::new("ask_callback_quadratic_tell", population),
        |bench| bench.iter(|| black_box(run_callback_generation::<POPULATION>())),
    );
}

/// Measures optimizer overhead independent of simulation cost.
fn cross_entropy_generation_benchmarks(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("cross_entropy_generation");
    bench_generation::<12>(&mut group);
    bench_generation::<24>(&mut group);
    bench_generation::<96>(&mut group);
    bench_generation::<512>(&mut group);
    group.finish();
}

/// Measures complete deterministic optimizer searches at an equal evaluation budget.
fn optimizer_search_benchmarks(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("optimizer_search_480_evaluations");
    group.throughput(Throughput::Elements(cem::SEARCH_EVALUATIONS as u64));
    group.bench_function("cross_entropy_adaptive", |bench| {
        bench.iter(|| black_box(run_cross_entropy_search(0.6)));
    });
    group.bench_function("cross_entropy_fixed_prior", |bench| {
        bench.iter(|| black_box(run_cross_entropy_search(0.0)));
    });
    group.bench_function("simulated_annealing", |bench| {
        bench.iter(|| black_box(run_annealing_search()));
    });
    group.finish();
}

criterion_group!(
    benches,
    cross_entropy_generation_benchmarks,
    optimizer_search_benchmarks
);
criterion_main!(benches);
