//! Cross-entropy optimization over bounded, normalized vectors.

use std::cmp::Ordering;
use std::f64::consts::TAU;
use std::fmt;

use rand::{Rng, RngExt as _};
use rand_distr::StandardNormal;

use super::ObjectiveScore;

/// Largest population for which full sorting beats generic selection overhead.
const FULL_SORT_POPULATION_THRESHOLD: usize = 12;

/// Geometry used by one normalized search dimension.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CrossEntropyDimension {
    /// A bounded coordinate reflected at zero and one.
    #[default]
    Linear,
    /// A periodic coordinate wrapped at zero and one.
    Circular,
}

/// Configuration for a diagonal Gaussian cross-entropy optimizer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossEntropyConfig<const N: usize> {
    /// Initial center of the search distribution.
    initial_mean: [f64; N],
    /// Initial standard deviation of each search dimension.
    initial_standard_deviation: [f64; N],
    /// Lower bound on each standard deviation.
    minimum_standard_deviation: [f64; N],
    /// Geometry of each search dimension.
    dimensions: [CrossEntropyDimension; N],
    /// Fraction of valid samples used to update the distribution.
    elite_fraction: f64,
    /// Weight assigned to elite statistics during an update.
    learning_rate: f64,
}

impl<const N: usize> CrossEntropyConfig<N> {
    /// Creates a configuration with linear dimensions, a 10% elite fraction,
    /// a 0.7 learning rate, and standard-deviation floors of `1e-6`.
    #[must_use]
    pub const fn new(initial_mean: [f64; N], initial_standard_deviation: [f64; N]) -> Self {
        Self {
            initial_mean,
            initial_standard_deviation,
            minimum_standard_deviation: [1.0e-6; N],
            dimensions: [CrossEntropyDimension::Linear; N],
            elite_fraction: 0.1,
            learning_rate: 0.7,
        }
    }

    /// Sets the geometry of every search dimension (default: all
    /// [`CrossEntropyDimension::Linear`]).
    ///
    /// A [`CrossEntropyDimension::Circular`] initial mean must lie in `[0, 1)`.
    #[must_use]
    pub const fn with_dimensions(mut self, dimensions: [CrossEntropyDimension; N]) -> Self {
        self.dimensions = dimensions;
        self
    }

    /// Sets the lower bound on each standard deviation (default: `1e-6`).
    ///
    /// Each floor must be finite, positive, and at most the corresponding
    /// initial standard deviation; checked by [`CrossEntropyOptimizer::new`].
    #[must_use]
    pub const fn with_minimum_standard_deviation(
        mut self,
        minimum_standard_deviation: [f64; N],
    ) -> Self {
        self.minimum_standard_deviation = minimum_standard_deviation;
        self
    }

    /// Sets the fraction of non-NaN samples treated as elites.
    ///
    /// The elite count is `ceil(valid_samples * elite_fraction)`, read as a
    /// decimal fraction: a product within a few ulps of an integer counts as
    /// that integer, so 0.07 of 100 samples selects 7, not 8. The count is
    /// always at least one when a population contains a valid sample.
    #[must_use]
    pub const fn with_elite_fraction(mut self, elite_fraction: f64) -> Self {
        self.elite_fraction = elite_fraction;
        self
    }

    /// Sets the weight assigned to elite statistics during each update.
    ///
    /// Zero keeps the proposal distribution fixed while still tracking the
    /// best sample. One replaces the distribution with the elite statistics.
    #[must_use]
    pub const fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }
}

/// A normalized point and its objective score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossEntropySample<const N: usize> {
    /// Point in the normalized search space.
    pub point: [f64; N],
    /// Objective score to maximize. NaN scores are ignored.
    pub score: ObjectiveScore,
}

impl<const N: usize> CrossEntropySample<N> {
    /// Creates a scored sample.
    #[must_use]
    pub const fn new(point: [f64; N], score: ObjectiveScore) -> Self {
        Self { point, score }
    }
}

/// Summary of one successful cross-entropy distribution update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossEntropyUpdate {
    /// One-based number of completed updates.
    pub generation: u64,
    /// Number of samples with non-NaN scores.
    pub valid_samples: usize,
    /// Number of samples used to fit the distribution.
    pub elite_samples: usize,
    /// Highest score in this population.
    pub generation_best_score: ObjectiveScore,
    /// Highest score observed across all populations.
    pub best_score: ObjectiveScore,
}

/// Invalid cross-entropy configuration or population data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CrossEntropyError {
    /// A zero-dimensional optimizer was requested.
    EmptySearchSpace,
    /// An initial mean was non-finite or outside its normalized domain.
    InvalidInitialMean {
        /// Index of the invalid dimension.
        dimension: usize,
    },
    /// An initial standard deviation was not finite and positive.
    InvalidInitialStandardDeviation {
        /// Index of the invalid dimension.
        dimension: usize,
    },
    /// A minimum standard deviation was not finite and positive.
    InvalidMinimumStandardDeviation {
        /// Index of the invalid dimension.
        dimension: usize,
    },
    /// A standard-deviation floor exceeded its initial value.
    MinimumStandardDeviationExceedsInitial {
        /// Index of the invalid dimension.
        dimension: usize,
    },
    /// The elite fraction was not finite and in `(0, 1]`.
    InvalidEliteFraction,
    /// The learning rate was not finite and in `[0, 1]`.
    InvalidLearningRate,
    /// A scored point contained an invalid normalized coordinate.
    InvalidSamplePoint {
        /// Index of the sample in the supplied population.
        sample: usize,
        /// Index of the invalid dimension.
        dimension: usize,
    },
    /// A caller-provided standard-normal value was non-finite.
    InvalidStandardNormal {
        /// Index of the dimension being sampled.
        dimension: usize,
    },
}

impl fmt::Display for CrossEntropyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySearchSpace => formatter.write_str("the search space has no dimensions"),
            Self::InvalidInitialMean { dimension } => {
                write!(
                    formatter,
                    "initial mean for dimension {dimension} is invalid"
                )
            }
            Self::InvalidInitialStandardDeviation { dimension } => write!(
                formatter,
                "initial standard deviation for dimension {dimension} is invalid"
            ),
            Self::InvalidMinimumStandardDeviation { dimension } => write!(
                formatter,
                "minimum standard deviation for dimension {dimension} is invalid"
            ),
            Self::MinimumStandardDeviationExceedsInitial { dimension } => write!(
                formatter,
                "minimum standard deviation exceeds the initial value for dimension {dimension}"
            ),
            Self::InvalidEliteFraction => formatter.write_str("elite fraction is invalid"),
            Self::InvalidLearningRate => formatter.write_str("learning rate is invalid"),
            Self::InvalidSamplePoint { sample, dimension } => write!(
                formatter,
                "sample {sample} has an invalid coordinate in dimension {dimension}"
            ),
            Self::InvalidStandardNormal { dimension } => write!(
                formatter,
                "standard-normal value for dimension {dimension} is invalid"
            ),
        }
    }
}

impl std::error::Error for CrossEntropyError {}

/// Ask/tell diagonal Gaussian cross-entropy optimizer.
///
/// Points occupy normalized coordinates. Linear dimensions are reflected at
/// `[0, 1]`; circular dimensions are wrapped to `[0, 1)`. [`Self::ask`] draws
/// proposals, while [`Self::tell`] fits the distribution to the highest-scoring
/// fraction of a population. The optimizer neither evaluates objectives nor
/// allocates storage for a population, allowing callers to batch, parallelize,
/// and replicate evaluations as their domain requires.
///
/// ```
/// use simul::experiment::{
///     CrossEntropyConfig, CrossEntropyOptimizer, CrossEntropySample, MasterSeed, SeedDeriver,
/// };
///
/// let config = CrossEntropyConfig::new([0.5], [0.25]).with_elite_fraction(0.25);
/// let mut optimizer = CrossEntropyOptimizer::new(config)?;
/// let mut rng = SeedDeriver::new(MasterSeed::from_u64(1)).proposal_seed(0).rng();
/// let mut samples = [CrossEntropySample::new([0.0], f64::NAN); 16];
/// for _ in 0..8 {
///     for sample in &mut samples {
///         sample.point = optimizer.ask(&mut rng);
///         sample.score = -(sample.point[0] - 0.8).powi(2);
///     }
///     optimizer.tell(&mut samples)?;
/// }
/// assert!((optimizer.best().expect("scored samples").point[0] - 0.8).abs() < 0.05);
/// # Ok::<(), simul::experiment::CrossEntropyError>(())
/// ```
#[derive(Clone, Debug)]
pub struct CrossEntropyOptimizer<const N: usize> {
    /// Current distribution center.
    mean: [f64; N],
    /// Current marginal standard deviations.
    standard_deviation: [f64; N],
    /// Lower bounds on marginal standard deviations.
    minimum_standard_deviation: [f64; N],
    /// Geometry of each dimension.
    dimensions: [CrossEntropyDimension; N],
    /// Fraction of valid samples used for fitting.
    elite_fraction: f64,
    /// Weight assigned to newly fitted statistics.
    learning_rate: f64,
    /// Number of successful updates.
    generation: u64,
    /// Best sample observed so far.
    best: Option<CrossEntropySample<N>>,
}

impl<const N: usize> CrossEntropyOptimizer<N> {
    /// Creates an optimizer after validating its configuration.
    ///
    /// # Errors
    ///
    /// Returns the first [`CrossEntropyError`] found, checking in this order:
    /// an empty search space, the elite fraction, the learning rate, then each
    /// dimension in index order (mean, standard deviation, floor, and floor
    /// against the initial standard deviation).
    pub fn new(config: CrossEntropyConfig<N>) -> Result<Self, CrossEntropyError> {
        validate_config(&config)?;
        Ok(Self {
            mean: config.initial_mean,
            standard_deviation: config.initial_standard_deviation,
            minimum_standard_deviation: config.minimum_standard_deviation,
            dimensions: config.dimensions,
            elite_fraction: config.elite_fraction,
            learning_rate: config.learning_rate,
            generation: 0,
            best: None,
        })
    }

    /// Draws one point using independent standard-normal variates from `rng`.
    #[must_use]
    #[inline]
    pub fn ask<Random>(&self, rng: &mut Random) -> [f64; N]
    where
        Random: Rng + ?Sized,
    {
        self.sample_unchecked(|_| rng.sample::<f64, _>(StandardNormal))
    }

    /// Fills a caller-owned slice with proposals from the current distribution.
    ///
    /// Draws the same points, in order, as calling [`Self::ask`] once per slot.
    #[inline]
    pub fn ask_into<Random>(&self, rng: &mut Random, points: &mut [[f64; N]])
    where
        Random: Rng + ?Sized,
    {
        for point in points {
            *point = self.ask(rng);
        }
    }

    /// Draws one point from caller-provided standard-normal variates.
    ///
    /// The callback receives the dimension index. This is useful when random
    /// values are derived from stable candidate and coordinate identifiers.
    ///
    /// # Errors
    ///
    /// Returns [`CrossEntropyError::InvalidStandardNormal`] when the callback
    /// supplies a non-finite value.
    pub fn ask_with_standard_normal(
        &self,
        mut standard_normal: impl FnMut(usize) -> f64,
    ) -> Result<[f64; N], CrossEntropyError> {
        let mut invalid_dimension = N;
        let point = self.sample_unchecked(|dimension| {
            let value = standard_normal(dimension);
            let candidate = if value.is_finite() { N } else { dimension };
            invalid_dimension = invalid_dimension.min(candidate);
            value
        });
        if invalid_dimension == N {
            Ok(point)
        } else {
            Err(CrossEntropyError::InvalidStandardNormal {
                dimension: invalid_dimension,
            })
        }
    }

    /// Updates the proposal distribution from scored samples.
    ///
    /// This maximizes `score`, ignores NaN scores, and accepts infinite scores.
    /// Every coordinate belonging to a non-NaN score must be normalized for its
    /// dimension. Samples are reordered in place so the elite subset precedes
    /// the rest of the population without an internal allocation. Elites are
    /// ordered best first, with equal scores ordered by point, so the update
    /// does not depend on input order or on where NaN samples sit; the order
    /// of the rest is unspecified. If no score is usable, this returns
    /// `Ok(None)` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`CrossEntropyError::InvalidSamplePoint`] before mutation when
    /// a non-NaN score is paired with an invalid normalized coordinate.
    pub fn tell(
        &mut self,
        samples: &mut [CrossEntropySample<N>],
    ) -> Result<Option<CrossEntropyUpdate>, CrossEntropyError> {
        let valid_samples = validate_samples(samples, &self.dimensions)?;
        if valid_samples == 0 {
            return Ok(None);
        }

        let elite_samples = elite_count(valid_samples, self.elite_fraction);
        select_and_order_elites(samples, valid_samples, elite_samples);
        let elites = &samples[..elite_samples];
        let generation_best = elites[0];
        let best = match self.best {
            Some(best) if best.score > generation_best.score => best,
            _ => generation_best,
        };
        self.best = Some(best);

        self.fit(elites);
        self.generation += 1;
        Ok(Some(CrossEntropyUpdate {
            generation: self.generation,
            valid_samples,
            elite_samples,
            generation_best_score: generation_best.score,
            best_score: best.score,
        }))
    }

    /// Returns the current distribution center.
    #[must_use]
    pub const fn mean(&self) -> &[f64; N] {
        &self.mean
    }

    /// Returns the current marginal standard deviations, never below the
    /// configured minimum floor.
    #[must_use]
    pub const fn standard_deviation(&self) -> &[f64; N] {
        &self.standard_deviation
    }

    /// Returns the number of successful distribution updates (starts at `0`).
    ///
    /// A [`Self::tell`] containing only NaN scores returns `Ok(None)` without
    /// incrementing the generation.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the highest-scoring sample observed so far, or `None` until a
    /// [`Self::tell`] includes a non-NaN score.
    ///
    /// An equal score from a later generation replaces the stored best.
    #[must_use]
    pub const fn best(&self) -> Option<&CrossEntropySample<N>> {
        self.best.as_ref()
    }

    /// Samples all dimensions without validating the standard-normal values.
    #[inline]
    fn sample_unchecked(&self, mut standard_normal: impl FnMut(usize) -> f64) -> [f64; N] {
        std::array::from_fn(|dimension| {
            let normal = standard_normal(dimension);
            let mean = self.mean[dimension];
            let value = self.standard_deviation[dimension].mul_add(normal, mean);
            let geometry = self.dimensions[dimension];
            if valid_coordinate(value, geometry) {
                value
            } else {
                project_out_of_domain(value, normal, mean, geometry)
            }
        })
    }

    /// Fits and smooths distribution parameters using `elites`.
    #[allow(clippy::suboptimal_flops)]
    fn fit(&mut self, elites: &[CrossEntropySample<N>]) {
        if self.learning_rate <= 0.0 {
            return;
        }
        let inverse_elite_count = 1.0 / elites.len() as f64;
        let retained_weight = 1.0 - self.learning_rate;

        let mut linear_sums = [-0.0_f64; N];
        for sample in elites {
            for dimension in 0..N {
                linear_sums[dimension] += sample.point[dimension];
            }
        }
        let mut elite_means = [0.0_f64; N];
        for dimension in 0..N {
            elite_means[dimension] = match self.dimensions[dimension] {
                CrossEntropyDimension::Linear => linear_sums[dimension] * inverse_elite_count,
                CrossEntropyDimension::Circular => {
                    circular_mean(elites, dimension, self.mean[dimension])
                }
            };
        }

        let mut sum_sq = [-0.0_f64; N];
        for sample in elites {
            for dimension in 0..N {
                let diff = sample.point[dimension] - elite_means[dimension];
                sum_sq[dimension] += diff * diff;
            }
        }
        for dimension in 0..N {
            if self.dimensions[dimension] == CrossEntropyDimension::Circular {
                let mean = elite_means[dimension];
                let mut circular_sum_sq = -0.0_f64;
                for sample in elites {
                    let diff = circular_delta(mean, sample.point[dimension]);
                    circular_sum_sq += diff * diff;
                }
                sum_sq[dimension] = circular_sum_sq;
            }
        }

        for dimension in 0..N {
            let old_mean = self.mean[dimension];
            let elite_mean = elite_means[dimension];
            let next_mean = match self.dimensions[dimension] {
                CrossEntropyDimension::Linear => {
                    old_mean.mul_add(retained_weight, elite_mean * self.learning_rate)
                }
                // Avoid losing a tiny center when subtracting the old mean.
                CrossEntropyDimension::Circular if retained_weight <= 0.0 => elite_mean,
                CrossEntropyDimension::Circular => normalize(
                    self.learning_rate
                        .mul_add(circular_delta(old_mean, elite_mean), old_mean),
                    CrossEntropyDimension::Circular,
                ),
            };
            let elite_variance = sum_sq[dimension] * inverse_elite_count;
            let next_variance = self.standard_deviation[dimension]
                .powi(2)
                .mul_add(retained_weight, elite_variance * self.learning_rate);
            let next_standard_deviation = if next_variance.is_normal() {
                next_variance.sqrt()
            } else {
                self.fallback_standard_deviation(
                    elites,
                    dimension,
                    elite_mean,
                    elite_variance,
                    inverse_elite_count,
                    retained_weight,
                )
            };

            self.mean[dimension] = next_mean;
            self.standard_deviation[dimension] =
                next_standard_deviation.max(self.minimum_standard_deviation[dimension]);
        }
    }

    /// Computes smoothed standard deviation via `hypot` when squaring or
    /// weighting variances would overflow, underflow, or lose subnormal
    /// precision.
    #[cold]
    fn fallback_standard_deviation(
        &self,
        elites: &[CrossEntropySample<N>],
        dimension: usize,
        elite_mean: f64,
        elite_variance: f64,
        inverse_elite_count: f64,
        retained_weight: f64,
    ) -> f64 {
        let elite_deviation = if elite_variance.is_normal() {
            elite_variance.sqrt()
        } else {
            let geometry = self.dimensions[dimension];
            elites
                .iter()
                .map(|sample| match geometry {
                    CrossEntropyDimension::Linear => sample.point[dimension] - elite_mean,
                    CrossEntropyDimension::Circular => {
                        circular_delta(elite_mean, sample.point[dimension])
                    }
                })
                .fold(0.0, f64::hypot)
                * inverse_elite_count.sqrt()
        };
        (self.standard_deviation[dimension] * retained_weight.sqrt())
            .hypot(elite_deviation * self.learning_rate.sqrt())
    }
}

/// Validates every configuration field.
fn validate_config<const N: usize>(
    config: &CrossEntropyConfig<N>,
) -> Result<(), CrossEntropyError> {
    if N == 0 {
        return Err(CrossEntropyError::EmptySearchSpace);
    }
    if !(config.elite_fraction > 0.0 && config.elite_fraction <= 1.0) {
        return Err(CrossEntropyError::InvalidEliteFraction);
    }
    if !(0.0..=1.0).contains(&config.learning_rate) {
        return Err(CrossEntropyError::InvalidLearningRate);
    }

    for dimension in 0..N {
        if !valid_coordinate(config.initial_mean[dimension], config.dimensions[dimension]) {
            return Err(CrossEntropyError::InvalidInitialMean { dimension });
        }
        if !config.initial_standard_deviation[dimension].is_finite()
            || config.initial_standard_deviation[dimension] <= 0.0
        {
            return Err(CrossEntropyError::InvalidInitialStandardDeviation { dimension });
        }
        if !config.minimum_standard_deviation[dimension].is_finite()
            || config.minimum_standard_deviation[dimension] <= 0.0
        {
            return Err(CrossEntropyError::InvalidMinimumStandardDeviation { dimension });
        }
        if config.minimum_standard_deviation[dimension]
            > config.initial_standard_deviation[dimension]
        {
            return Err(CrossEntropyError::MinimumStandardDeviationExceedsInitial { dimension });
        }
    }
    Ok(())
}

/// A scored sample that elite selection ranks best first, NaN scores last,
/// with a deterministic tie-break.
pub(super) trait RankedSample {
    /// Objective score to maximize; NaN marks an unusable sample.
    fn score(&self) -> ObjectiveScore;

    /// Orders points lexicographically by a total order on coordinates.
    fn compare_points(&self, other: &Self) -> Ordering;
}

impl<const N: usize> RankedSample for CrossEntropySample<N> {
    #[inline]
    fn score(&self) -> ObjectiveScore {
        self.score
    }

    fn compare_points(&self, other: &Self) -> Ordering {
        self.point
            .iter()
            .zip(&other.point)
            .map(|(left, right)| left.total_cmp(right))
            .find(|ordering| ordering.is_ne())
            .unwrap_or(Ordering::Equal)
    }
}

/// Places the `elite_samples` best entries of `samples` at the front in
/// canonical descending-score order.
pub(super) fn select_and_order_elites<S: RankedSample>(
    samples: &mut [S],
    valid_samples: usize,
    elite_samples: usize,
) {
    let all_valid = valid_samples == samples.len();
    if elite_samples == 1 {
        let mut best_index = 0;
        if all_valid {
            for index in 1..samples.len() {
                if compare_valid_samples(&samples[index], &samples[best_index]).is_lt() {
                    best_index = index;
                }
            }
        } else {
            for index in 1..samples.len() {
                if compare_samples(&samples[index], &samples[best_index]).is_lt() {
                    best_index = index;
                }
            }
        }
        samples.swap(0, best_index);
    } else if samples.len() <= FULL_SORT_POPULATION_THRESHOLD || elite_samples == samples.len() {
        if all_valid {
            samples.sort_unstable_by(compare_valid_samples);
        } else {
            samples.sort_unstable_by(compare_samples);
        }
    } else {
        if all_valid {
            let _ = samples.select_nth_unstable_by(elite_samples - 1, compare_valid_samples);
        } else {
            let _ = samples.select_nth_unstable_by(elite_samples - 1, compare_samples);
        }
        // `samples[elite_samples - 1]` is already at its final sorted position;
        // sort the remaining elites so fitting sums them in deterministic order.
        if elite_samples > 2 {
            samples[..elite_samples - 1].sort_unstable_by(compare_valid_samples);
        }
    }
}

/// Returns the first invalid dimension index for `point`, if any.
#[cold]
fn first_invalid_dimension<const N: usize>(
    point: &[f64; N],
    dimensions: &[CrossEntropyDimension; N],
) -> Option<usize> {
    dimensions
        .iter()
        .copied()
        .enumerate()
        .find_map(|(dimension, geometry)| {
            (!valid_coordinate(point[dimension], geometry)).then_some(dimension)
        })
}

/// Validates points that could influence a distribution update and returns the
/// number of samples with non-NaN scores.
#[allow(clippy::manual_range_contains)]
fn validate_samples<const N: usize>(
    samples: &[CrossEntropySample<N>],
    dimensions: &[CrossEntropyDimension; N],
) -> Result<usize, CrossEntropyError> {
    let upper_bounds: [f64; N] = std::array::from_fn(|dimension| match dimensions[dimension] {
        CrossEntropyDimension::Linear => 1.0,
        CrossEntropyDimension::Circular => MAX_CIRCULAR_COORDINATE,
    });
    let mut valid = 0;
    for (sample_index, sample) in samples.iter().enumerate() {
        if sample.score.is_nan() {
            continue;
        }
        let mut ok = true;
        for dimension in 0..N {
            let value = sample.point[dimension];
            ok &= value >= 0.0 && value <= upper_bounds[dimension];
        }
        if !ok {
            let dimension = first_invalid_dimension(&sample.point, dimensions).unwrap_or(0);
            return Err(CrossEntropyError::InvalidSamplePoint {
                sample: sample_index,
                dimension,
            });
        }
        valid += 1;
    }
    Ok(valid)
}

/// Largest IEEE-754 `f64` strictly less than `1.0`, matching the exclusive
/// upper bound of [`CrossEntropyDimension::Circular`].
const MAX_CIRCULAR_COORDINATE: f64 = f64::from_bits(1.0_f64.to_bits() - 1);

/// Returns whether a coordinate belongs to its normalized domain.
#[allow(clippy::manual_range_contains)]
#[inline]
fn valid_coordinate(value: f64, dimension: CrossEntropyDimension) -> bool {
    let upper = match dimension {
        CrossEntropyDimension::Linear => 1.0,
        CrossEntropyDimension::Circular => MAX_CIRCULAR_COORDINATE,
    };
    value >= 0.0 && value <= upper
}

/// Orders valid scores from greatest to least, ties by point, and NaNs last.
fn compare_samples<S: RankedSample>(left: &S, right: &S) -> Ordering {
    match (left.score().is_nan(), right.score().is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => compare_valid_samples(left, right),
    }
}

/// Breaks ties between equal-scored valid samples via total score order
/// (distinguishing `-0.0` from `+0.0`) and then lexicographical point order.
#[cold]
fn compare_valid_tie<S: RankedSample>(left: &S, right: &S) -> Ordering {
    right
        .score()
        .total_cmp(&left.score())
        .then_with(|| left.compare_points(right))
}

/// Orders two known-valid scores from greatest to least, then points
/// lexicographically, so equal-scored samples have one fixed order.
#[inline]
fn compare_valid_samples<S: RankedSample>(left: &S, right: &S) -> Ordering {
    let (left_score, right_score) = (left.score(), right.score());
    if left_score > right_score {
        Ordering::Less
    } else if left_score < right_score {
        Ordering::Greater
    } else {
        compare_valid_tie(left, right)
    }
}

/// Computes the ceiling of the elite fraction in constant time.
///
/// Decimal fractions such as 0.07 are not exact in binary, so their product
/// with a population can land a few ulps above the intended integer; such
/// products snap to that integer before rounding up.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn elite_count(valid_samples: usize, elite_fraction: f64) -> usize {
    let product = valid_samples as f64 * elite_fraction;
    let nearest = product.round();
    let count = if (product - nearest).abs() <= nearest * 4.0 * f64::EPSILON {
        nearest
    } else {
        product.ceil()
    };
    (count as usize).clamp(1, valid_samples)
}

/// Computes a circular mean, retaining `fallback` for an undefined resultant.
///
/// Angles are measured from the first elite, so one elite, or identical
/// elites, give that coordinate exactly instead of a trig round trip of it.
/// That keeps exact half-turn ties to the old mean on the rule in
/// [`circular_delta`] rather than on how `sin`, `cos`, and `atan2` round.
fn circular_mean<const N: usize>(
    elites: &[CrossEntropySample<N>],
    dimension: usize,
    fallback: f64,
) -> f64 {
    let reference = elites[0].point[dimension];
    if elites.len() == 1 {
        return normalize(reference + 0.0, CrossEntropyDimension::Circular);
    }
    // `elites[0]` has offset 0 -> `(sin(0), cos(0)) = (0.0, 1.0)`.
    let (sine_sum, cosine_sum) = elites[1..]
        .iter()
        .fold((0.0, 1.0), |(sines, cosines), sample| {
            let offset = circular_delta(reference, sample.point[dimension]);
            let (sine, cosine) = (offset * TAU).sin_cos();
            (sines + sine, cosines + cosine)
        });
    // Coordinates such as 1/24 are rounded, so elites that balance leave a
    // resultant of a few ulps, whose direction is noise.
    let tolerance = (f64::EPSILON * elites.len() as f64).max(1.0e-12);

    if sine_sum.hypot(cosine_sum) <= tolerance {
        fallback
    } else {
        normalize(
            reference + sine_sum.atan2(cosine_sum) / TAU,
            CrossEntropyDimension::Circular,
        )
    }
}

/// Returns the shortest signed displacement from `from` to `to`.
#[inline]
fn circular_delta(from: f64, to: f64) -> f64 {
    let delta = to - from;
    if delta >= 0.5 {
        delta - 1.0
    } else if delta < -0.5 {
        delta + 1.0
    } else {
        delta
    }
}

/// Projects an out-of-domain sample into its normalized domain, handling
/// overflow from finite products without losing the exact mean.
#[cold]
fn project_out_of_domain(
    value: f64,
    normal: f64,
    mean: f64,
    dimension: CrossEntropyDimension,
) -> f64 {
    if value.is_infinite() && normal.is_finite() {
        // Each finite binary64 factor has at most 53 significant bits.
        // An overflowing exact product is therefore an even integer:
        // its remainder modulo either domain's period (1 or 2) is zero.
        // Project the exact product plus the mean without overflow.
        mean
    } else {
        normalize_out_of_domain(value, dimension)
    }
}

/// Projects a value into its normalized domain.
#[inline]
fn normalize(value: f64, dimension: CrossEntropyDimension) -> f64 {
    if valid_coordinate(value, dimension) {
        return value;
    }
    normalize_out_of_domain(value, dimension)
}

/// Projects an out-of-domain value into its normalized domain without calling
/// `libm::fmod`.
#[inline]
pub(super) fn normalize_out_of_domain(value: f64, dimension: CrossEntropyDimension) -> f64 {
    match dimension {
        CrossEntropyDimension::Linear => {
            // Reflection is symmetric about zero. Unlike `rem_euclid`, which
            // rounds `2 + value` for negative values, `abs`, remainder mod 2,
            // and `2 - r` on [1, 2] are all exact. For all finite `abs_v >= 0`,
            // `abs_v - 2 * floor(abs_v / 2)` is exact in IEEE-754 binary64 and
            // bit-identical to `abs_v % 2.0`.
            let abs_v = value.abs();
            let reflected = (-2.0_f64).mul_add((abs_v * 0.5).floor(), abs_v);
            if reflected <= 1.0 {
                reflected
            } else {
                2.0 - reflected
            }
        }
        CrossEntropyDimension::Circular => {
            // `(value - value.trunc()).copysign(value)` is exact in IEEE-754
            // binary64 and bit-identical to `value % 1.0` (including signed
            // zero for negative integers).
            let remainder = (value - value.trunc()).copysign(value);
            let wrapped = if remainder < 0.0 {
                remainder + 1.0
            } else {
                remainder
            };
            // A tiny negative remainder can round up to the excluded endpoint.
            if wrapped >= 1.0 { 0.0 } else { wrapped }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng as _;

    /// Creates an optimizer or fails with its configuration error.
    fn optimizer<const N: usize>(config: CrossEntropyConfig<N>) -> CrossEntropyOptimizer<N> {
        match CrossEntropyOptimizer::new(config) {
            Ok(optimizer) => optimizer,
            Err(error) => panic!("unexpected configuration error: {error}"),
        }
    }

    /// Asserts that constructing an optimizer returns `expected`.
    fn assert_config_error<const N: usize>(
        config: CrossEntropyConfig<N>,
        expected: CrossEntropyError,
    ) {
        match CrossEntropyOptimizer::new(config) {
            Ok(_) => panic!("invalid configuration was accepted"),
            Err(actual) => assert_eq!(actual, expected),
        }
    }

    /// Asserts that two floating-point values differ by no more than `tolerance`.
    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn elite_count_rounds_up_and_clamps_to_the_population() {
        for (fraction, expected) in [(0.01, 1), (0.2, 2), (0.21, 3), (1.0, 10)] {
            let mut search =
                optimizer(CrossEntropyConfig::new([0.5], [0.2]).with_elite_fraction(fraction));
            let mut samples: [CrossEntropySample<1>; 10] = std::array::from_fn(|index| {
                let value = index as f64 / 10.0;
                CrossEntropySample::new([value], value)
            });
            let Ok(Some(update)) = search.tell(&mut samples) else {
                panic!("population contains valid scores");
            };
            assert_eq!(expected, update.elite_samples, "fraction {fraction}");
        }
    }

    #[test]
    fn elite_count_reads_decimal_fractions_exactly() {
        for (fraction, expected) in [(0.07, 7), (0.14, 14), (0.28, 28), (0.56, 56), (0.071, 8)] {
            let mut search =
                optimizer(CrossEntropyConfig::new([0.5], [0.2]).with_elite_fraction(fraction));
            let mut samples: [CrossEntropySample<1>; 100] = std::array::from_fn(|index| {
                let value = index as f64 / 100.0;
                CrossEntropySample::new([value], value)
            });
            let Ok(Some(update)) = search.tell(&mut samples) else {
                panic!("population contains valid scores");
            };
            assert_eq!(expected, update.elite_samples, "fraction {fraction}");
        }
    }

    #[test]
    fn rejects_invalid_configurations() {
        assert_config_error(
            CrossEntropyConfig::<0>::new([], []),
            CrossEntropyError::EmptySearchSpace,
        );
        assert_config_error(
            CrossEntropyConfig::new([f64::NAN], [0.2]),
            CrossEntropyError::InvalidInitialMean { dimension: 0 },
        );
        assert_config_error(
            CrossEntropyConfig::new([0.5], [0.0]),
            CrossEntropyError::InvalidInitialStandardDeviation { dimension: 0 },
        );
        assert_config_error(
            CrossEntropyConfig::new([0.5], [0.2]).with_minimum_standard_deviation([f64::INFINITY]),
            CrossEntropyError::InvalidMinimumStandardDeviation { dimension: 0 },
        );
        assert_config_error(
            CrossEntropyConfig::new([0.5], [0.2]).with_minimum_standard_deviation([0.3]),
            CrossEntropyError::MinimumStandardDeviationExceedsInitial { dimension: 0 },
        );
        assert_config_error(
            CrossEntropyConfig::new([0.5], [0.2]).with_elite_fraction(0.0),
            CrossEntropyError::InvalidEliteFraction,
        );
        assert_config_error(
            CrossEntropyConfig::new([0.5], [0.2]).with_learning_rate(1.1),
            CrossEntropyError::InvalidLearningRate,
        );
        assert_config_error(
            CrossEntropyConfig::new([1.0], [0.2])
                .with_dimensions([CrossEntropyDimension::Circular]),
            CrossEntropyError::InvalidInitialMean { dimension: 0 },
        );
    }

    #[test]
    fn sampling_reflects_linear_and_wraps_circular_dimensions() {
        let search = optimizer(
            CrossEntropyConfig::new([0.9, 0.9], [0.5, 0.5]).with_dimensions([
                CrossEntropyDimension::Linear,
                CrossEntropyDimension::Circular,
            ]),
        );
        let sampled = search.ask_with_standard_normal(|_| 1.0);
        let Ok(sampled) = sampled else {
            panic!("finite standard-normal values must sample successfully");
        };

        assert_close(sampled[0], 0.6, 1.0e-12);
        assert_close(sampled[1], 0.4, 1.0e-12);
        assert_eq!(
            Err(CrossEntropyError::InvalidStandardNormal { dimension: 0 }),
            search.ask_with_standard_normal(|_| f64::INFINITY)
        );
        assert_eq!(
            Err(CrossEntropyError::InvalidStandardNormal { dimension: 1 }),
            search.ask_with_standard_normal(|dimension| if dimension == 1 {
                f64::NAN
            } else {
                0.0
            })
        );

        let overflowing_search =
            optimizer(CrossEntropyConfig::new([0.5, 0.5], [f64::MAX, f64::MAX]));
        assert_eq!(
            Err(CrossEntropyError::InvalidStandardNormal { dimension: 1 }),
            overflowing_search.ask_with_standard_normal(|dimension| {
                if dimension == 1 { f64::NAN } else { f64::MAX }
            })
        );
    }

    #[test]
    fn linear_reflection_at_zero_mirrors_draws_exactly() {
        for deviation in [0.3, 1.0e-200] {
            let search = optimizer(
                CrossEntropyConfig::new([0.0], [deviation])
                    .with_minimum_standard_deviation([1.0e-300]),
            );
            let up = search.ask_with_standard_normal(|_| 1.0);
            let down = search.ask_with_standard_normal(|_| -1.0);
            let (Ok([up]), Ok([down])) = (up, down) else {
                panic!("finite standard-normal values must sample successfully");
            };
            assert_eq!(deviation.to_bits(), up.to_bits());
            assert_eq!(deviation.to_bits(), down.to_bits());
        }
    }

    #[test]
    fn circular_sampling_canonicalizes_a_rounded_upper_endpoint() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.0], [1.0])
                .with_dimensions([CrossEntropyDimension::Circular]),
        );
        let Ok(point) = search.ask_with_standard_normal(|_| -1.0e-20) else {
            panic!("finite standard-normal value must sample successfully");
        };
        assert_eq!([0.0_f64.to_bits()], point.map(f64::to_bits));

        let mut samples = [CrossEntropySample::new(point, 1.0)];
        assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
    }

    #[test]
    fn sampling_projects_overflowing_finite_products_into_both_domains() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.25, 0.75], [f64::MAX; 2])
                .with_dimensions([
                    CrossEntropyDimension::Linear,
                    CrossEntropyDimension::Circular,
                ])
                .with_learning_rate(0.0),
        );
        for normal in [2.0, -2.0, f64::MAX, -f64::MAX] {
            let Ok(point) = search.ask_with_standard_normal(|_| normal) else {
                panic!("finite standard-normal values must sample successfully");
            };
            // The exact product is divisible by both periods, leaving the mean.
            assert_eq!(point.map(f64::to_bits), [0.25_f64, 0.75].map(f64::to_bits));
            let mut samples = [CrossEntropySample::new(point, 1.0)];
            assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
        }
    }

    #[test]
    fn ordinary_sampling_with_maximum_deviations_stays_in_domain() {
        let search = optimizer(
            CrossEntropyConfig::new([0.25, 0.75], [f64::MAX; 2]).with_dimensions([
                CrossEntropyDimension::Linear,
                CrossEntropyDimension::Circular,
            ]),
        );
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        for _ in 0..64 {
            let point = search.ask(&mut rng);
            assert!(point[0].is_finite() && (0.0..=1.0).contains(&point[0]));
            assert!(point[1].is_finite() && (0.0..1.0).contains(&point[1]));
        }
    }

    #[test]
    fn circular_mean_breaks_a_half_turn_tie_toward_the_negative_direction() {
        // Dyadic centers make the half-turn difference exact, so only the tie
        // rule decides the direction.
        for k in 0..64_u32 {
            let old = f64::from(k) / 64.0;
            let opposite = (old + 0.5) % 1.0;
            let mut search = optimizer(
                CrossEntropyConfig::new([old], [0.25])
                    .with_dimensions([CrossEntropyDimension::Circular])
                    .with_elite_fraction(1.0)
                    .with_learning_rate(0.5),
            );
            let mut samples = [CrossEntropySample::new([opposite], 1.0)];
            assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
            // Moving half of -0.5 from 0.0 wraps to 0.75; +0.5 would give 0.25.
            let expected = (old + 0.75) % 1.0;
            assert_eq!(
                expected.to_bits(),
                search.mean()[0].to_bits(),
                "center {old}"
            );
        }
    }

    #[test]
    fn a_full_refit_on_one_circular_elite_reproduces_it_exactly() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        for _ in 0..200 {
            let point = rng.random_range(0.0..1.0);
            let mut search = optimizer(
                CrossEntropyConfig::new([rng.random_range(0.0..1.0)], [0.25])
                    .with_dimensions([CrossEntropyDimension::Circular])
                    .with_elite_fraction(1.0)
                    .with_learning_rate(1.0),
            );
            let mut samples = [CrossEntropySample::new([point], 1.0)];
            assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
            assert_eq!(point.to_bits(), search.mean()[0].to_bits());
        }
    }

    #[test]
    fn ask_into_draws_the_same_points_as_repeated_ask() {
        let search = optimizer(CrossEntropyConfig::new([0.5, 0.5], [0.2, 0.2]));
        let mut first_rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut second_rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut batch = [[0.0; 2]; 4];
        search.ask_into(&mut first_rng, &mut batch);

        assert_eq!(batch, std::array::from_fn(|_| search.ask(&mut second_rng)));
    }

    #[test]
    fn tell_fits_elites_tracks_best_and_ignores_nan_scores() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.5], [0.4])
                .with_minimum_standard_deviation([0.01])
                .with_elite_fraction(0.5)
                .with_learning_rate(1.0),
        );
        let mut samples = [
            CrossEntropySample::new([0.1], 1.0),
            CrossEntropySample::new([0.2], 4.0),
            CrossEntropySample::new([0.8], f64::NAN),
            CrossEntropySample::new([0.4], 3.0),
            CrossEntropySample::new([0.9], 2.0),
        ];
        let update = search.tell(&mut samples);
        let Ok(Some(update)) = update else {
            panic!("population contains valid scores");
        };

        assert_eq!(update.generation, 1);
        assert_eq!(update.valid_samples, 4);
        assert_eq!(update.elite_samples, 2);
        assert_close(update.generation_best_score, 4.0, f64::EPSILON);
        assert_eq!(search.best(), Some(&CrossEntropySample::new([0.2], 4.0)));
        assert_close(search.mean()[0], 0.3, 1.0e-12);
        assert_close(search.standard_deviation()[0], 0.1, 1.0e-12);
        let mut elites = [samples[0].point[0], samples[1].point[0]];
        elites.sort_by(f64::total_cmp);
        assert_eq!([0.2, 0.4], elites);
    }

    #[test]
    fn smoothing_uses_variance_and_standard_deviation_floor() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.2], [0.4])
                .with_minimum_standard_deviation([0.3])
                .with_elite_fraction(1.0)
                .with_learning_rate(0.5),
        );
        let mut samples = [
            CrossEntropySample::new([0.6], 1.0),
            CrossEntropySample::new([0.6], 2.0),
        ];
        let result = search.tell(&mut samples);
        assert!(result.is_ok());

        assert_close(search.mean()[0], 0.4, 1.0e-12);
        assert_close(search.standard_deviation()[0], 0.3, 1.0e-12);
    }

    #[test]
    fn smoothing_large_deviations_keeps_a_finite_weighted_variance() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.5], [1.0e200])
                .with_elite_fraction(1.0)
                .with_learning_rate(0.75),
        );
        let mut samples = [
            CrossEntropySample::new([0.25], 1.0),
            CrossEntropySample::new([0.75], 1.0),
        ];
        assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
        assert_close(search.standard_deviation()[0] / 1.0e200, 0.5, f64::EPSILON);
    }

    #[test]
    fn complete_refit_replaces_large_deviation_with_nonzero_elite_variance() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.5], [1.0e200])
                .with_elite_fraction(1.0)
                .with_learning_rate(1.0),
        );
        let mut samples = [
            CrossEntropySample::new([0.25], 1.0),
            CrossEntropySample::new([0.75], 1.0),
        ];
        assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
        assert_close(search.standard_deviation()[0], 0.25, f64::EPSILON);
        assert_eq!(search.ask_with_standard_normal(|_| 1.0), Ok([0.75]));
    }

    #[test]
    fn smoothing_tiny_deviations_preserves_representable_spread() {
        for deviation in [1.0e-160, 1.0e-200] {
            let mut search = optimizer(
                CrossEntropyConfig::new([0.0; 2], [deviation; 2])
                    .with_dimensions([
                        CrossEntropyDimension::Linear,
                        CrossEntropyDimension::Circular,
                    ])
                    .with_minimum_standard_deviation([1.0e-300; 2])
                    .with_learning_rate(0.75),
            );
            let mut samples = [CrossEntropySample::new([0.0; 2], 1.0)];
            assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
            for actual in search.standard_deviation() {
                assert_close(actual / deviation, 0.5, f64::EPSILON);
            }
        }
    }

    #[test]
    fn complete_refit_preserves_tiny_elite_spread() {
        for deviation in [1.0e-160, 1.0e-200] {
            let mut search = optimizer(
                CrossEntropyConfig::new([0.5; 2], [0.25; 2])
                    .with_dimensions([
                        CrossEntropyDimension::Linear,
                        CrossEntropyDimension::Circular,
                    ])
                    .with_minimum_standard_deviation([1.0e-300; 2])
                    .with_elite_fraction(1.0)
                    .with_learning_rate(1.0),
            );
            let mut samples = [
                CrossEntropySample::new([0.0; 2], 1.0),
                CrossEntropySample::new([2.0 * deviation; 2], 1.0),
            ];
            assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
            for actual in search.standard_deviation() {
                assert_close(actual / deviation, 1.0, 4.0 * f64::EPSILON);
            }
        }
    }

    #[test]
    fn tiny_learning_rate_does_not_underflow_weighted_spread() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.0], [1.0e-300])
                .with_minimum_standard_deviation([1.0e-310])
                .with_elite_fraction(1.0)
                .with_learning_rate(1.0e-200),
        );
        let mut samples = [
            CrossEntropySample::new([0.0], 1.0),
            CrossEntropySample::new([2.0e-100], 1.0),
        ];
        assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
        assert_close(search.standard_deviation()[0] / 1.0e-200, 1.0, f64::EPSILON);
    }

    #[test]
    fn complete_circular_refit_preserves_a_tiny_elite_center() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.5], [0.25])
                .with_dimensions([CrossEntropyDimension::Circular])
                .with_learning_rate(1.0),
        );
        let mut samples = [CrossEntropySample::new([1.0e-200], 1.0)];
        assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
        assert_close(search.mean()[0] / 1.0e-200, 1.0, 4.0 * f64::EPSILON);
    }

    #[test]
    fn circular_statistics_fit_across_the_wrap_boundary() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.25], [0.4])
                .with_dimensions([CrossEntropyDimension::Circular])
                .with_minimum_standard_deviation([0.001])
                .with_elite_fraction(1.0)
                .with_learning_rate(1.0),
        );
        let mut samples = [
            CrossEntropySample::new([0.99], 1.0),
            CrossEntropySample::new([0.01], 1.0),
        ];
        let result = search.tell(&mut samples);
        assert!(result.is_ok());

        assert!(search.mean()[0] < 1.0e-12 || search.mean()[0] > 1.0 - 1.0e-12);
        assert_close(search.standard_deviation()[0], 0.01, 1.0e-12);
    }

    #[test]
    fn circular_mean_retains_fallback_for_antipodal_elites() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.25], [0.4])
                .with_dimensions([CrossEntropyDimension::Circular])
                .with_minimum_standard_deviation([0.001])
                .with_elite_fraction(1.0)
                .with_learning_rate(1.0),
        );
        let mut samples = [
            CrossEntropySample::new([0.0], 1.0),
            CrossEntropySample::new([0.5], 1.0),
        ];
        let result = search.tell(&mut samples);
        assert!(result.is_ok());

        assert_close(search.mean()[0], 0.25, f64::EPSILON);
        assert_close(search.standard_deviation()[0], 0.25, f64::EPSILON);
    }

    #[test]
    fn balanced_elites_at_rounded_coordinates_keep_the_circular_mean() {
        let balanced: [&[f64]; 2] = [&[0.07, 0.57], &[1.0 / 24.0, 9.0 / 24.0, 17.0 / 24.0]];

        for points in balanced {
            let mut search = optimizer(
                CrossEntropyConfig::new([0.3], [0.2])
                    .with_dimensions([CrossEntropyDimension::Circular])
                    .with_elite_fraction(1.0)
                    .with_learning_rate(1.0),
            );
            let mut samples: Vec<_> = points
                .iter()
                .map(|&point| CrossEntropySample::new([point], 1.0))
                .collect();
            assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
            assert_close(search.mean()[0], 0.3, 1.0e-12);
        }
    }

    #[test]
    fn zero_learning_rate_provides_a_fixed_proposal_distribution() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.5], [0.2])
                .with_elite_fraction(1.0)
                .with_learning_rate(0.0),
        );
        let mut samples = [CrossEntropySample::new([0.9], 3.0)];
        let result = search.tell(&mut samples);
        assert!(result.is_ok());

        assert_close(search.mean()[0], 0.5, f64::EPSILON);
        assert_close(search.standard_deviation()[0], 0.2, f64::EPSILON);
        assert_eq!(search.best(), Some(&CrossEntropySample::new([0.9], 3.0)));
    }

    #[test]
    fn unusable_population_does_not_mutate_the_optimizer() {
        let mut search = optimizer(CrossEntropyConfig::new([0.5], [0.2]));
        let mut samples = [CrossEntropySample::new([f64::NAN], f64::NAN)];

        assert_eq!(search.tell(&mut samples), Ok(None));
        assert_eq!(search.generation(), 0);
        assert_eq!(search.best(), None);
        assert_close(search.mean()[0], 0.5, f64::EPSILON);
    }

    #[test]
    fn invalid_scored_point_is_rejected_before_mutation() {
        let mut search = optimizer(CrossEntropyConfig::new([0.5], [0.2]));
        let mut samples = [CrossEntropySample::new([1.1], 1.0)];

        assert_eq!(
            search.tell(&mut samples),
            Err(CrossEntropyError::InvalidSamplePoint {
                sample: 0,
                dimension: 0
            })
        );
        assert_eq!(search.generation(), 0);
        assert_eq!(search.best(), None);
    }

    #[test]
    fn best_sample_persists_across_generations_and_accepts_infinity() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.5], [0.2])
                .with_elite_fraction(1.0)
                .with_learning_rate(0.0),
        );
        let mut first = [CrossEntropySample::new([0.2], f64::INFINITY)];
        let mut second = [CrossEntropySample::new([0.8], 10.0)];
        let first_result = search.tell(&mut first);
        let second_result = search.tell(&mut second);
        assert!(first_result.is_ok());
        assert!(second_result.is_ok());

        assert_eq!(search.generation(), 2);
        assert_eq!(
            search.best(),
            Some(&CrossEntropySample::new([0.2], f64::INFINITY))
        );
    }

    #[test]
    fn converges_on_a_seeded_bounded_objective() {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.5, 0.5], [0.35, 0.35])
                .with_minimum_standard_deviation([1.0e-4; 2])
                .with_elite_fraction(0.2)
                .with_learning_rate(0.7),
        );
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut samples = [CrossEntropySample::new([0.0; 2], f64::NAN); 40];

        for _ in 0..20 {
            for sample in &mut samples {
                sample.point = search.ask(&mut rng);
                let horizontal_error = sample.point[0] - 0.2;
                let vertical_error = sample.point[1] - 0.8;
                sample.score =
                    -horizontal_error.mul_add(horizontal_error, vertical_error * vertical_error);
            }
            let result = search.tell(&mut samples);
            assert!(result.is_ok());
        }

        let Some(best) = search.best() else {
            panic!("search must observe a valid score");
        };
        assert_close(best.point[0], 0.2, 0.01);
        assert_close(best.point[1], 0.8, 0.01);
        assert!(best.score > -1.0e-4);
    }

    /// Runs one update and returns its bit-exact observable result.
    fn update_bits(samples: &mut [CrossEntropySample<2>]) -> ([u64; 2], [u64; 2], [u64; 2]) {
        let mut search = optimizer(
            CrossEntropyConfig::new([0.5, 0.5], [0.3, 0.3])
                .with_dimensions([
                    CrossEntropyDimension::Linear,
                    CrossEntropyDimension::Circular,
                ])
                .with_elite_fraction(0.25),
        );
        assert!(matches!(search.tell(samples), Ok(Some(_))));
        let best = search
            .best()
            .map_or([0; 2], |best| best.point.map(f64::to_bits));
        (
            search.mean().map(f64::to_bits),
            search.standard_deviation().map(f64::to_bits),
            best,
        )
    }

    #[test]
    fn updates_do_not_depend_on_sample_order_or_nan_placement() {
        use rand::seq::SliceRandom as _;
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        for size in [5, 12, 13, 40] {
            for _ in 0..50 {
                // Few distinct scores force ties across the elite boundary.
                let mut samples: Vec<_> = (0..size)
                    .map(|_| {
                        let point = [rng.random_range(0.0..1.0), rng.random_range(0.0..1.0)];
                        CrossEntropySample::new(point, f64::from(rng.random_range(0..3_u8)))
                    })
                    .collect();
                let expected = update_bits(&mut samples.clone());
                for _ in 0..4 {
                    samples.shuffle(&mut rng);
                    let mut with_nan = samples.clone();
                    let position = rng.random_range(0..=with_nan.len());
                    with_nan.insert(position, CrossEntropySample::new([0.5, 0.5], f64::NAN));
                    assert_eq!(expected, update_bits(&mut samples.clone()), "size {size}");
                    assert_eq!(expected, update_bits(&mut with_nan), "size {size} with NaN");
                }
            }
        }
    }

    #[test]
    fn normalize_matches_fmod_bit_for_bit_on_boundary_values() {
        let cases = [
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            -1.0e-20,
            1.0e-20,
            MAX_CIRCULAR_COORDINATE,
            -MAX_CIRCULAR_COORDINATE,
            f64::from_bits(1.0_f64.to_bits() + 1),
            -f64::from_bits(1.0_f64.to_bits() + 1),
            ((1_u64 << 52) as f64) - 0.5,
            -((1_u64 << 52) as f64),
            (1_u64 << 53) as f64,
            -((1_u64 << 53) as f64),
            f64::MAX,
            -f64::MAX,
        ];
        for value in cases {
            let expected_linear = if (0.0..=1.0).contains(&value) {
                value
            } else {
                let reflected = value.abs() % 2.0;
                if reflected <= 1.0 {
                    reflected
                } else {
                    2.0 - reflected
                }
            };
            assert_eq!(
                expected_linear.to_bits(),
                normalize(value, CrossEntropyDimension::Linear).to_bits(),
                "linear mismatch for {value:?}"
            );

            let expected_circular = if (0.0..1.0).contains(&value) {
                value
            } else {
                let wrapped = value.rem_euclid(1.0);
                if wrapped >= 1.0 { 0.0 } else { wrapped }
            };
            assert_eq!(
                expected_circular.to_bits(),
                normalize(value, CrossEntropyDimension::Circular).to_bits(),
                "circular mismatch for {value:?}"
            );
        }
    }

    #[test]
    fn negative_zero_elites_preserve_ieee_sum_sign() {
        for count in [1_usize, 2] {
            let mut search = optimizer(
                CrossEntropyConfig::new([-0.0; 2], [0.2; 2])
                    .with_elite_fraction(1.0)
                    .with_learning_rate(1.0),
            );
            let mut samples = vec![CrossEntropySample::new([-0.0, -0.0], 1.0); count];
            assert!(matches!(search.tell(&mut samples), Ok(Some(_))));
            assert_eq!((-0.0_f64).to_bits(), search.mean()[0].to_bits());
            assert_eq!((-0.0_f64).to_bits(), search.mean()[1].to_bits());
        }
    }
}
