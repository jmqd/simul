//! Cross-entropy optimization over mixed continuous, circular, integer, and
//! categorical search spaces.

use std::cmp::Ordering;
use std::f64::consts::TAU;
use std::fmt;

use rand::{Rng, RngExt as _};
use rand_distr::StandardNormal;

use super::cross_entropy::{
    CrossEntropyDimension, RankedSample, elite_count, normalize_out_of_domain,
    select_and_order_elites,
};
use super::{CrossEntropyUpdate, ObjectiveScore};

/// Largest category count tracked in a stack buffer during `fit_categorical`.
const STACK_CATEGORY_COUNTS: usize = 64;

/// Largest elite slice normalized into a stack buffer during `fit_dimension`.
const STACK_ELITE_BUFFER: usize = 128;

/// Largest normalized standard deviation, `2^32` spans.
///
/// A folded or wrapped Gaussian this wide is uniform to within rounding, and
/// draws from it keep a resolution of about `2^-20` spans. Far wider ones leave
/// no fraction bits, so every draw would land on a bound.
const MAX_UNIT_STD: f64 = 4_294_967_296.0;

/// Specification of one dimension in a [`MixedCrossEntropyOptimizer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MixedDimension {
    /// Bounded continuous parameter in `[lower, upper]` (reflected Gaussian).
    Continuous {
        /// Inclusive lower bound.
        lower: f64,
        /// Inclusive upper bound (`>= lower`).
        upper: f64,
        /// Optional initial mean in `[lower, upper]` (defaults to midpoint).
        initial_mean: Option<f64>,
        /// Optional initial standard deviation in raw units (defaults to
        /// `0.25 * (upper - lower)`).
        initial_std: Option<f64>,
        /// Optional standard deviation floor in raw units (defaults to
        /// `1e-6 * (upper - lower)`).
        min_std: Option<f64>,
    },
    /// Periodic continuous parameter in `[lower, upper)` (wrapped Gaussian).
    Circular {
        /// Inclusive lower bound.
        lower: f64,
        /// Exclusive upper bound (`> lower`).
        upper: f64,
        /// Optional initial mean in `[lower, upper)` (defaults to midpoint).
        initial_mean: Option<f64>,
        /// Optional initial standard deviation in raw units (defaults to
        /// `0.25 * (upper - lower)`).
        initial_std: Option<f64>,
        /// Optional standard deviation floor in raw units.
        min_std: Option<f64>,
    },
    /// Discrete unordered categorical choice in `0..categories` with a learned
    /// probability vector.
    Categorical {
        /// Number of distinct categories (must be `>= 1`).
        categories: usize,
        /// Minimum probability per category after each update (`min_probability * categories <= 1.0`).
        min_probability: f64,
    },
    /// Bounded ordered integer parameter in `min..=max`, modeled by an ordinal
    /// reflected Gaussian on `[0, 1]` split into `max - min + 1` equal-width
    /// bins, so every integer (endpoints included) gets the same unit width.
    Integer {
        /// Inclusive lower bound.
        min: i64,
        /// Inclusive upper bound (`>= min`).
        max: i64,
    },
}

impl MixedDimension {
    /// Creates a bounded continuous dimension over `[lower, upper]` with
    /// default midpoint mean and quarter-span standard deviation.
    #[must_use]
    pub const fn continuous(lower: f64, upper: f64) -> Self {
        Self::Continuous {
            lower,
            upper,
            initial_mean: None,
            initial_std: None,
            min_std: None,
        }
    }

    /// Creates a periodic circular dimension over `[lower, upper)`.
    #[must_use]
    pub const fn circular(lower: f64, upper: f64) -> Self {
        Self::Circular {
            lower,
            upper,
            initial_mean: None,
            initial_std: None,
            min_std: None,
        }
    }

    /// Creates a categorical dimension with `categories` choices and a small
    /// default probability floor (`0.01 / categories`).
    #[must_use]
    pub fn categorical(categories: usize) -> Self {
        let floor = if categories == 0 {
            0.0
        } else {
            0.01 / categories as f64
        };
        Self::Categorical {
            categories,
            min_probability: floor,
        }
    }

    /// Creates a categorical dimension with an explicit per-category
    /// probability floor.
    #[must_use]
    pub const fn categorical_with_floor(categories: usize, min_probability: f64) -> Self {
        Self::Categorical {
            categories,
            min_probability,
        }
    }

    /// Creates a bounded ordered integer dimension over `min..=max`.
    #[must_use]
    pub const fn integer(min: i64, max: i64) -> Self {
        Self::Integer { min, max }
    }
}

/// One coordinate value produced by and supplied to
/// [`MixedCrossEntropyOptimizer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MixedValue {
    /// Value for a [`MixedDimension::Continuous`] or [`MixedDimension::Circular`] dimension.
    Continuous(f64),
    /// Category index for a [`MixedDimension::Categorical`] dimension.
    Category(usize),
    /// Integer value for a [`MixedDimension::Integer`] dimension.
    Integer(i64),
}

impl MixedValue {
    /// Returns the continuous value if this is [`Self::Continuous`].
    #[must_use]
    pub const fn as_f64(self) -> Option<f64> {
        match self {
            Self::Continuous(v) => Some(v),
            Self::Category(_) | Self::Integer(_) => None,
        }
    }

    /// Returns the category index if this is [`Self::Category`].
    #[must_use]
    pub const fn as_category(self) -> Option<usize> {
        match self {
            Self::Category(c) => Some(c),
            Self::Continuous(_) | Self::Integer(_) => None,
        }
    }

    /// Returns the integer value if this is [`Self::Integer`].
    #[must_use]
    pub const fn as_i64(self) -> Option<i64> {
        match self {
            Self::Integer(v) => Some(v),
            Self::Continuous(_) | Self::Category(_) => None,
        }
    }

    /// Deterministic total ordering used to break ties between equal-scoring samples.
    fn total_cmp(self, other: Self) -> Ordering {
        match (self, other) {
            (Self::Continuous(a), Self::Continuous(b)) => a.total_cmp(&b),
            (Self::Category(a), Self::Category(b)) => a.cmp(&b),
            (Self::Integer(a), Self::Integer(b)) => a.cmp(&b),
            (Self::Continuous(_), Self::Category(_) | Self::Integer(_))
            | (Self::Category(_), Self::Integer(_)) => Ordering::Less,
            (Self::Category(_), Self::Continuous(_))
            | (Self::Integer(_), Self::Continuous(_) | Self::Category(_)) => Ordering::Greater,
        }
    }
}

/// A mixed-space point paired with its objective score (maximized).
#[derive(Clone, Debug, PartialEq)]
pub struct MixedCrossEntropySample {
    /// Point across all configured dimensions.
    pub point: Vec<MixedValue>,
    /// Objective score to maximize; NaN scores are ignored.
    pub score: ObjectiveScore,
}

impl MixedCrossEntropySample {
    /// Creates a scored mixed-space sample.
    #[must_use]
    pub const fn new(point: Vec<MixedValue>, score: ObjectiveScore) -> Self {
        Self { point, score }
    }
}

impl RankedSample for MixedCrossEntropySample {
    #[inline]
    fn score(&self) -> ObjectiveScore {
        self.score
    }

    fn compare_points(&self, other: &Self) -> Ordering {
        self.point
            .iter()
            .zip(&other.point)
            .map(|(&a, &b)| a.total_cmp(b))
            .find(|ord| ord.is_ne())
            .unwrap_or(Ordering::Equal)
    }
}

/// Configuration for [`MixedCrossEntropyOptimizer`].
#[derive(Clone, Debug, PartialEq)]
pub struct MixedCrossEntropyConfig {
    /// Dimensions defining the mixed search space.
    dimensions: Vec<MixedDimension>,
    /// Fraction of valid samples treated as elites (default `0.15`).
    elite_fraction: f64,
    /// Smoothing learning rate in `[0, 1]` (default `0.7`).
    learning_rate: f64,
}

impl MixedCrossEntropyConfig {
    /// Creates a mixed-space configuration with default elite fraction `0.15`
    /// and learning rate `0.7`.
    #[must_use]
    pub const fn new(dimensions: Vec<MixedDimension>) -> Self {
        Self {
            dimensions,
            elite_fraction: 0.15,
            learning_rate: 0.7,
        }
    }

    /// Sets the elite fraction in `(0, 1]`.
    #[must_use]
    pub const fn with_elite_fraction(mut self, elite_fraction: f64) -> Self {
        self.elite_fraction = elite_fraction;
        self
    }

    /// Sets the smoothing learning rate in `[0, 1]`.
    #[must_use]
    pub const fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }
}

/// Invalid configuration or sample supplied to [`MixedCrossEntropyOptimizer`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MixedCrossEntropyError {
    /// No dimensions were configured.
    EmptySearchSpace,
    /// Elite fraction was not finite and in `(0, 1]`.
    InvalidEliteFraction,
    /// Learning rate was not finite and in `[0, 1]`.
    InvalidLearningRate,
    /// One dimension's bounds, mean, standard deviation, category count, or
    /// probability floor was invalid.
    InvalidDimension {
        /// Index of the invalid dimension.
        dimension: usize,
    },
    /// A non-NaN sample had the wrong number of coordinates.
    DimensionMismatch {
        /// Index of the invalid sample.
        sample: usize,
        /// Expected number of coordinates.
        expected: usize,
        /// Actual number of coordinates.
        actual: usize,
    },
    /// A non-NaN sample contained a mismatched variant or out-of-domain value.
    InvalidSampleCoordinate {
        /// Index of the invalid sample.
        sample: usize,
        /// Index of the invalid dimension.
        dimension: usize,
    },
}

impl fmt::Display for MixedCrossEntropyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySearchSpace => formatter.write_str("mixed search space has no dimensions"),
            Self::InvalidEliteFraction => formatter.write_str("elite fraction is invalid"),
            Self::InvalidLearningRate => formatter.write_str("learning rate is invalid"),
            Self::InvalidDimension { dimension } => {
                write!(formatter, "dimension {dimension} specification is invalid")
            }
            Self::DimensionMismatch {
                sample,
                expected,
                actual,
            } => write!(
                formatter,
                "sample {sample} has {actual} coordinates, expected {expected}"
            ),
            Self::InvalidSampleCoordinate { sample, dimension } => write!(
                formatter,
                "sample {sample} has an invalid value in dimension {dimension}"
            ),
        }
    }
}

impl std::error::Error for MixedCrossEntropyError {}

/// Internal per-dimension learned distribution state.
#[derive(Clone, Debug, PartialEq)]
enum DimState {
    /// Bounded continuous Gaussian normalized onto `[0, 1]`.
    Continuous {
        /// Inclusive lower bound in user coordinates.
        lower: f64,
        /// Inclusive upper bound in user coordinates.
        upper: f64,
        /// Normalized mean in `[0, 1]`.
        mean: f64,
        /// Normalized standard deviation.
        std: f64,
        /// Normalized standard deviation floor.
        min_std: f64,
    },
    /// Periodic circular Gaussian normalized onto `[0, 1)`.
    Circular {
        /// Inclusive lower bound in user coordinates.
        lower: f64,
        /// Exclusive upper bound in user coordinates.
        upper: f64,
        /// Normalized mean in `[0, 1)`.
        mean: f64,
        /// Normalized standard deviation.
        std: f64,
        /// Normalized standard deviation floor.
        min_std: f64,
    },
    /// Discrete categorical probability vector.
    Categorical {
        /// Probability of each category (non-empty, sums to 1).
        probabilities: Vec<f64>,
        /// Floor per category.
        min_probability: f64,
    },
    /// Bounded integer represented by a normalized reflected Gaussian on
    /// `[0, 1]`, where integer `v` owns the bin
    /// `[(v - min) / bins, (v - min + 1) / bins)` with `bins = max - min + 1`.
    Integer {
        /// Inclusive lower integer bound.
        min: i64,
        /// Inclusive upper integer bound.
        max: i64,
        /// Normalized mean in `[0, 1]` (bin centers map back to integers).
        mean: f64,
        /// Normalized standard deviation.
        std: f64,
        /// Normalized standard deviation floor.
        min_std: f64,
    },
}

/// Ask/tell cross-entropy optimizer over mixed continuous, circular, integer,
/// and categorical dimensions.
///
/// ```
/// use simul::experiment::{
///     MasterSeed, MixedCrossEntropyConfig, MixedCrossEntropyOptimizer, MixedCrossEntropySample,
///     MixedDimension, SeedDeriver,
/// };
///
/// let config = MixedCrossEntropyConfig::new(vec![
///     MixedDimension::categorical(3),
///     MixedDimension::integer(1, 10),
///     MixedDimension::continuous(0.0, 100.0),
/// ])
/// .with_elite_fraction(0.2);
/// let mut opt = MixedCrossEntropyOptimizer::new(&config)?;
/// let mut rng = SeedDeriver::new(MasterSeed::from_u64(7)).proposal_seed(0).rng();
/// for _ in 0..12 {
///     let mut samples: Vec<_> = opt
///         .ask_batch(&mut rng, 32)
///         .into_iter()
///         .map(|pt| {
///             let cat_bonus = if pt[0].as_category() == Some(2) { 10.0 } else { 0.0 };
///             let int_err = (pt[1].as_i64().unwrap_or(0) - 7) as f64;
///             let cont_err = pt[2].as_f64().unwrap_or(0.0) - 42.0;
///             MixedCrossEntropySample::new(pt, cat_bonus - int_err.powi(2) - 0.01 * cont_err.powi(2))
///         })
///         .collect();
///     opt.tell(&mut samples)?;
/// }
/// let best = opt.best().expect("scored samples");
/// assert_eq!(Some(2), best.point[0].as_category());
/// assert_eq!(Some(7), best.point[1].as_i64());
/// assert!((best.point[2].as_f64().unwrap_or(0.0) - 42.0).abs() < 3.0);
/// # Ok::<(), simul::experiment::MixedCrossEntropyError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct MixedCrossEntropyOptimizer {
    /// Per-dimension distribution parameters.
    dims: Vec<DimState>,
    /// Elite fraction in `(0, 1]`.
    elite_fraction: f64,
    /// Smoothing learning rate in `[0, 1]`.
    learning_rate: f64,
    /// Completed update generations.
    generation: u64,
    /// Best sample observed across all generations.
    best: Option<MixedCrossEntropySample>,
}

impl MixedCrossEntropyOptimizer {
    /// Creates a validated mixed-space cross-entropy optimizer.
    ///
    /// # Errors
    ///
    /// Returns [`MixedCrossEntropyError`] when the search space is empty or any
    /// hyperparameter or dimension specification is invalid.
    pub fn new(config: &MixedCrossEntropyConfig) -> Result<Self, MixedCrossEntropyError> {
        if config.dimensions.is_empty() {
            return Err(MixedCrossEntropyError::EmptySearchSpace);
        }
        if !(config.elite_fraction > 0.0 && config.elite_fraction <= 1.0) {
            return Err(MixedCrossEntropyError::InvalidEliteFraction);
        }
        if !(0.0..=1.0).contains(&config.learning_rate) {
            return Err(MixedCrossEntropyError::InvalidLearningRate);
        }
        let mut dims = Vec::with_capacity(config.dimensions.len());
        for (index, spec) in config.dimensions.iter().enumerate() {
            dims.push(build_dim_state(*spec, index)?);
        }
        Ok(Self {
            dims,
            elite_fraction: config.elite_fraction,
            learning_rate: config.learning_rate,
            generation: 0,
            best: None,
        })
    }

    /// Samples one mixed-space candidate point from `rng`.
    #[must_use]
    pub fn ask<Random: Rng + ?Sized>(&self, rng: &mut Random) -> Vec<MixedValue> {
        self.dims.iter().map(|dim| sample_dim(dim, rng)).collect()
    }

    /// Samples `count` mixed-space candidate points in order from `rng`.
    #[must_use]
    pub fn ask_batch<Random: Rng + ?Sized>(
        &self,
        rng: &mut Random,
        count: usize,
    ) -> Vec<Vec<MixedValue>> {
        (0..count).map(|_| self.ask(rng)).collect()
    }

    /// Updates all continuous, circular, integer, and categorical distributions
    /// from the elite subset of `samples`.
    ///
    /// Samples with `NaN` scores are ignored; if none are valid, returns
    /// `Ok(None)` without mutating the optimizer. All non-NaN samples are
    /// validated atomically before any mutation.
    ///
    /// # Errors
    ///
    /// Returns [`MixedCrossEntropyError::DimensionMismatch`] or
    /// [`MixedCrossEntropyError::InvalidSampleCoordinate`] before mutation when
    /// any non-NaN sample does not match the configured search space.
    pub fn tell(
        &mut self,
        samples: &mut [MixedCrossEntropySample],
    ) -> Result<Option<CrossEntropyUpdate>, MixedCrossEntropyError> {
        let valid_samples = validate_mixed_samples(samples, &self.dims)?;
        if valid_samples == 0 {
            return Ok(None);
        }
        let elite_samples = elite_count(valid_samples, self.elite_fraction);
        select_and_order_elites(samples, valid_samples, elite_samples);
        let elites = &samples[..elite_samples];
        let generation_best = &elites[0];
        let best_score = match &self.best {
            Some(best) if best.score > generation_best.score => best.score,
            _ => {
                self.best = Some(generation_best.clone());
                generation_best.score
            }
        };

        if self.learning_rate > 0.0 {
            self.fit(elites);
        }
        self.generation += 1;
        Ok(Some(CrossEntropyUpdate {
            generation: self.generation,
            valid_samples,
            elite_samples,
            generation_best_score: generation_best.score,
            best_score,
        }))
    }

    /// Returns the number of completed updates.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the highest-scoring sample seen so far, if any.
    #[must_use]
    pub const fn best(&self) -> Option<&MixedCrossEntropySample> {
        self.best.as_ref()
    }

    /// Returns the learned probability vector for categorical `dimension`, or
    /// `None` if `dimension` is out of range or not categorical.
    #[must_use]
    pub fn categorical_probabilities(&self, dimension: usize) -> Option<&[f64]> {
        match self.dims.get(dimension)? {
            DimState::Categorical { probabilities, .. } => Some(probabilities),
            DimState::Continuous { .. } | DimState::Circular { .. } | DimState::Integer { .. } => {
                None
            }
        }
    }

    /// Returns the current mean in user coordinates for a continuous, circular,
    /// or integer `dimension`, or `None` if out of range or categorical.
    ///
    /// Integer means are continuous on `[min - 0.5, max + 0.5]`: each integer
    /// `v` owns the unit interval `[v - 0.5, v + 0.5)`.
    #[must_use]
    pub fn dimension_mean(&self, dimension: usize) -> Option<f64> {
        match self.dims.get(dimension)? {
            DimState::Continuous {
                lower, upper, mean, ..
            } => Some(denormalize_linear(*mean, *lower, *upper)),
            DimState::Circular {
                lower, upper, mean, ..
            } => Some(denormalize_circular(*mean, *lower, *upper)),
            DimState::Integer { min, max, mean, .. } => {
                Some(mean.mul_add(integer_bins(*min, *max), *min as f64 - 0.5))
            }
            DimState::Categorical { .. } => None,
        }
    }

    /// Fits all dimensions to `elites` with smoothing weight `learning_rate`.
    fn fit(&mut self, elites: &[MixedCrossEntropySample]) {
        let weights = Smoothing {
            lr: self.learning_rate,
            keep: 1.0 - self.learning_rate,
            inv_n: 1.0 / elites.len() as f64,
        };
        for (dim_index, state) in self.dims.iter_mut().enumerate() {
            fit_dimension(state, elites, dim_index, weights);
        }
    }
}

/// Smoothing weights shared by every dimension in one update.
#[derive(Clone, Copy)]
struct Smoothing {
    /// Weight of the elite statistics.
    lr: f64,
    /// Weight retained by the previous parameters (`1 - lr`).
    keep: f64,
    /// Reciprocal of the elite count.
    inv_n: f64,
}

impl Smoothing {
    /// Blends `std` toward the elite deviation given the elites' summed
    /// squared deviations, floored at `min_std`.
    fn std(self, std: f64, sum_sq: f64, min_std: f64) -> f64 {
        (std * std)
            .mul_add(self.keep, sum_sq * self.inv_n * self.lr)
            .max(0.0)
            .sqrt()
            .max(min_std)
    }
}

/// Fits a single dimension's distribution parameters to `elites`.
fn fit_dimension(
    state: &mut DimState,
    elites: &[MixedCrossEntropySample],
    dim_index: usize,
    weights: Smoothing,
) {
    let floats = || {
        elites
            .iter()
            .filter_map(move |s| s.point[dim_index].as_f64())
    };
    match state {
        DimState::Continuous {
            lower,
            upper,
            mean,
            std,
            min_std,
        } => {
            if *upper <= *lower {
                *mean = 0.0;
                *std = *min_std;
                return;
            }
            let units = floats().map(|v| normalize_to_unit(v, *lower, *upper));
            with_units(units, elites.len(), |units| {
                fit_linear(units, mean, std, *min_std, weights);
            });
        }
        DimState::Circular {
            lower,
            upper,
            mean,
            std,
            min_std,
        } => {
            let units = floats().map(|v| normalize_to_unit(v, *lower, *upper));
            with_units(units, elites.len(), |units| {
                fit_circular(units, mean, std, *min_std, weights);
            });
        }
        DimState::Integer {
            min,
            max,
            mean,
            std,
            min_std,
        } => {
            if *min == *max {
                *mean = 0.5;
                *std = *min_std;
                return;
            }
            let bins = integer_bins(*min, *max);
            let units = elites
                .iter()
                .filter_map(|s| s.point[dim_index].as_i64())
                .map(|v| (v.abs_diff(*min) as f64 + 0.5) / bins);
            with_units(units, elites.len(), |units| {
                fit_linear(units, mean, std, *min_std, weights);
            });
        }
        DimState::Categorical {
            probabilities,
            min_probability,
        } => fit_categorical(probabilities, *min_probability, elites, dim_index, weights),
    }
}

/// Buffers normalized elite values, on the stack when they fit, so each elite
/// is extracted and normalized only once, then passes them to `fit`.
fn with_units(values: impl Iterator<Item = f64>, capacity_hint: usize, fit: impl FnOnce(&[f64])) {
    if capacity_hint <= STACK_ELITE_BUFFER {
        let mut buffer = [0.0_f64; STACK_ELITE_BUFFER];
        let mut count = 0_usize;
        for (slot, u) in buffer.iter_mut().zip(values) {
            *slot = u;
            count += 1;
        }
        fit(&buffer[..count]);
    } else {
        let mut buffer = Vec::with_capacity(capacity_hint);
        buffer.extend(values);
        fit(&buffer);
    }
}

/// Sums the squared `deviation` of each unit value, in order.
#[allow(clippy::suboptimal_flops)]
fn sum_squares(units: &[f64], deviation: impl Fn(f64) -> f64) -> f64 {
    units.iter().fold(-0.0, |sum, &u| {
        let d = deviation(u);
        sum + d * d
    })
}

/// Smoothly fits a linear unit-interval Gaussian to normalized elite values.
fn fit_linear(units: &[f64], mean: &mut f64, std: &mut f64, min_std: f64, weights: Smoothing) {
    let elite_mean = units.iter().fold(-0.0, |sum, &u| sum + u) * weights.inv_n;
    let sum_sq = sum_squares(units, |u| u - elite_mean);
    *mean = mean
        .mul_add(weights.keep, elite_mean * weights.lr)
        .clamp(0.0, 1.0);
    *std = weights.std(*std, sum_sq, min_std);
}

/// Smoothly fits a wrapped unit-interval Gaussian to normalized elite values.
fn fit_circular(units: &[f64], mean: &mut f64, std: &mut f64, min_std: f64, weights: Smoothing) {
    let (sin_sum, cos_sum) = units
        .iter()
        .fold((0.0_f64, 0.0_f64), |(sines, cosines), &u| {
            let (sine, cosine) = (u * TAU).sin_cos();
            (sines + sine, cosines + cosine)
        });
    // Each elite adds rounding error to a resultant that cancels.
    let tolerance = (f64::EPSILON * units.len() as f64).max(1.0e-12);
    let elite_mean = if sin_sum.hypot(cos_sum) <= tolerance {
        *mean
    } else {
        wrap_unit(sin_sum.atan2(cos_sum) / TAU)
    };
    let sum_sq = sum_squares(units, |u| circular_delta_unit(elite_mean, u));
    *mean = if weights.keep <= 0.0 {
        elite_mean
    } else {
        wrap_unit(
            weights
                .lr
                .mul_add(circular_delta_unit(*mean, elite_mean), *mean),
        )
    };
    *std = weights.std(*std, sum_sq, min_std);
}

/// Smoothly fits a categorical probability vector with a per-category floor.
fn fit_categorical(
    probabilities: &mut [f64],
    floor: f64,
    elites: &[MixedCrossEntropySample],
    dim_index: usize,
    weights: Smoothing,
) {
    let k = probabilities.len();
    let mut stack_counts = [0_usize; STACK_CATEGORY_COUNTS];
    let mut heap_counts = Vec::new();
    let counts: &mut [usize] = if k <= STACK_CATEGORY_COUNTS {
        &mut stack_counts[..k]
    } else {
        heap_counts.resize(k, 0);
        &mut heap_counts
    };
    for sample in elites {
        if let Some(cat) = sample.point[dim_index].as_category() {
            counts[cat] += 1;
        }
    }
    let mut total = 0.0_f64;
    for (prob, &count) in probabilities.iter_mut().zip(counts.iter()) {
        let emp = count as f64 * weights.inv_n;
        *prob = prob.mul_add(weights.keep, emp * weights.lr).max(floor);
        total += *prob;
    }
    if total > 0.0 {
        let floor_mass = floor * k as f64;
        let excess_total = total - floor_mass;
        let target_excess = (1.0 - floor_mass).max(0.0);
        if excess_total > 0.0 {
            let scale = target_excess / excess_total;
            for prob in probabilities.iter_mut() {
                *prob = (*prob - floor).mul_add(scale, floor);
            }
        } else {
            probabilities.fill(1.0 / k as f64);
        }
    }
}

/// Validates and normalizes mean/std hyperparameters for a continuous or
/// circular span.
fn normalize_span_gaussian(
    lower: f64,
    upper: f64,
    strict_upper: bool,
    initial_mean: Option<f64>,
    initial_std: Option<f64>,
    min_std: Option<f64>,
    dimension: usize,
) -> Result<(f64, f64, f64), MixedCrossEntropyError> {
    let invalid = MixedCrossEntropyError::InvalidDimension { dimension };
    let bad_order = if strict_upper {
        lower >= upper
    } else {
        lower > upper
    };
    if !lower.is_finite() || !upper.is_finite() || bad_order {
        return Err(invalid);
    }
    let span = upper - lower;
    if !span.is_finite() {
        return Err(invalid);
    }
    if span == 0.0 {
        if let Some(m) = initial_mean {
            if !m.is_finite() || m < lower || m > upper {
                return Err(invalid);
            }
        }
        return Ok((0.0, 0.0, 0.0));
    }
    let raw_mean = initial_mean.unwrap_or_else(|| 0.5_f64.mul_add(span, lower));
    let mean_out = if strict_upper {
        raw_mean < lower || raw_mean >= upper
    } else {
        raw_mean < lower || raw_mean > upper
    };
    if !raw_mean.is_finite() || mean_out {
        return Err(invalid);
    }
    let raw_std = initial_std.unwrap_or(0.25 * span);
    let raw_min = min_std.unwrap_or(1.0e-6 * span);
    if !raw_std.is_finite()
        || raw_std <= 0.0
        || !raw_min.is_finite()
        || raw_min <= 0.0
        || raw_min > raw_std
    {
        return Err(invalid);
    }
    let norm_mean = normalize_to_unit(raw_mean, lower, upper);
    Ok((
        if strict_upper {
            wrap_unit(norm_mean)
        } else {
            norm_mean
        },
        (raw_std / span).min(MAX_UNIT_STD),
        (raw_min / span).min(MAX_UNIT_STD),
    ))
}

/// Validates and converts one [`MixedDimension`] into internal distribution state.
fn build_dim_state(
    spec: MixedDimension,
    dimension: usize,
) -> Result<DimState, MixedCrossEntropyError> {
    let invalid = MixedCrossEntropyError::InvalidDimension { dimension };
    match spec {
        MixedDimension::Continuous {
            lower,
            upper,
            initial_mean,
            initial_std,
            min_std,
        }
        | MixedDimension::Circular {
            lower,
            upper,
            initial_mean,
            initial_std,
            min_std,
        } => {
            let circular = matches!(spec, MixedDimension::Circular { .. });
            let (mean, std, min_std) = normalize_span_gaussian(
                lower,
                upper,
                circular,
                initial_mean,
                initial_std,
                min_std,
                dimension,
            )?;
            Ok(if circular {
                DimState::Circular {
                    lower,
                    upper,
                    mean,
                    std,
                    min_std,
                }
            } else {
                DimState::Continuous {
                    lower,
                    upper,
                    mean,
                    std,
                    min_std,
                }
            })
        }
        MixedDimension::Categorical {
            categories,
            min_probability,
        } => {
            if categories == 0
                || !min_probability.is_finite()
                || min_probability < 0.0
                || min_probability * categories as f64 > 1.0 + 1.0e-12
            {
                return Err(invalid);
            }
            let capped_floor = min_probability.min(1.0 / categories as f64);
            Ok(DimState::Categorical {
                probabilities: vec![1.0 / categories as f64; categories],
                min_probability: capped_floor,
            })
        }
        MixedDimension::Integer { min, max } => {
            if min > max {
                return Err(invalid);
            }
            let varied = min < max;
            Ok(DimState::Integer {
                min,
                max,
                mean: 0.5,
                std: if varied { 0.3 } else { 0.0 },
                // A quarter of one integer bin.
                min_std: if varied {
                    0.25 / integer_bins(min, max)
                } else {
                    0.0
                },
            })
        }
    }
}

/// Samples one coordinate from `state` using `rng`.
fn sample_dim<Random: Rng + ?Sized>(state: &DimState, rng: &mut Random) -> MixedValue {
    match state {
        DimState::Continuous {
            lower,
            upper,
            mean,
            std,
            ..
        } => {
            if *lower >= *upper {
                return MixedValue::Continuous(*lower);
            }
            let z: f64 = rng.sample(StandardNormal);
            let u = reflect_unit(std.mul_add(z, *mean));
            MixedValue::Continuous(denormalize_linear(u, *lower, *upper))
        }
        DimState::Circular {
            lower,
            upper,
            mean,
            std,
            ..
        } => {
            let z: f64 = rng.sample(StandardNormal);
            let u = wrap_unit(std.mul_add(z, *mean));
            MixedValue::Continuous(denormalize_circular(u, *lower, *upper))
        }
        DimState::Categorical { probabilities, .. } => {
            let u: f64 = rng.random();
            let mut cumulative = 0.0;
            for (index, &prob) in probabilities.iter().enumerate() {
                cumulative += prob;
                if u < cumulative {
                    return MixedValue::Category(index);
                }
            }

            // The rounded sum can fall short of a draw just below one.
            let last_possible = probabilities.iter().rposition(|&prob| prob > 0.0);
            MixedValue::Category(last_possible.unwrap_or(0))
        }
        DimState::Integer {
            min,
            max,
            mean,
            std,
            ..
        } => {
            if *min == *max {
                return MixedValue::Integer(*min);
            }
            let z: f64 = rng.sample(StandardNormal);
            let u = reflect_unit(std.mul_add(z, *mean));
            // `u == 1.0` lands one past the last bin; `min(max)` folds it back.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let offset = (u * integer_bins(*min, *max)).floor() as u64;
            MixedValue::Integer(min.saturating_add_unsigned(offset).min(*max))
        }
    }
}

/// Validates every non-NaN sample against `dims` and returns the valid count.
fn validate_mixed_samples(
    samples: &[MixedCrossEntropySample],
    dims: &[DimState],
) -> Result<usize, MixedCrossEntropyError> {
    let mut valid = 0_usize;
    for (sample_idx, sample) in samples.iter().enumerate() {
        if sample.score.is_nan() {
            continue;
        }
        if sample.point.len() != dims.len() {
            return Err(MixedCrossEntropyError::DimensionMismatch {
                sample: sample_idx,
                expected: dims.len(),
                actual: sample.point.len(),
            });
        }
        for (dim_idx, (value, state)) in sample.point.iter().zip(dims).enumerate() {
            let ok = match (value, state) {
                (MixedValue::Continuous(v), DimState::Continuous { lower, upper, .. }) => {
                    *v >= *lower && *v <= *upper
                }
                (MixedValue::Continuous(v), DimState::Circular { lower, upper, .. }) => {
                    *v >= *lower && *v < *upper
                }
                (MixedValue::Category(c), DimState::Categorical { probabilities, .. }) => {
                    *c < probabilities.len()
                }
                (MixedValue::Integer(v), DimState::Integer { min, max, .. }) => {
                    *v >= *min && *v <= *max
                }
                (
                    MixedValue::Continuous(_),
                    DimState::Categorical { .. } | DimState::Integer { .. },
                )
                | (
                    MixedValue::Category(_),
                    DimState::Continuous { .. }
                    | DimState::Circular { .. }
                    | DimState::Integer { .. },
                )
                | (
                    MixedValue::Integer(_),
                    DimState::Continuous { .. }
                    | DimState::Circular { .. }
                    | DimState::Categorical { .. },
                ) => false,
            };
            if !ok {
                return Err(MixedCrossEntropyError::InvalidSampleCoordinate {
                    sample: sample_idx,
                    dimension: dim_idx,
                });
            }
        }
        valid += 1;
    }
    Ok(valid)
}

/// Number of equal-width unit-interval bins for integer dimension
/// `min..=max`.
#[inline]
const fn integer_bins(min: i64, max: i64) -> f64 {
    max.abs_diff(min) as f64 + 1.0
}

/// Maps `value` from `[lower, upper]` into `[0, 1]`.
fn normalize_to_unit(value: f64, lower: f64, upper: f64) -> f64 {
    ((value - lower) / (upper - lower)).clamp(0.0, 1.0)
}

/// Maps `unit` in `[0, 1]` onto `[lower, upper]`, up to rounding.
#[inline]
fn denormalize(unit: f64, lower: f64, upper: f64) -> f64 {
    unit.mul_add(upper - lower, lower)
}

/// Maps `unit` in `[0, 1]` onto `[lower, upper]`.
#[inline]
fn denormalize_linear(unit: f64, lower: f64, upper: f64) -> f64 {
    denormalize(unit, lower, upper).clamp(lower, upper)
}

/// Maps `unit` in `[0, 1)` onto the period `[lower, upper)`.
#[inline]
fn denormalize_circular(unit: f64, lower: f64, upper: f64) -> f64 {
    let value = denormalize(unit, lower, upper);

    if value >= upper {
        lower
    } else {
        value.max(lower)
    }
}

/// Reflects an arbitrary finite real into `[0, 1]`.
#[allow(clippy::manual_range_contains)]
#[inline]
fn reflect_unit(value: f64) -> f64 {
    if value >= 0.0 && value <= 1.0 {
        return value;
    }
    reflect_unit_out_of_domain(value)
}

/// Reflects an out-of-domain value into `[0, 1]` without calling `libm::fmod`.
#[cold]
fn reflect_unit_out_of_domain(value: f64) -> f64 {
    // Bit-identical to `value.rem_euclid(2.0)` for all finite `f64`.
    let remainder = (-2.0_f64)
        .mul_add((value * 0.5).trunc(), value)
        .copysign(value);
    let period = if remainder < 0.0 {
        remainder + 2.0
    } else {
        remainder
    };
    if period <= 1.0 { period } else { 2.0 - period }
}

/// Wraps an arbitrary finite real into `[0, 1)`.
#[allow(clippy::manual_range_contains)]
#[inline]
fn wrap_unit(value: f64) -> f64 {
    if value >= 0.0 && value < 1.0 {
        return value;
    }
    wrap_unit_out_of_domain(value)
}

/// Wraps an out-of-domain value into `[0, 1)` without calling `libm::fmod`.
#[cold]
fn wrap_unit_out_of_domain(value: f64) -> f64 {
    normalize_out_of_domain(value, CrossEntropyDimension::Circular)
}

/// Signed shortest circular displacement from `from` to `to` on `[0, 1)`.
#[allow(clippy::manual_range_contains)]
#[inline]
fn circular_delta_unit(from: f64, to: f64) -> f64 {
    let diff = to - from;
    let mut delta = if diff >= 0.0 && diff < 1.0 {
        diff
    } else if diff > -1.0 && diff < 0.0 {
        diff + 1.0
    } else {
        let remainder = (diff - diff.trunc()).copysign(diff);
        if remainder < 0.0 {
            remainder + 1.0
        } else {
            remainder
        }
    };
    if delta >= 0.5 {
        delta -= 1.0;
    }
    delta
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::missing_docs_in_private_items)]
mod tests {
    use super::*;
    use crate::experiment::{MasterSeed, SeedDeriver};

    #[test]
    fn mixed_optimizer_converges_across_all_four_dimension_types() {
        let config = MixedCrossEntropyConfig::new(vec![
            MixedDimension::categorical(4),
            MixedDimension::integer(-5, 15),
            MixedDimension::continuous(-10.0, 10.0),
            MixedDimension::circular(0.0, 360.0),
        ])
        .with_elite_fraction(0.2)
        .with_learning_rate(0.6);
        let mut opt = MixedCrossEntropyOptimizer::new(&config).expect("valid config");
        let mut rng = SeedDeriver::new(MasterSeed::from_u64(314))
            .proposal_seed(0)
            .rng();

        for _ in 0..20 {
            let mut samples: Vec<_> = opt
                .ask_batch(&mut rng, 48)
                .into_iter()
                .map(|pt| {
                    let cat = pt[0].as_category().expect("cat");
                    let int_val = pt[1].as_i64().expect("int");
                    let cont = pt[2].as_f64().expect("cont");
                    let angle = pt[3].as_f64().expect("angle");
                    // Target: cat == 3, int == 11, cont == -4.5, angle == 355 deg (near wrap!)
                    let cat_score = if cat == 3 { 20.0 } else { 0.0 };
                    let int_pen = ((int_val - 11) as f64).powi(2);
                    let cont_pen = (cont + 4.5).powi(2);
                    let mut ang_diff = (angle - 355.0).rem_euclid(360.0);
                    if ang_diff > 180.0 {
                        ang_diff -= 360.0;
                    }
                    let ang_pen = (ang_diff / 30.0).powi(2);
                    MixedCrossEntropySample::new(pt, cat_score - int_pen - cont_pen - ang_pen)
                })
                .collect();
            opt.tell(&mut samples).expect("tell");
        }

        let probs = opt.categorical_probabilities(0).expect("cat probs");
        assert!(
            probs[3] > 0.85,
            "expected category 3 to dominate: {probs:?}"
        );
        let best = opt.best().expect("best");
        assert_eq!(Some(3), best.point[0].as_category());
        assert_eq!(Some(11), best.point[1].as_i64());
        assert!((best.point[2].as_f64().expect("cont") + 4.5).abs() < 0.5);
    }

    #[test]
    fn mixed_optimizer_rejects_invalid_configs_and_samples_atomically() {
        assert_eq!(
            Err(MixedCrossEntropyError::EmptySearchSpace),
            MixedCrossEntropyOptimizer::new(&MixedCrossEntropyConfig::new(vec![]))
        );
        assert_eq!(
            Err(MixedCrossEntropyError::InvalidDimension { dimension: 0 }),
            MixedCrossEntropyOptimizer::new(&MixedCrossEntropyConfig::new(vec![
                MixedDimension::categorical(0)
            ]))
        );
        assert_eq!(
            Err(MixedCrossEntropyError::InvalidDimension { dimension: 0 }),
            MixedCrossEntropyOptimizer::new(&MixedCrossEntropyConfig::new(vec![
                MixedDimension::integer(10, 5)
            ]))
        );

        let mut opt = MixedCrossEntropyOptimizer::new(&MixedCrossEntropyConfig::new(vec![
            MixedDimension::categorical(2),
            MixedDimension::integer(0, 5),
        ]))
        .expect("valid");
        let mut bad = vec![MixedCrossEntropySample::new(
            vec![MixedValue::Category(2), MixedValue::Integer(1)],
            1.0,
        )];
        let err = opt
            .tell(&mut bad)
            .expect_err("out-of-range category must fail");
        assert_eq!(
            MixedCrossEntropyError::InvalidSampleCoordinate {
                sample: 0,
                dimension: 0,
            },
            err
        );
        assert_eq!(0, opt.generation());
        assert_eq!(None, opt.best());
        assert_ne!("", err.to_string());
    }

    /// Builds a one-dimensional optimizer that refits fully to every sample.
    fn full_refit(dimension: MixedDimension) -> MixedCrossEntropyOptimizer {
        let config = MixedCrossEntropyConfig::new(vec![dimension])
            .with_elite_fraction(1.0)
            .with_learning_rate(1.0);

        MixedCrossEntropyOptimizer::new(&config).expect("valid config")
    }

    #[test]
    fn the_reported_mean_lies_within_the_dimension_bounds() {
        for (lower, upper) in [(-820.6, 163.8), (-755.3, 929.1), (250.2, 891.9)] {
            let opt = full_refit(MixedDimension::Continuous {
                lower,
                upper,
                initial_mean: Some(upper),
                initial_std: None,
                min_std: None,
            });
            let mean = opt.dimension_mean(0).expect("mean");
            assert!(
                (lower..=upper).contains(&mean),
                "[{lower}, {upper}]: {mean}"
            );
        }

        for (lower, upper) in [(-335.3, 415.4), (-383.0, 350.7), (-633.2, 792.1)] {
            let opt = full_refit(MixedDimension::Circular {
                lower,
                upper,
                initial_mean: Some(upper.next_down()),
                initial_std: None,
                min_std: None,
            });
            let mean = opt.dimension_mean(0).expect("mean");
            assert!((lower..upper).contains(&mean), "[{lower}, {upper}): {mean}");
        }
    }

    #[test]
    fn a_very_wide_initial_deviation_samples_the_whole_range() {
        for initial_std in [1.0e17, 1.0e200, f64::MAX] {
            for circular in [false, true] {
                let (lower, upper) = (0.0, 0.01);
                let (initial_mean, initial_std, min_std) = (None, Some(initial_std), None);
                let opt = full_refit(if circular {
                    MixedDimension::Circular {
                        lower,
                        upper,
                        initial_mean,
                        initial_std,
                        min_std,
                    }
                } else {
                    MixedDimension::Continuous {
                        lower,
                        upper,
                        initial_mean,
                        initial_std,
                        min_std,
                    }
                });
                let mut rng = SeedDeriver::new(MasterSeed::from_u64(17))
                    .proposal_seed(0)
                    .rng();
                let mut quarters = [0_usize; 4];

                for point in opt.ask_batch(&mut rng, 400) {
                    let unit = point[0].as_f64().expect("continuous") / upper;
                    let quarter = [0.25, 0.5, 0.75]
                        .iter()
                        .filter(|&&edge| unit >= edge)
                        .count();
                    quarters[quarter] += 1;
                }

                assert!(
                    quarters.iter().all(|&count| (60..=140).contains(&count)),
                    "std {initial_std:?}, circular {circular}: {quarters:?}"
                );
            }
        }
    }

    #[test]
    fn a_draw_just_below_one_never_picks_an_impossible_category() {
        /// Generator whose uniform draws are all `1 - 2^-53`.
        struct Highest;
        impl rand::TryRng for Highest {
            type Error = std::convert::Infallible;

            fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
                Ok(u32::MAX)
            }

            fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
                Ok(u64::MAX)
            }

            fn try_fill_bytes(&mut self, bytes: &mut [u8]) -> Result<(), Self::Error> {
                bytes.fill(u8::MAX);
                Ok(())
            }
        }

        // 0.7 + 0.2 + 0.1 rounds to less than one.
        let mut opt = full_refit(MixedDimension::categorical_with_floor(4, 0.0));
        let mut samples: Vec<_> = [0, 0, 0, 0, 0, 0, 0, 1, 1, 2]
            .into_iter()
            .map(|category| MixedCrossEntropySample::new(vec![MixedValue::Category(category)], 1.0))
            .collect();
        opt.tell(&mut samples).expect("tell");
        let impossible = opt.categorical_probabilities(0).expect("probabilities")[3];
        assert_eq!(0.0_f64.to_bits(), impossible.to_bits());
        assert_eq!(vec![MixedValue::Category(2)], opt.ask(&mut Highest));
    }

    #[test]
    fn opposite_elites_keep_the_circular_mean_at_any_count() {
        for count in [2, 20_000] {
            let mut opt = full_refit(MixedDimension::Circular {
                lower: 0.0,
                upper: 1.0,
                initial_mean: Some(0.3),
                initial_std: None,
                min_std: None,
            });
            let mut samples: Vec<_> = (0..count)
                .map(|index| {
                    let angle = if index % 2 == 0 { 0.0 } else { 0.5 };
                    MixedCrossEntropySample::new(vec![MixedValue::Continuous(angle)], 1.0)
                })
                .collect();
            opt.tell(&mut samples).expect("tell");
            let mean = opt.dimension_mean(0).expect("mean");
            assert!((mean - 0.3).abs() < 1e-12, "{count} elites: mean {mean}");
        }
    }

    #[test]
    fn mixed_unit_projections_match_rem_euclid_bit_for_bit() {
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
            f64::from_bits(1.0_f64.to_bits() - 1),
            -f64::from_bits(1.0_f64.to_bits() - 1),
            ((1_u64 << 52) as f64) - 0.5,
            -((1_u64 << 52) as f64),
            (1_u64 << 53) as f64,
            -((1_u64 << 53) as f64),
            f64::MAX,
            -f64::MAX,
        ];

        for v in cases {
            let p = v.rem_euclid(2.0);
            let expected_reflect = if p <= 1.0 { p } else { 2.0 - p };
            assert_eq!(expected_reflect.to_bits(), reflect_unit(v).to_bits());

            let w = v.rem_euclid(1.0);
            let expected_wrap = if w >= 1.0 { 0.0 } else { w };
            assert_eq!(expected_wrap.to_bits(), wrap_unit(v).to_bits());
        }

        let unit = [
            0.0,
            -0.0,
            1.0e-20,
            0.25,
            0.5,
            0.75,
            f64::from_bits(1.0_f64.to_bits() - 1),
            1.0,
        ];
        for a in unit {
            for b in unit {
                let mut expected = (b - a).rem_euclid(1.0);
                if expected >= 0.5 {
                    expected -= 1.0;
                }
                assert_eq!(expected.to_bits(), circular_delta_unit(a, b).to_bits());
            }
        }
    }

    #[test]
    fn mixed_tell_selection_matches_full_sort_with_ties_and_nans() {
        let config = MixedCrossEntropyConfig::new(vec![
            MixedDimension::categorical(3),
            MixedDimension::integer(0, 10),
            MixedDimension::continuous(0.0, 1.0),
            MixedDimension::circular(0.0, 1.0),
        ])
        .with_learning_rate(0.7);
        for (size, elite_frac) in [(10, 0.2), (32, 0.01), (32, 0.06), (32, 0.25), (32, 1.0)] {
            let mut rng = SeedDeriver::new(MasterSeed::from_u64(size as u64))
                .proposal_seed(0)
                .rng();
            let mut opt_a =
                MixedCrossEntropyOptimizer::new(&config.clone().with_elite_fraction(elite_frac))
                    .expect("valid");
            let mut opt_b = opt_a.clone();
            let mut samples_a: Vec<_> = opt_a
                .ask_batch(&mut rng, size)
                .into_iter()
                .enumerate()
                .map(|(i, pt)| {
                    let score = if i % 7 == 0 { f64::NAN } else { (i % 4) as f64 };
                    MixedCrossEntropySample::new(pt, score)
                })
                .collect();
            let mut samples_b = samples_a.clone();
            samples_b.reverse();
            let ua = opt_a.tell(&mut samples_a).expect("tell a");
            let ub = opt_b.tell(&mut samples_b).expect("tell b");
            assert_eq!(ua, ub);
            assert_eq!(opt_a, opt_b);
        }
    }

    #[test]
    fn mixed_integer_bins_are_equal_width_including_endpoints() {
        // A very wide reflected Gaussian is ~uniform on [0, 1], so every integer
        // must be drawn at ~1/5 rate; rounding would halve the endpoints' rate.
        let state = DimState::Integer {
            min: -2,
            max: 2,
            mean: 0.5,
            std: 10.0,
            min_std: 0.0,
        };
        let mut rng = SeedDeriver::new(MasterSeed::from_u64(11))
            .proposal_seed(0)
            .rng();
        let draws = 50_000_usize;
        let mut counts = [0_usize; 5];
        for _ in 0..draws {
            let value = sample_dim(&state, &mut rng).as_i64().expect("integer");
            counts[usize::try_from(value + 2).expect("in range")] += 1;
        }
        let expected = draws as f64 / 5.0;
        for (offset, &count) in counts.iter().enumerate() {
            assert!(
                (count as f64 - expected).abs() < 0.1 * expected,
                "integer {offset} - 2 drawn {count} times; expected ~{expected}: {counts:?}"
            );
        }
    }

    #[test]
    fn mixed_integer_fit_mean_and_sampling_share_one_mapping() {
        let config = MixedCrossEntropyConfig::new(vec![MixedDimension::integer(0, 9)])
            .with_elite_fraction(1.0)
            .with_learning_rate(1.0);
        let fresh = MixedCrossEntropyOptimizer::new(&config).expect("valid");
        assert!((fresh.dimension_mean(0).expect("mean") - 4.5).abs() < 1e-12);
        let mut rng = SeedDeriver::new(MasterSeed::from_u64(5))
            .proposal_seed(0)
            .rng();
        for target in [0, 4, 9] {
            let mut opt = fresh.clone();
            let mut samples: Vec<_> = (0..8)
                .map(|_| MixedCrossEntropySample::new(vec![MixedValue::Integer(target)], 1.0))
                .collect();
            opt.tell(&mut samples).expect("tell");
            let mean = opt.dimension_mean(0).expect("mean");
            assert!(
                (mean - target as f64).abs() < 1e-9,
                "target {target}: mean {mean}"
            );
            // The std floor is a quarter bin, so nearly every draw stays on target.
            let hits = opt
                .ask_batch(&mut rng, 1000)
                .iter()
                .filter(|pt| pt[0].as_i64() == Some(target))
                .count();
            assert!(hits >= 900, "target {target}: {hits}/1000 draws on target");
        }
    }
}
