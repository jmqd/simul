//! The washroom simulation, and the Bayesian estimate built from its runs.
//!
//! Each trial draws a washroom from the prior, simulates it up to the moment
//! you arrive, and is dropped unless every stall is taken and the line has the
//! length you see. Surviving trials are draws from the posterior, and run on
//! until you get a stall.

use std::error::Error;

use rand_distr::{Distribution, Exp1, StandardNormal};
use simul::agent::{Agent, AgentContext, AgentInitializer};
use simul::experiment::{
    CandidateId, FixedReplications, MasterSeed, TrialContext, TrialRecord, TrialSpec, TrialStream,
};
use simul::message::Message;
use simul::{DiscreteTime, Halt, Simulation, SimulationError};

use crate::usage::{Profile, StallTime};

/// Median and log standard deviation of the busy-hour load: the fraction of
/// stall time that arrivals would fill at a typical stall time. Taken from five
/// busy washrooms: 0.36, 0.44 [4], 0.79, 0.81 [3], and 1.14 [5].
pub(crate) const LOAD_PRIOR: (f64, f64) = (0.65, 0.48);

/// Trials per batch.
const BATCH: u32 = 5_000;
/// Batches to try before giving up on seeing the requested line.
const MAX_BATCHES: u64 = 400;

/// Results of one batch of trials.
type Records = Vec<TrialRecord<Option<Match>, SimulationError>>;

/// What you see on arrival, and what is assumed about the washroom.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scene {
    /// Published stall times for this kind of washroom.
    pub(crate) profile: Profile,
    /// Number of stalls in use, all serving one line.
    pub(crate) stalls: u32,
    /// People in line ahead of you.
    pub(crate) ahead: u32,
    /// Seconds the washroom has been busy before you arrive.
    pub(crate) busy_secs: DiscreteTime,
    /// Seconds between one person unlocking a stall and the next locking it.
    pub(crate) turnover_secs: f64,
}

/// One simulated washroom that matched the scene.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Match {
    /// Importance weight.
    weight: f64,
    /// Seconds you waited for a stall.
    pub(crate) wait_secs: f64,
    /// This washroom's mean stall time over that of a typical one.
    pub(crate) slowness: f64,
    /// Arrivals as a fraction of capacity at the typical stall time.
    pub(crate) load: f64,
}

/// Messages between the street and the washroom.
#[derive(Clone, Copy, Debug)]
enum Event {
    /// Someone joins the line.
    Arrival,
    /// You join the line.
    YourArrival,
    /// A stall is free for the next person.
    StallFree,
}

/// Sends people to the washroom at random, and you last.
#[derive(Clone, Debug)]
struct Street {
    /// Time of the next arrival, in seconds.
    next_arrival: f64,
    /// Mean seconds between arrivals.
    mean_gap: f64,
    /// Tick at which you arrive.
    your_arrival: DiscreteTime,
}

impl Agent<Event> for Street {
    fn on_tick(&mut self, ctx: &mut AgentContext<'_, Event>) {
        let now = ctx.time();
        let mut rng = ctx.rng();

        while whole_secs(self.next_arrival) <= now {
            ctx.send("washroom", Event::Arrival);
            let gap: f64 = Exp1.sample(&mut rng);
            self.next_arrival = gap.mul_add(self.mean_gap, self.next_arrival);
        }

        if now >= self.your_arrival {
            ctx.send("washroom", Event::YourArrival);
            // Nobody who comes later can change your wait.
            ctx.sleep_for(DiscreteTime::MAX - now);
        } else {
            ctx.sleep_for(whole_secs(self.next_arrival).min(self.your_arrival) - now);
        }
    }
}

/// The stalls and the single line in front of them.
#[derive(Clone, Debug)]
struct Washroom {
    /// Stall times at this particular washroom.
    time: StallTime,
    /// Seconds to swap occupants.
    turnover_secs: f64,
    /// Stalls nobody is using.
    free: u32,
    /// People in line, ahead of you once you have joined.
    line: u32,
    /// Line length that matches what you see.
    ahead: u32,
    /// Tick at which you joined the line.
    joined: Option<DiscreteTime>,
    /// Seconds you waited, once you have a stall.
    waited: Option<DiscreteTime>,
}

impl Washroom {
    /// Puts someone in a stall until their stay and the swap are over.
    fn occupy(&self, ctx: &mut AgentContext<'_, Event>) {
        let secs = self.time.sample(&mut ctx.rng()) + self.turnover_secs;
        ctx.send_after(whole_secs(secs), ctx.id(), Event::StallFree);
    }
}

impl Agent<Event> for Washroom {
    fn on_message(&mut self, ctx: &mut AgentContext<'_, Event>, message: &Message<Event>) {
        match message.payload {
            Event::Arrival if self.free > 0 => {
                self.free -= 1;
                self.occupy(ctx);
            }
            Event::Arrival => self.line += 1,
            Event::YourArrival if self.free == 0 && self.line == self.ahead => {
                self.joined = Some(ctx.time());
            }
            Event::YourArrival => ctx.send_halt_interrupt("the line differs from yours"),
            Event::StallFree if self.line > 0 => {
                self.line -= 1;
                self.occupy(ctx);
            }
            Event::StallFree => match self.joined {
                Some(joined) => {
                    if self.waited.is_none() {
                        self.waited = Some(ctx.time() - joined);
                        ctx.send_halt_interrupt("you have a stall");
                    }
                }
                None => self.free += 1,
            },
        }
    }
}

/// Rounds a positive duration up to at least one tick.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "durations are positive and far below u64::MAX seconds"
)]
fn whole_secs(secs: f64) -> DiscreteTime {
    secs.ceil().max(1.0) as DiscreteTime
}

/// Draws a log load and its importance weight against [`LOAD_PRIOR`].
///
/// Long lines are rare at prior loads, so half the draws are centred on the
/// load that would build this line. Keeping the other half on the prior caps
/// every weight at 2.
fn draw_log_load(scene: &Scene, noise: (f64, f64)) -> (f64, f64) {
    let (median, sd) = LOAD_PRIOR;
    let capacity = scene.busy_secs as f64 * f64::from(scene.stalls);
    let building = f64::from(scene.ahead).mul_add(scene.profile.time.mean_secs() / capacity, 1.0);
    let prior = median.ln();
    let shifted = prior.max(building.ln());
    let (pick, z) = noise;
    let log_load = sd.mul_add(z, if pick < 0.5 { prior } else { shifted });
    // Log of the shifted normal density over the prior's, at equal spread.
    let log_ratio = (shifted - prior) * (log_load - f64::midpoint(prior, shifted)) / (sd * sd);

    (log_load, 2.0 / (1.0 + log_ratio.exp()))
}

/// Simulates one washroom from the prior; `None` if its line differs from
/// yours.
fn run_trial(scene: &Scene, context: &TrialContext) -> Result<Option<Match>, SimulationError> {
    let mut rng = context.common_rng(TrialStream::LayoutNoise, "washroom");
    let z: f64 = StandardNormal.sample(&mut rng);
    let slowness = (scene.profile.site_sd * z).exp();
    let noise = (rng.uniform_f64(), StandardNormal.sample(&mut rng));
    let (log_load, weight) = draw_log_load(scene, noise);
    let load = log_load.exp();

    let mean_gap = scene.profile.time.mean_secs() / (load * f64::from(scene.stalls));
    let first: f64 = Exp1.sample(&mut rng);
    let mut simulation = Simulation::builder(Halt::Never)
        .trial(context)
        .agents([
            AgentInitializer::proactive(
                "street",
                Street {
                    next_arrival: first * mean_gap,
                    mean_gap,
                    your_arrival: scene.busy_secs,
                },
            ),
            AgentInitializer::reactive(
                "washroom",
                Washroom {
                    time: scene.profile.time.scaled(slowness),
                    turnover_secs: scene.turnover_secs,
                    free: scene.stalls,
                    line: 0,
                    ahead: scene.ahead,
                    joined: None,
                    waited: None,
                },
            )
            .drain_all_messages(),
        ])
        .build()?;
    simulation.run();

    Ok(simulation
        .find_by_name("washroom")
        .and_then(|agent| agent.downcast_ref::<Washroom>())
        .and_then(|washroom| washroom.waited)
        .map(|waited| Match {
            weight,
            wait_secs: waited as f64,
            slowness,
            load,
        }))
}

/// Runs a batch in parallel when the `parallel` feature is on, with equal
/// results.
fn run_batch<'a>(
    seed: MasterSeed,
    trials: impl IntoIterator<Item = TrialSpec<&'a Scene>>,
) -> Result<Records, Box<dyn Error>> {
    #[cfg(feature = "parallel")]
    {
        use std::num::NonZeroUsize;
        let workers = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);

        Ok(simul::experiment::run_parallel(
            seed,
            trials,
            simul::experiment::ParallelConfig::new(workers, NonZeroUsize::MAX),
            || Ok::<(), std::convert::Infallible>(()),
            |(), scene, context| run_trial(scene, context),
        )?)
    }

    #[cfg(not(feature = "parallel"))]
    {
        Ok(simul::experiment::run_serial(
            seed,
            trials,
            |scene, context| run_trial(scene, context),
        )?)
    }
}

/// Weighted posterior draws for one [`Scene`].
#[derive(Clone, Debug, Default)]
pub(crate) struct Estimate {
    /// Washrooms that matched the scene.
    matches: Vec<Match>,
    /// Sum of the weights.
    total: f64,
    /// Batches simulated.
    batches: u64,
}

impl Estimate {
    /// Simulates one more batch and keeps the washrooms that match `scene`.
    ///
    /// # Errors
    ///
    /// Fails if a simulation cannot be built or run.
    pub(crate) fn add_batch(&mut self, scene: &Scene, seed: u64) -> Result<(), Box<dyn Error>> {
        let trials = FixedReplications::new(BATCH, self.batches)
            .trials(CandidateId::new(self.batches), scene);

        for record in run_batch(MasterSeed::from_u64(seed), trials)? {
            if let Some(matched) = record.result? {
                self.total += matched.weight;
                self.matches.push(matched);
            }
        }

        self.batches += 1;

        Ok(())
    }

    /// Number of washrooms simulated.
    pub(crate) fn simulated(&self) -> u64 {
        self.batches * u64::from(BATCH)
    }

    /// Posterior quantile `p` of `value`, or NaN before anything matches.
    pub(crate) fn quantile(&self, p: f64, value: impl Fn(&Match) -> f64) -> f64 {
        let mut points: Vec<(f64, f64)> =
            self.matches.iter().map(|m| (value(m), m.weight)).collect();
        points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut seen = 0.0;

        points
            .iter()
            .find(|(_, weight)| {
                seen += weight;
                seen >= p * self.total
            })
            .or_else(|| points.last())
            .map_or(f64::NAN, |&(value, _)| value)
    }

    /// Posterior probability of waiting longer than `secs`, or NaN before
    /// anything matches.
    pub(crate) fn chance_over(&self, secs: f64) -> f64 {
        let within: f64 = self
            .matches
            .iter()
            .filter(|m| m.wait_secs <= secs)
            .map(|m| m.weight)
            .sum();

        1.0 - within / self.total
    }

    /// Number of equally weighted draws worth the same as these.
    pub(crate) fn effective_matches(&self) -> f64 {
        let squares: f64 = self.matches.iter().map(|m| m.weight * m.weight).sum();

        if squares > 0.0 {
            self.total * self.total / squares
        } else {
            0.0
        }
    }
}

/// Estimates your wait, simulating until `target` effective washrooms match the
/// scene.
///
/// # Errors
///
/// Fails if a simulation cannot be built or run, or if the line is so unlikely
/// that fewer than a fifth of `target` match before the trials run out.
pub(crate) fn estimate(scene: &Scene, seed: u64, target: f64) -> Result<Estimate, Box<dyn Error>> {
    let mut estimate = Estimate::default();

    while estimate.batches < MAX_BATCHES && estimate.effective_matches() < target {
        estimate.add_batch(scene, seed)?;
    }

    if estimate.effective_matches() < target / 5.0 {
        return Err(format!(
            "--ahead {} with --stalls {} and --busy-mins {} is too unlikely to estimate: \
             {} of {} simulated washrooms matched; try a longer --busy-mins",
            scene.ahead,
            scene.stalls,
            scene.busy_secs as f64 / 60.0,
            estimate.matches.len(),
            estimate.simulated(),
        )
        .into());
    }

    Ok(estimate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usage::{Day, Fixture, Region, Season, Setting, Sex, Venue, profile};

    /// A women's office washroom after a short rush, where sites differ a lot.
    fn office(stalls: u32, ahead: u32) -> Scene {
        let setting = Setting {
            sex: Sex::Women,
            venue: Venue::Office,
            region: Region::Japan,
            season: Season::YearRound,
            day: Day::Any,
            fixture: Fixture::Seat,
        };

        let mut profile = profile(setting).unwrap_or_else(|error| panic!("{error}"));
        profile.site_sd = 0.5;

        Scene {
            profile,
            stalls,
            ahead,
            busy_secs: 900,
            turnover_secs: 5.0,
        }
    }

    /// Posterior medians of the wait and of the washroom's slowness.
    fn medians(scene: &Scene) -> (f64, f64) {
        let estimate = estimate(scene, 7, 300.0).unwrap_or_else(|error| panic!("{error}"));

        (
            estimate.quantile(0.5, |m| m.wait_secs),
            estimate.quantile(0.5, |m| m.slowness),
        )
    }

    #[test]
    fn no_match_means_no_answer_rather_than_no_chance_of_a_wait() {
        let nothing = Estimate::default();
        assert!(nothing.quantile(0.5, |m| m.wait_secs).is_nan());
        assert!(nothing.chance_over(60.0).is_nan());
    }

    #[test]
    fn a_longer_line_means_a_longer_wait_and_a_slower_washroom() {
        let (short_wait, short_slowness) = medians(&office(2, 1));
        let (long_wait, long_slowness) = medians(&office(2, 6));
        assert!(long_wait > 2.0 * short_wait, "{short_wait} {long_wait}");
        assert!(
            long_slowness > 1.1 * short_slowness,
            "{short_slowness} {long_slowness}"
        );
    }

    #[test]
    fn more_stalls_shorten_the_wait_behind_the_same_line() {
        let (few, _) = medians(&office(1, 2));
        let (many, _) = medians(&office(3, 2));
        assert!(few > 2.0 * many, "{few} {many}");
    }
}
