//! Published measurements of how long people occupy a toilet stall, door closed
//! to door open. Bracketed numbers refer to the sources in `README.md`.

use std::fmt;

use rand_distr::{Distribution, StandardNormal};
use simul::experiment::TrialRng;

/// Shortest and longest stays the door sensors counted as real use [1].
const SENSOR_RANGE_SECS: (f64, f64) = (10.0, 7_200.0);

/// Whose stalls the line is for. Men's urinals are not modelled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Sex {
    /// Women's stalls.
    Women,
    /// Men's stalls.
    Men,
}

/// Kind of building the washroom is in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Venue {
    /// Single-company office floor.
    Office,
    /// University building near lecture rooms.
    University,
    /// International airport.
    Airport,
    /// Shopping mall or station building.
    Mall,
    /// Railway station, inside the ticket gates.
    Station,
    /// Motorway service area.
    RestArea,
    /// Theatre during an intermission.
    Theatre,
}

/// Where in the world the washroom is.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Region {
    /// Measured directly by door sensors, 2017-2024.
    Japan,
    /// United States and Canada.
    NorthAmerica,
    /// United Kingdom.
    Uk,
    /// Taiwan.
    Taiwan,
}

/// Season, which acts through clothing and luggage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Season {
    /// Average over the year.
    YearRound,
    /// Coldest month.
    Winter,
    /// Hottest month.
    Summer,
}

/// Kind of day.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Day {
    /// Average over the week.
    Any,
    /// Working day.
    Weekday,
    /// Weekend or public holiday.
    Weekend,
}

/// Kind of toilet in the stall.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Fixture {
    /// Western-style seat.
    Seat,
    /// Squat toilet.
    Squat,
}

/// Everything that selects a stall-time distribution.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Setting {
    /// Whose stalls.
    pub(crate) sex: Sex,
    /// Kind of building.
    pub(crate) venue: Venue,
    /// Part of the world.
    pub(crate) region: Region,
    /// Season.
    pub(crate) season: Season,
    /// Kind of day.
    pub(crate) day: Day,
    /// Kind of toilet.
    pub(crate) fixture: Fixture,
}

/// A setting for which one of the factors has no source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct NoData(&'static str);

impl fmt::Display for NoData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for NoData {}

/// Two-lognormal mixture of short and long stays. It beat a single lognormal
/// and a gamma for both sexes at all six measured sites [1].
#[derive(Clone, Copy, Debug)]
pub(crate) struct StallTime {
    /// Fraction of stays drawn from the short component.
    short_share: f64,
    /// Mean and standard deviation of log-seconds for short stays.
    short: (f64, f64),
    /// Mean and standard deviation of log-seconds for long stays.
    long: (f64, f64),
}

impl StallTime {
    /// Mean stay in seconds.
    pub(crate) fn mean_secs(&self) -> f64 {
        let mean = |(mu, sigma): (f64, f64)| (sigma * sigma).mul_add(0.5, mu).exp();

        self.short_share
            .mul_add(mean(self.short), (1.0 - self.short_share) * mean(self.long))
    }

    /// Probability density of a stay of `secs` seconds, per second.
    pub(crate) fn density(&self, secs: f64) -> f64 {
        let lognormal = |(mu, sigma): (f64, f64)| {
            let z = (secs.ln() - mu) / sigma;
            (-0.5 * z * z).exp() / (secs * sigma * std::f64::consts::TAU.sqrt())
        };

        self.short_share.mul_add(
            lognormal(self.short),
            (1.0 - self.short_share) * lognormal(self.long),
        )
    }

    /// The same shape with every stay `factor` times as long.
    pub(crate) fn scaled(self, factor: f64) -> Self {
        let shift = factor.ln();

        Self {
            short: (self.short.0 + shift, self.short.1),
            long: (self.long.0 + shift, self.long.1),
            ..self
        }
    }

    /// Draws one stay in seconds.
    pub(crate) fn sample(&self, rng: &mut TrialRng) -> f64 {
        let (mu, sigma) = if rng.uniform_f64() < self.short_share {
            self.short
        } else {
            self.long
        };
        let z: f64 = StandardNormal.sample(rng);
        let (shortest, longest) = SENSOR_RANGE_SECS;
        sigma.mul_add(z, mu).exp().clamp(shortest, longest)
    }
}

/// What the sources say about one [`Setting`] before anyone sees the line.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Profile {
    /// Stall times at a typical washroom of this kind.
    pub(crate) time: StallTime,
    /// Spread of the log mean stall time from one washroom to another.
    pub(crate) site_sd: f64,
}

/// Looks up the stall times for `setting`, or explains which factor is missing.
///
/// Multiplies the venue's mean by separately measured factors, which assumes
/// that they act independently.
pub(crate) fn profile(setting: Setting) -> Result<Profile, NoData> {
    let shape = shape(setting.sex, setting.venue);
    let mean = japan_mean_secs(setting.sex, setting.venue)
        * region_factor(setting.sex, setting.region)?
        * season_factor(setting.sex, setting.season)
        * day_factor(setting.sex, setting.venue, setting.day)?
        * fixture_factor(setting.sex, setting.fixture);
    let site_sd = site_sd(setting.sex, setting.venue);

    Ok(Profile {
        time: shape.scaled(mean / shape.mean_secs()),
        site_sd: match setting.region {
            Region::Japan => site_sd,
            // The factor rests on one or two sites, so the level carries their
            // site-to-site spread on top of this washroom's own.
            Region::NorthAmerica | Region::Uk | Region::Taiwan => {
                site_sd * std::f64::consts::SQRT_2
            }
        },
    })
}

/// Fitted mixtures for sites A, C, D, and F in [1], figure 11. Malls, rest
/// areas, and theatres have no published fit and borrow the airport's.
const fn shape(sex: Sex, venue: Venue) -> StallTime {
    let (short_share, short, long) = match (sex, venue) {
        (Sex::Women, Venue::Office) => (0.73, (4.16, 0.50), (5.24, 0.79)),
        (Sex::Women, Venue::University) => (0.82, (4.19, 0.49), (5.63, 0.56)),
        (Sex::Women, Venue::Airport | Venue::Mall | Venue::RestArea | Venue::Theatre) => {
            (0.81, (4.37, 0.49), (5.44, 0.59))
        }
        (Sex::Women, Venue::Station) => (0.50, (4.49, 0.36), (5.08, 0.80)),
        (Sex::Men, Venue::Office) => (0.16, (4.90, 1.05), (5.60, 0.72)),
        (Sex::Men, Venue::University) => (0.13, (4.89, 1.05), (5.63, 0.68)),
        (Sex::Men, Venue::Airport | Venue::Mall | Venue::RestArea | Venue::Theatre) => {
            (0.36, (4.88, 0.86), (5.73, 0.61))
        }
        (Sex::Men, Venue::Station) => (0.24, (4.86, 0.87), (5.70, 0.67)),
    };

    StallTime {
        short_share,
        short,
        long,
    }
}

/// Mean stall time in Japan for a Western-style seat, averaged over the year.
const fn japan_mean_secs(sex: Sex, venue: Venue) -> f64 {
    match (sex, venue) {
        // Geometric mean of six offices: 125, 85, 79, 154, 82, 84 [2].
        (Sex::Women, Venue::Office) => 98.0,
        // Six offices: 342, 318, 346, 385, 331, 251 [2].
        (Sex::Men, Venue::Office) => 326.0,
        (Sex::Women, Venue::University) => 124.0, // [2]
        (Sex::Men, Venue::University) => 353.0,   // [2]
        // Four airport washrooms: 126, 136 [1], 114, 117 [3].
        (Sex::Women, Venue::Airport) => 123.0,
        // Four airport washrooms: 313, 320 [1], 283, 281 [3].
        (Sex::Men, Venue::Airport) => 299.0,
        (Sex::Women, Venue::Mall) => 133.0, // [4]
        (Sex::Men, Venue::Mall) => 329.0,   // [4]
        // Two stations: 173 [2], 159 [5].
        (Sex::Women, Venue::Station) => 166.0,
        (Sex::Men, Venue::Station) => 368.0,    // [2]
        (Sex::Women, Venue::RestArea) => 117.0, // [6]
        (Sex::Men, Venue::RestArea) => 264.0,   // [6]
        // The mall mean times 75/92, the ratio of a Canadian theatre to a
        // Canadian mall timed by the same author [7, 8]. The theatre timed only
        // 9 men, so men take the women's ratio.
        (Sex::Women, Venue::Theatre) => 108.0,
        (Sex::Men, Venue::Theatre) => 268.0,
    }
}

/// Stall time relative to Japan in the same era.
///
/// The other regions' in-stall timings date from 1971-2006, and Japanese times
/// have grown since, so each is divided by the Japanese figure of its own time
/// [9], not by today's. This assumes times grew equally everywhere.
const fn region_factor(sex: Sex, region: Region) -> Result<f64, NoData> {
    match (region, sex) {
        (Region::Japan, Sex::Women | Sex::Men) => Ok(1.0),
        // Canadian mall 92 s [7] against 90 s.
        (Region::NorthAmerica, Sex::Women) => Ok(1.02),
        // Canadian mall 221 s against 240 s [7]; US-authored airport study 289 s
        // [10] against 300 s for offices. Japan has no airport figure from that
        // era; against its malls' 240 s the factor would be 1.05.
        (Region::NorthAmerica, Sex::Men) => Ok(0.94),
        // Offices: 80 s against 90 s, and 267 s against 300 s [10].
        (Region::Uk, Sex::Women | Sex::Men) => Ok(0.89),
        // Urination only: 71 s against 90-93 s [11].
        (Region::Taiwan, Sex::Women) => Ok(0.78),
        (Region::Taiwan, Sex::Men) => Err(NoData(
            "the Taiwanese survey timed men at urinals only, so it has no men's stall time",
        )),
    }
}

/// Half the summer-to-winter swing, averaged over a mall [4] and an airport
/// [1].
const fn season_factor(sex: Sex, season: Season) -> f64 {
    let half_swing = match sex {
        Sex::Women => 0.047,
        Sex::Men => 0.057,
    };

    match season {
        Season::YearRound => 1.0,
        Season::Winter => 1.0 + half_swing,
        Season::Summer => 1.0 - half_swing,
    }
}

/// Weekday and weekend means relative to the whole year at six malls [4].
const fn day_factor(sex: Sex, venue: Venue, day: Day) -> Result<f64, NoData> {
    match (day, venue, sex) {
        (Day::Any, _, _) => Ok(1.0),
        (Day::Weekday, Venue::Mall, Sex::Women) => Ok(135.0 / 133.0),
        (Day::Weekday, Venue::Mall, Sex::Men) => Ok(346.0 / 329.0),
        (Day::Weekend, Venue::Mall, Sex::Women) => Ok(131.0 / 133.0),
        (Day::Weekend, Venue::Mall, Sex::Men) => Ok(307.0 / 329.0),
        (Day::Weekday | Day::Weekend, _, _) => Err(NoData(
            "weekday and weekend stall times were only published for malls",
        )),
    }
}

/// Squat stalls against seats in the same washroom, at two offices [2].
const fn fixture_factor(sex: Sex, fixture: Fixture) -> f64 {
    match (fixture, sex) {
        (Fixture::Seat, Sex::Women | Sex::Men) => 1.0,
        (Fixture::Squat, Sex::Women) => 0.80,
        (Fixture::Squat, Sex::Men) => 0.87,
    }
}

/// Standard deviation of the log mean stall time between washrooms.
const fn site_sd(sex: Sex, venue: Venue) -> f64 {
    match (sex, venue) {
        // The six offices behind `japan_mean_secs` [2].
        (Sex::Women, Venue::Office) => 0.28,
        (Sex::Men, Venue::Office) => 0.14,
        // The four airport washrooms behind `japan_mean_secs` [1, 3].
        (Sex::Women, Venue::Airport) => 0.08,
        (Sex::Men, Venue::Airport) => 0.07,
        // Six malls: peak-hour means span 38 s (women) and 102 s (men) [4], and
        // a normal sample of six spans 2.53 standard deviations. Venues with
        // too few sites to measure a spread borrow it.
        (
            Sex::Women,
            Venue::Mall | Venue::University | Venue::Station | Venue::RestArea | Venue::Theatre,
        ) => 0.11,
        (
            Sex::Men,
            Venue::Mall | Venue::University | Venue::Station | Venue::RestArea | Venue::Theatre,
        ) => 0.13,
    }
}

#[cfg(test)]
mod tests {
    use simul::experiment::SeedDeriver;

    use super::*;

    /// The mall figures were not used to fit the shape, which comes from an
    /// airport, so they test whether shapes carry over between venues.
    #[test]
    fn airport_shape_predicts_the_mall_median_and_long_stays() {
        // Weekend median and share of stays over ten minutes at six malls [4].
        for (sex, median, long_share) in [(Sex::Women, 93.0, 0.012), (Sex::Men, 244.0, 0.092)] {
            let setting = Setting {
                sex,
                venue: Venue::Mall,
                region: Region::Japan,
                season: Season::YearRound,
                day: Day::Weekend,
                fixture: Fixture::Seat,
            };
            let time = profile(setting)
                .unwrap_or_else(|error| panic!("{error}"))
                .time;
            let mut rng = SeedDeriver::new(simul::experiment::MasterSeed::from_u64(1))
                .proposal_seed(0)
                .rng();
            let draws = 100_000_u32;
            let mut below_median = 0_u32;
            let mut long = 0_u32;

            for _ in 0..draws {
                let secs = time.sample(&mut rng);
                below_median += u32::from(secs < median);
                long += u32::from(secs >= 600.0);
            }

            let below_median = f64::from(below_median) / f64::from(draws);
            let long = f64::from(long) / f64::from(draws);
            assert!(
                (below_median - 0.5).abs() < 0.03,
                "{sex:?}: {below_median:.3} of stays fall below the measured median"
            );
            assert!(
                (long - long_share).abs() < 0.015,
                "{sex:?}: {long:.3} of stays exceed ten minutes, measured {long_share}"
            );
        }
    }

    #[test]
    fn settings_with_an_unmeasured_factor_are_refused() {
        let measured = Setting {
            sex: Sex::Men,
            venue: Venue::Station,
            region: Region::Japan,
            season: Season::YearRound,
            day: Day::Any,
            fixture: Fixture::Seat,
        };
        assert!(profile(measured).is_ok());

        for unmeasured in [
            Setting {
                region: Region::Taiwan,
                ..measured
            },
            Setting {
                day: Day::Weekend,
                ..measured
            },
        ] {
            assert!(profile(unmeasured).is_err(), "{unmeasured:?}");
        }
    }
}
