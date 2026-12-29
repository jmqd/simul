//! Command-line options for the stall-wait example.

use std::error::Error;
use std::fmt;

use crate::model::Scene;
use crate::usage::{Day, Fixture, Region, Season, Setting, Sex, Venue, profile};

/// Usage text.
pub(crate) const HELP: &str = "\
How long will you wait for a toilet stall?

USAGE:
  cargo run --release --features parallel --example stall_wait -- [OPTIONS]

WHAT YOU SEE:
  --stalls <N>         Stalls served by the line (default: 3)
  --ahead <N>          People in line ahead of you; 0 means every stall is
                       taken and you are next (default: 3)

WHERE YOU ARE:
  --sex <S>            women | men (default: women)
  --venue <V>          office | university | airport | mall | station |
                       rest-area | theatre (default: office)
  --region <R>         japan | north-america | uk | taiwan (default: japan)
  --season <S>         year-round | winter | summer (default: year-round)
  --day <D>            any | weekday | weekend; malls only (default: any)
  --fixture <F>        seat | squat (default: seat)

ASSUMPTIONS:
  --busy-mins <N>      Minutes the washroom has been busy before you arrive
                       (default: 60; 10 at a theatre)
  --turnover-secs <X>  Seconds between occupants (default: 5)
  --site-spread <X>    Log standard deviation of mean stall time between
                       washrooms; 0 turns off learning about stall times from
                       the line (default: measured for the venue)

OUTPUT:
  --sweep              Compare line lengths from 0 to 20 instead of one line
  --tsv <T>            Print one table for plotting: stays (percent of stays per
                       15 seconds), mean (mean stall time and its 80% range
                       between washrooms), or wait (your wait by line length)
  --seed <N>           Random seed (default: 1)
  -h, --help           Show this help";

/// A rejected command line.
#[derive(Clone, Debug)]
pub(crate) struct CliError(String);

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for CliError {}

/// What to print.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum View {
    /// A full answer for one line length.
    OneLine,
    /// A table over line lengths.
    Sweep,
    /// Tab-separated values for plotting.
    Tsv(Table),
}

/// A table printed as tab-separated values, with times in seconds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Table {
    /// How stall times are distributed.
    Stays,
    /// Mean stall time and its range between washrooms.
    Mean,
    /// Your wait by line length.
    Wait,
}

/// A valid request.
#[derive(Clone, Debug)]
pub(crate) struct Request {
    /// The washroom and the line.
    pub(crate) scene: Scene,
    /// One-line description of the setting.
    pub(crate) title: String,
    /// What to print.
    pub(crate) view: View,
    /// Random seed.
    pub(crate) seed: u64,
}

/// Options that take one of a fixed set of words.
trait Choice: Copy + PartialEq + 'static {
    /// Every value with its command-line name.
    const NAMES: &'static [(&'static str, Self)];

    /// Command-line name of this value.
    fn name(self) -> &'static str {
        Self::NAMES
            .iter()
            .find(|(_, value)| *value == self)
            .map_or("unnamed", |(name, _)| name)
    }
}

impl Choice for Sex {
    const NAMES: &'static [(&'static str, Self)] = &[("women", Self::Women), ("men", Self::Men)];
}

impl Choice for Venue {
    const NAMES: &'static [(&'static str, Self)] = &[
        ("office", Self::Office),
        ("university", Self::University),
        ("airport", Self::Airport),
        ("mall", Self::Mall),
        ("station", Self::Station),
        ("rest-area", Self::RestArea),
        ("theatre", Self::Theatre),
    ];
}

impl Choice for Region {
    const NAMES: &'static [(&'static str, Self)] = &[
        ("japan", Self::Japan),
        ("north-america", Self::NorthAmerica),
        ("uk", Self::Uk),
        ("taiwan", Self::Taiwan),
    ];
}

impl Choice for Season {
    const NAMES: &'static [(&'static str, Self)] = &[
        ("year-round", Self::YearRound),
        ("winter", Self::Winter),
        ("summer", Self::Summer),
    ];
}

impl Choice for Day {
    const NAMES: &'static [(&'static str, Self)] = &[
        ("any", Self::Any),
        ("weekday", Self::Weekday),
        ("weekend", Self::Weekend),
    ];
}

impl Choice for Fixture {
    const NAMES: &'static [(&'static str, Self)] = &[("seat", Self::Seat), ("squat", Self::Squat)];
}

impl Choice for Table {
    const NAMES: &'static [(&'static str, Self)] = &[
        ("stays", Self::Stays),
        ("mean", Self::Mean),
        ("wait", Self::Wait),
    ];
}

/// Returns the value after `flag`.
fn value(flag: &str, args: &mut impl Iterator<Item = String>) -> Result<String, CliError> {
    args.next()
        .ok_or_else(|| CliError(format!("missing value for {flag}")))
}

/// Parses the word after `flag`.
fn choice<T: Choice>(flag: &str, args: &mut impl Iterator<Item = String>) -> Result<T, CliError> {
    let raw = value(flag, args)?;

    T::NAMES
        .iter()
        .find(|(name, _)| *name == raw)
        .map(|&(_, value)| value)
        .ok_or_else(|| {
            let names: Vec<_> = T::NAMES.iter().map(|(name, _)| *name).collect();
            CliError(format!("{flag} is one of {}, not {raw}", names.join(", ")))
        })
}

/// Parses the number after `flag` and checks that it lies in `range`.
fn number<T: std::str::FromStr + PartialOrd + fmt::Display>(
    flag: &str,
    args: &mut impl Iterator<Item = String>,
    range: std::ops::RangeInclusive<T>,
) -> Result<T, CliError> {
    let raw = value(flag, args)?;

    raw.parse()
        .ok()
        .filter(|number| range.contains(number))
        .ok_or_else(|| {
            CliError(format!(
                "{flag} is a number from {} to {}, not {raw}",
                range.start(),
                range.end()
            ))
        })
}

/// Parses the arguments after the program name; `None` asks for help.
pub(crate) fn parse(
    mut args: impl Iterator<Item = String>,
) -> Result<Option<Request>, Box<dyn Error>> {
    let mut setting = Setting {
        sex: Sex::Women,
        venue: Venue::Office,
        region: Region::Japan,
        season: Season::YearRound,
        day: Day::Any,
        fixture: Fixture::Seat,
    };
    let mut stalls = 3;
    let mut ahead = 3;
    let mut busy_mins = None;
    let mut turnover_secs = 5.0;
    let mut site_spread = None;
    let mut view = View::OneLine;
    let mut seed = 1;

    while let Some(flag) = args.next() {
        let args = &mut args;

        match flag.as_str() {
            "-h" | "--help" => return Ok(None),
            "--stalls" => stalls = number(&flag, args, 1..=100)?,
            "--ahead" => ahead = number(&flag, args, 0..=200)?,
            "--sex" => setting.sex = choice(&flag, args)?,
            "--venue" => setting.venue = choice(&flag, args)?,
            "--region" => setting.region = choice(&flag, args)?,
            "--season" => setting.season = choice(&flag, args)?,
            "--day" => setting.day = choice(&flag, args)?,
            "--fixture" => setting.fixture = choice(&flag, args)?,
            "--busy-mins" => busy_mins = Some(number(&flag, args, 1..=600)?),
            "--turnover-secs" => turnover_secs = number(&flag, args, 0.0..=300.0)?,
            "--site-spread" => site_spread = Some(number(&flag, args, 0.0..=1.0)?),
            "--sweep" => view = View::Sweep,
            "--tsv" => view = View::Tsv(choice(&flag, args)?),
            "--seed" => seed = number(&flag, args, 0..=u64::MAX)?,
            _ => {
                return Err(CliError(format!("unknown option {flag}; see --help")).into());
            }
        }
    }

    let mut profile = profile(setting)?;

    if let Some(site_spread) = site_spread {
        profile.site_sd = site_spread;
    }

    let busy_mins = busy_mins.unwrap_or(match setting.venue {
        // Halfway through a 20-minute intermission.
        Venue::Theatre => 10,
        Venue::Office
        | Venue::University
        | Venue::Airport
        | Venue::Mall
        | Venue::Station
        | Venue::RestArea => 60,
    });
    let title = [
        setting.sex.name(),
        setting.venue.name(),
        setting.region.name(),
        setting.season.name(),
        setting.day.name(),
        setting.fixture.name(),
    ]
    .into_iter()
    .filter(|name| !["year-round", "any", "seat"].contains(name))
    .collect::<Vec<_>>()
    .join(", ");

    Ok(Some(Request {
        scene: Scene {
            profile,
            stalls,
            ahead,
            busy_secs: busy_mins * 60,
            turnover_secs,
        },
        title,
        view,
        seed,
    }))
}
