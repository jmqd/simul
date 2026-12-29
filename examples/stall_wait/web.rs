//! The stall-wait model for a web page, built by `build-web.sh`.
//!
//! The page passes the command-line options one byte at a time with
//! [`stall_push_byte`], calls [`stall_start`], then calls [`stall_step`] until
//! the answer is precise enough, reading the current answer in between. Every
//! argument and result is a number, so the page and the module share no memory.
#![allow(
    clippy::redundant_pub_crate,
    reason = "crate-wide deny(unreachable_pub) requires pub(crate) inside binary modules"
)]
#![allow(
    dead_code,
    reason = "the modules also hold what only the command line prints"
)]

mod config;
mod model;
mod usage;

use std::cell::RefCell;
use std::error::Error;

use config::Request;
use model::Estimate;

/// What the page is working on.
#[derive(Debug, Default)]
struct Page {
    /// Option text received so far.
    options: Vec<u8>,
    /// The accepted request and its answer so far.
    run: Option<(Request, Estimate)>,
    /// Why the last call failed.
    message: String,
}

thread_local! {
    static PAGE: RefCell<Page> = RefCell::default();
}

/// Appends one byte of UTF-8 option text.
#[unsafe(no_mangle)]
pub extern "C" fn stall_push_byte(byte: u8) {
    PAGE.with_borrow_mut(|page| page.options.push(byte));
}

/// Parses the options received and forgets the previous answer. Returns 1, or 0
/// if they are rejected, with the reason in [`stall_message_byte`].
#[unsafe(no_mangle)]
pub extern "C" fn stall_start() -> u32 {
    PAGE.with_borrow_mut(|page| {
        let options = std::mem::take(&mut page.options);
        let options = String::from_utf8_lossy(&options);
        page.run = None;

        match config::parse(options.split_whitespace().map(str::to_owned)) {
            Ok(Some(request)) => {
                page.run = Some((request, Estimate::default()));
                1
            }
            Ok(None) => {
                config::HELP.clone_into(&mut page.message);
                0
            }
            Err(error) => {
                page.message = error.to_string();
                0
            }
        }
    })
}

/// Simulates one more batch. Returns the effective number of matching
/// washrooms so far, or NaN on failure, with the reason in
/// [`stall_message_byte`].
#[unsafe(no_mangle)]
pub extern "C" fn stall_step() -> f64 {
    PAGE.with_borrow_mut(|page| match step(page.run.as_mut()) {
        Ok(matches) => matches,
        Err(error) => {
            page.message = error.to_string();
            f64::NAN
        }
    })
}

/// Advances an accepted request by one batch.
fn step(run: Option<&mut (Request, Estimate)>) -> Result<f64, Box<dyn Error>> {
    let (request, estimate) = run.ok_or("no accepted options to simulate")?;
    estimate.add_batch(&request.scene, request.seed)?;

    Ok(estimate.effective_matches())
}

/// Reads the answer so far, or NaN if there is none.
fn read(value: impl FnOnce(&Estimate) -> f64) -> f64 {
    PAGE.with_borrow(|page| {
        page.run
            .as_ref()
            .map_or(f64::NAN, |(_, estimate)| value(estimate))
    })
}

/// Quantile `p` of your wait, in seconds.
#[unsafe(no_mangle)]
pub extern "C" fn stall_wait_quantile(p: f64) -> f64 {
    read(|estimate| estimate.quantile(p, |m| m.wait_secs))
}

/// Probability that you wait longer than `secs`.
#[unsafe(no_mangle)]
pub extern "C" fn stall_chance_over(secs: f64) -> f64 {
    read(|estimate| estimate.chance_over(secs))
}

/// Number of washrooms simulated so far.
#[unsafe(no_mangle)]
pub extern "C" fn stall_simulated() -> f64 {
    read(|estimate| estimate.simulated() as f64)
}

/// Byte `index` of the last failure message, or 0 past its end.
#[unsafe(no_mangle)]
pub extern "C" fn stall_message_byte(index: usize) -> u8 {
    PAGE.with_borrow(|page| page.message.as_bytes().get(index).copied().unwrap_or(0))
}
