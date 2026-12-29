//! Simulates software delivery flow under meetings, Slack, CI, and decisions.
#![allow(
    clippy::integer_division,
    clippy::missing_const_for_fn,
    clippy::missing_docs_in_private_items,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "self-contained example with discrete tick arithmetic and local domain types"
)]

use rustc_hash::FxHashSet;
use simul::agent::{Agent, AgentContext, AgentId, AgentInitializer};
use simul::message::Message;
use simul::{DiscreteTime, Halt, Simulation};
use std::collections::VecDeque;

/// Every agent here sends and receives `Payload`.
type Ctx<'a> = AgentContext<'a, Payload>;

const TICKS_PER_DAY: DiscreteTime = 16;
const WORK_DAYS_PER_YEAR: DiscreteTime = 260;
const DEVELOPER_COUNT: u8 = 3;

const PRODUCT: &str = "product";
const MEETINGS: &str = "meetings";
const SLACK: &str = "slack";
const DECISIONS: &str = "decisions";
const CI: &str = "ci";
const MERGE: &str = "merge";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SoftwareTeamParameters {
    work_days: DiscreteTime,
    ticks_per_day: DiscreteTime,
    communication_load_per_mille: u16,
    meeting_load_per_mille: u16,
    ci_wait_time: DiscreteTime,
    context_switch_cost: DiscreteTime,
    decision_latency: DiscreteTime,
    release_interval: DiscreteTime,
    base_coding_ticks: u16,
    review_ticks: u16,
    rework_ticks: u16,
    decision_request_every: u16,
    ci_failure_every: u16,
}

impl Default for SoftwareTeamParameters {
    fn default() -> Self {
        Self {
            work_days: WORK_DAYS_PER_YEAR,
            ticks_per_day: TICKS_PER_DAY,
            communication_load_per_mille: 125,
            meeting_load_per_mille: 125,
            ci_wait_time: 4,
            context_switch_cost: 1,
            decision_latency: 6,
            release_interval: 8,
            base_coding_ticks: 5,
            review_ticks: 2,
            rework_ticks: 2,
            decision_request_every: 4,
            ci_failure_every: 7,
        }
    }
}

impl SoftwareTeamParameters {
    fn total_ticks(self) -> DiscreteTime {
        self.work_days.saturating_mul(self.ticks_per_day)
    }

    fn communication_ticks_per_day(self) -> DiscreteTime {
        self.load_ticks_per_day(self.communication_load_per_mille)
    }

    fn meeting_ticks_per_day(self) -> DiscreteTime {
        self.load_ticks_per_day(self.meeting_load_per_mille)
    }

    fn load_ticks_per_day(self, load_per_mille: u16) -> DiscreteTime {
        self.ticks_per_day
            .saturating_mul(DiscreteTime::from(load_per_mille))
            .div_ceil(1_000)
            .min(self.ticks_per_day)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Payload {
    Work {
        ticket_id: u16,
        coding_ticks: u16,
        needs_decision: bool,
    },
    Meeting {
        ticks: u16,
    },
    Slack {
        ticks: u16,
    },
    DecisionRequest {
        ticket_id: u16,
        requester: u8,
    },
    DecisionMade {
        ticket_id: u16,
    },
    ReviewRequest {
        ticket_id: u16,
        author: u8,
        review_ticks: u16,
    },
    ReviewApproved {
        ticket_id: u16,
    },
    CiRequest {
        ticket_id: u16,
        author: u8,
    },
    CiPassed {
        ticket_id: u16,
    },
    CiFailed {
        ticket_id: u16,
    },
    Merge {
        ticket_id: u16,
        author: u8,
    },
}

fn resolve_developers(ctx: &Ctx<'_>) -> Option<[AgentId; 3]> {
    Some([
        ctx.agent_id(developer_name(0))?,
        ctx.agent_id(developer_name(1))?,
        ctx.agent_id(developer_name(2))?,
    ])
}

/// Resolves the developer identities once and caches them in `devs`.
fn cached_developers(devs: &mut Option<[AgentId; 3]>, ctx: &Ctx<'_>) -> Option<[AgentId; 3]> {
    if devs.is_none() {
        *devs = resolve_developers(ctx);
    }
    *devs
}

fn assignee_for_ticket(ticket_id: u16) -> u8 {
    let assignee = ticket_id.saturating_sub(1) % u16::from(DEVELOPER_COUNT);
    u8::try_from(assignee).unwrap_or(0)
}

fn developer_name(id: u8) -> &'static str {
    match id {
        0 => "alice",
        1 => "bob",
        _ => "carol",
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Ticket {
    id: u16,
    remaining_coding: DiscreteTime,
    needs_decision: bool,
    decision_requested: bool,
    decision_received: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ReviewJob {
    ticket_id: u16,
    author: u8,
    remaining_review: DiscreteTime,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BlockKind {
    Meeting,
    Slack,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WorkKind {
    Coding,
    Review,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DevPeers {
    devs: [AgentId; 3],
    reviewer: AgentId,
    decisions: AgentId,
    ci: AgentId,
    merge: AgentId,
}

#[derive(Clone, Debug, Default)]
struct Developer {
    id: u8,
    params: SoftwareTeamParameters,
    peers: Option<DevPeers>,
    backlog: VecDeque<Ticket>,
    review_queue: VecDeque<ReviewJob>,
    active_coding: Option<Ticket>,
    active_review: Option<ReviewJob>,
    blocked_until: DiscreteTime,
    blocked_kind: Option<BlockKind>,
    context_switch_remaining: DiscreteTime,
    last_work_kind: Option<WorkKind>,
    review_requests: usize,
    ci_requests: usize,
    decision_requests: usize,
    coding_ticks: usize,
    review_ticks: usize,
    meeting_ticks: usize,
    slack_ticks: usize,
    context_switch_ticks: usize,
    decision_wait_ticks: usize,
}

impl Developer {
    fn new(id: u8, params: SoftwareTeamParameters) -> Self {
        Self {
            id,
            params,
            ..Self::default()
        }
    }

    fn resolve_peers(&mut self, ctx: &Ctx<'_>) -> Option<DevPeers> {
        if self.peers.is_none() {
            let devs = resolve_developers(ctx)?;
            let reviewer = devs[usize::from((self.id + 1) % DEVELOPER_COUNT)];
            self.peers = Some(DevPeers {
                devs,
                reviewer,
                decisions: ctx.agent_id(DECISIONS)?,
                ci: ctx.agent_id(CI)?,
                merge: ctx.agent_id(MERGE)?,
            });
        }
        self.peers
    }

    fn has_pending_work(&self) -> bool {
        self.active_coding.is_some()
            || self.active_review.is_some()
            || !self.backlog.is_empty()
            || !self.review_queue.is_empty()
    }

    fn block_for(&mut self, ctx: &Ctx<'_>, ticks: u16, block_kind: BlockKind) {
        if ticks == 0 {
            return;
        }

        if self.has_pending_work() {
            self.context_switch_remaining = self
                .context_switch_remaining
                .saturating_add(self.params.context_switch_cost);
        }

        self.blocked_until = self
            .blocked_until
            .max(ctx.time().saturating_add(DiscreteTime::from(ticks)));
        self.blocked_kind = Some(block_kind);
        self.last_work_kind = None;
    }

    fn process_review(&mut self, ctx: &mut Ctx<'_>, peers: DevPeers) -> bool {
        if self.active_review.is_none() {
            self.active_review = self.review_queue.pop_front();
        }

        let Some(mut review) = self.active_review else {
            return false;
        };

        if self.switch_to(WorkKind::Review) {
            return true;
        }

        review.remaining_review = review.remaining_review.saturating_sub(1);
        self.review_ticks += 1;

        if review.remaining_review == 0 {
            let author_idx = usize::from(review.author.min(DEVELOPER_COUNT - 1));
            ctx.send_to(
                peers.devs[author_idx],
                Payload::ReviewApproved {
                    ticket_id: review.ticket_id,
                },
            );
        }
        self.active_review = (review.remaining_review > 0).then_some(review);

        true
    }

    fn process_coding(&mut self, ctx: &mut Ctx<'_>, peers: DevPeers) -> bool {
        if self.active_coding.is_none() {
            self.active_coding = self.next_ready_ticket(ctx, peers);
        }

        let Some(mut ticket) = self.active_coding else {
            return false;
        };

        if self.switch_to(WorkKind::Coding) {
            return true;
        }

        ticket.remaining_coding = ticket.remaining_coding.saturating_sub(1);
        self.coding_ticks += 1;

        if ticket.remaining_coding == 0 {
            ctx.send_to(
                peers.reviewer,
                Payload::ReviewRequest {
                    ticket_id: ticket.id,
                    author: self.id,
                    review_ticks: self.params.review_ticks,
                },
            );
            self.review_requests += 1;
        }
        self.active_coding = (ticket.remaining_coding > 0).then_some(ticket);

        true
    }

    fn next_ready_ticket(&mut self, ctx: &mut Ctx<'_>, peers: DevPeers) -> Option<Ticket> {
        let backlog_len = self.backlog.len();
        for _ in 0..backlog_len {
            let mut ticket = self.backlog.pop_front()?;

            if ticket.needs_decision && !ticket.decision_received {
                if !ticket.decision_requested {
                    ticket.decision_requested = true;
                    ctx.send_to(
                        peers.decisions,
                        Payload::DecisionRequest {
                            ticket_id: ticket.id,
                            requester: self.id,
                        },
                    );
                    self.decision_requests += 1;
                }
                self.backlog.push_back(ticket);
                continue;
            }

            return Some(ticket);
        }

        None
    }

    fn switch_to(&mut self, kind: WorkKind) -> bool {
        let switching = self.last_work_kind.is_some_and(|last| last != kind)
            && self.params.context_switch_cost > 0;
        if switching {
            // This tick is the first of the switch.
            self.context_switch_remaining = self.params.context_switch_cost - 1;
            self.context_switch_ticks += 1;
        }
        self.last_work_kind = Some(kind);
        switching
    }

    fn receive_decision(&mut self, ticket_id: u16) {
        if let Some(ticket) = self
            .backlog
            .iter_mut()
            .find(|ticket| ticket.id == ticket_id)
        {
            ticket.decision_received = true;
        }

        if let Some(ticket) = self.active_coding.as_mut().filter(|t| t.id == ticket_id) {
            ticket.decision_received = true;
        }
    }
}

impl Agent<Payload> for Developer {
    fn on_message(&mut self, ctx: &mut Ctx<'_>, msg: &Message<Payload>) {
        let Some(peers) = self.resolve_peers(ctx) else {
            return;
        };

        match msg.payload {
            Payload::Work {
                ticket_id,
                coding_ticks,
                needs_decision,
            } => self.backlog.push_back(Ticket {
                id: ticket_id,
                remaining_coding: DiscreteTime::from(coding_ticks),
                needs_decision,
                decision_requested: false,
                decision_received: !needs_decision,
            }),
            Payload::Meeting { ticks } => self.block_for(ctx, ticks, BlockKind::Meeting),
            Payload::Slack { ticks } => self.block_for(ctx, ticks, BlockKind::Slack),
            Payload::DecisionMade { ticket_id } => self.receive_decision(ticket_id),
            Payload::ReviewRequest {
                ticket_id,
                author,
                review_ticks,
            } => self.review_queue.push_back(ReviewJob {
                ticket_id,
                author,
                remaining_review: DiscreteTime::from(review_ticks),
            }),
            Payload::ReviewApproved { ticket_id } => {
                ctx.send_to(
                    peers.ci,
                    Payload::CiRequest {
                        ticket_id,
                        author: self.id,
                    },
                );
                self.ci_requests += 1;
            }
            Payload::CiPassed { ticket_id } => ctx.send_to(
                peers.merge,
                Payload::Merge {
                    ticket_id,
                    author: self.id,
                },
            ),
            Payload::CiFailed { ticket_id } => {
                self.backlog.push_back(Ticket {
                    id: ticket_id,
                    remaining_coding: DiscreteTime::from(self.params.rework_ticks),
                    needs_decision: false,
                    decision_requested: false,
                    decision_received: true,
                });
            }
            Payload::DecisionRequest { .. } | Payload::CiRequest { .. } | Payload::Merge { .. } => {
            }
        }
    }

    fn on_tick(&mut self, ctx: &mut Ctx<'_>) {
        let Some(peers) = self.resolve_peers(ctx) else {
            return;
        };

        if ctx.time() < self.blocked_until {
            match self.blocked_kind {
                Some(BlockKind::Meeting) => self.meeting_ticks += 1,
                Some(BlockKind::Slack) => self.slack_ticks += 1,
                None => {}
            }
        } else if self.context_switch_remaining > 0 {
            self.context_switch_remaining -= 1;
            self.context_switch_ticks += 1;
        } else if !self.process_review(ctx, peers)
            && !self.process_coding(ctx, peers)
            && !self.backlog.is_empty()
        {
            self.decision_wait_ticks += 1;
        }
    }
}

#[derive(Clone, Debug)]
struct ProductManager {
    params: SoftwareTeamParameters,
    devs: Option<[AgentId; 3]>,
    next_ticket_id: u16,
    released: usize,
}

impl ProductManager {
    fn new(params: SoftwareTeamParameters) -> Self {
        Self {
            params,
            devs: None,
            next_ticket_id: 1,
            released: 0,
        }
    }
}

impl Agent<Payload> for ProductManager {
    fn on_tick(&mut self, ctx: &mut Ctx<'_>) {
        if ctx.time().checked_rem(self.params.release_interval) != Some(0) {
            return;
        }
        let Some(devs) = cached_developers(&mut self.devs, ctx) else {
            return;
        };

        let ticket_id = self.next_ticket_id;
        self.next_ticket_id = self.next_ticket_id.saturating_add(1);
        let assignee = assignee_for_ticket(ticket_id);
        let coding_ticks = self.params.base_coding_ticks.saturating_add(ticket_id % 5);
        let needs_decision = ticket_id.checked_rem(self.params.decision_request_every) == Some(0);

        ctx.send_to(
            devs[usize::from(assignee)],
            Payload::Work {
                ticket_id,
                coding_ticks,
                needs_decision,
            },
        );
        self.released += 1;
    }
}

/// Blocks every developer for `ticks` once per day at `tick_in_day`.
#[derive(Clone, Debug)]
struct BlockScheduler {
    kind: BlockKind,
    ticks_per_day: DiscreteTime,
    ticks: u16,
    tick_in_day: DiscreteTime,
    devs: Option<[AgentId; 3]>,
}

impl BlockScheduler {
    fn new(params: SoftwareTeamParameters, kind: BlockKind) -> Self {
        // Meetings open the day; Slack interrupts right after them.
        let (ticks, tick_in_day) = match kind {
            BlockKind::Meeting => (params.meeting_ticks_per_day(), 0),
            BlockKind::Slack => (
                params.communication_ticks_per_day(),
                params
                    .meeting_ticks_per_day()
                    .min(params.ticks_per_day.saturating_sub(1)),
            ),
        };
        Self {
            kind,
            ticks_per_day: params.ticks_per_day,
            ticks: u16::try_from(ticks).unwrap_or(u16::MAX),
            tick_in_day,
            devs: None,
        }
    }
}

impl Agent<Payload> for BlockScheduler {
    fn on_tick(&mut self, ctx: &mut Ctx<'_>) {
        if self.ticks == 0 || ctx.time().checked_rem(self.ticks_per_day) != Some(self.tick_in_day) {
            return;
        }
        let Some(devs) = cached_developers(&mut self.devs, ctx) else {
            return;
        };
        let ticks = self.ticks;
        let payload = match self.kind {
            BlockKind::Meeting => Payload::Meeting { ticks },
            BlockKind::Slack => Payload::Slack { ticks },
        };
        for dev in devs {
            ctx.send_to(dev, payload);
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PendingDecision {
    ticket_id: u16,
    requester: u8,
    due_at: DiscreteTime,
}

#[derive(Clone, Debug)]
struct DecisionMaker {
    params: SoftwareTeamParameters,
    devs: Option<[AgentId; 3]>,
    pending: Vec<PendingDecision>,
}

impl DecisionMaker {
    const fn new(params: SoftwareTeamParameters) -> Self {
        Self {
            params,
            devs: None,
            pending: Vec::new(),
        }
    }
}

impl Agent<Payload> for DecisionMaker {
    fn on_message(&mut self, ctx: &mut Ctx<'_>, msg: &Message<Payload>) {
        if let Payload::DecisionRequest {
            ticket_id,
            requester,
        } = msg.payload
        {
            self.pending.push(PendingDecision {
                ticket_id,
                requester,
                due_at: ctx.time().saturating_add(self.params.decision_latency),
            });
        }
    }

    fn on_tick(&mut self, ctx: &mut Ctx<'_>) {
        if let Some(devs) = cached_developers(&mut self.devs, ctx) {
            self.pending.retain(|decision| {
                let due = ctx.time() >= decision.due_at;

                if due {
                    let idx = usize::from(decision.requester.min(DEVELOPER_COUNT - 1));
                    let ticket_id = decision.ticket_id;
                    ctx.send_to(devs[idx], Payload::DecisionMade { ticket_id });
                }

                !due
            });
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CiJob {
    ticket_id: u16,
    author: u8,
    started_at: DiscreteTime,
}

#[derive(Clone, Debug, Default)]
struct ContinuousIntegration {
    params: SoftwareTeamParameters,
    devs: Option<[AgentId; 3]>,
    queue: VecDeque<(u16, u8)>,
    active: Option<CiJob>,
    failed_once: FxHashSet<u16>,
    ci_failures: usize,
}

impl ContinuousIntegration {
    fn new(params: SoftwareTeamParameters) -> Self {
        Self {
            params,
            ..Self::default()
        }
    }

    /// Starts the oldest queued job if the runner is idle.
    fn start_next_job(&mut self, now: DiscreteTime) {
        if self.active.is_none() {
            self.active = self.queue.pop_front().map(|(ticket_id, author)| CiJob {
                ticket_id,
                author,
                started_at: now,
            });
        }
    }

    /// Reports the active job's result to its author once CI time has elapsed.
    fn finish_due_job(&mut self, ctx: &mut Ctx<'_>) {
        let Some(job) = self.active else {
            return;
        };
        if ctx.time() < job.started_at.saturating_add(self.params.ci_wait_time) {
            return;
        }
        let Some(devs) = cached_developers(&mut self.devs, ctx) else {
            return;
        };

        let ticket_id = job.ticket_id;
        let payload = if self.should_fail(ticket_id) {
            self.failed_once.insert(ticket_id);
            self.ci_failures += 1;
            Payload::CiFailed { ticket_id }
        } else {
            Payload::CiPassed { ticket_id }
        };
        ctx.send_to(
            devs[usize::from(job.author.min(DEVELOPER_COUNT - 1))],
            payload,
        );
        self.active = None;
    }

    fn should_fail(&self, ticket_id: u16) -> bool {
        ticket_id.checked_rem(self.params.ci_failure_every) == Some(0)
            && !self.failed_once.contains(&ticket_id)
    }
}

impl Agent<Payload> for ContinuousIntegration {
    fn on_message(&mut self, _ctx: &mut Ctx<'_>, msg: &Message<Payload>) {
        if let Payload::CiRequest { ticket_id, author } = msg.payload {
            self.queue.push_back((ticket_id, author));
        }
    }

    fn on_tick(&mut self, ctx: &mut Ctx<'_>) {
        self.start_next_job(ctx.time());
        self.finish_due_job(ctx);
        self.start_next_job(ctx.time());
    }
}

#[derive(Clone, Debug, Default)]
struct MergeBot {
    merged: usize,
}

impl Agent<Payload> for MergeBot {
    fn on_message(&mut self, _ctx: &mut Ctx<'_>, msg: &Message<Payload>) {
        if matches!(msg.payload, Payload::Merge { .. }) {
            self.merged += 1;
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct SoftwareTeamReport {
    elapsed_ticks: DiscreteTime,
    released: usize,
    merged: usize,
    review_requests: usize,
    ci_requests: usize,
    ci_failures: usize,
    decision_requests: usize,
    coding_ticks: usize,
    review_ticks: usize,
    meeting_ticks: usize,
    slack_ticks: usize,
    context_switch_ticks: usize,
    decision_wait_ticks: usize,
}

/// Returns the agent named `name` when it has type `T`.
fn find_agent<'a, T: Agent<Payload> + 'static>(
    simulation: &'a Simulation<Payload>,
    name: &str,
) -> Option<&'a T> {
    simulation
        .find_by_name(name)
        .and_then(|agent| agent.downcast_ref::<T>())
}

impl SoftwareTeamReport {
    fn from_simulation(simulation: &Simulation<Payload>) -> Self {
        let mut report = Self {
            elapsed_ticks: simulation.time(),
            released: find_agent::<ProductManager>(simulation, PRODUCT).map_or(0, |pm| pm.released),
            merged: find_agent::<MergeBot>(simulation, MERGE).map_or(0, |merge| merge.merged),
            ci_failures: find_agent::<ContinuousIntegration>(simulation, CI)
                .map_or(0, |ci| ci.ci_failures),
            ..Default::default()
        };
        for id in 0..DEVELOPER_COUNT {
            if let Some(dev) = find_agent::<Developer>(simulation, developer_name(id)) {
                report.review_requests += dev.review_requests;
                report.ci_requests += dev.ci_requests;
                report.decision_requests += dev.decision_requests;
                report.coding_ticks += dev.coding_ticks;
                report.review_ticks += dev.review_ticks;
                report.meeting_ticks += dev.meeting_ticks;
                report.slack_ticks += dev.slack_ticks;
                report.context_switch_ticks += dev.context_switch_ticks;
                report.decision_wait_ticks += dev.decision_wait_ticks;
            }
        }

        report
    }
}

fn build_simulation(params: SoftwareTeamParameters) -> Simulation<Payload> {
    Simulation::builder(Halt::AtTime(params.total_ticks()))
        .agents([
            AgentInitializer::proactive(PRODUCT, ProductManager::new(params)),
            AgentInitializer::proactive(MEETINGS, BlockScheduler::new(params, BlockKind::Meeting)),
            AgentInitializer::proactive(SLACK, BlockScheduler::new(params, BlockKind::Slack)),
            AgentInitializer::proactive(developer_name(0), Developer::new(0, params))
                .drain_all_messages(),
            AgentInitializer::proactive(developer_name(1), Developer::new(1, params))
                .drain_all_messages(),
            AgentInitializer::proactive(developer_name(2), Developer::new(2, params))
                .drain_all_messages(),
            AgentInitializer::proactive(DECISIONS, DecisionMaker::new(params)).drain_all_messages(),
            AgentInitializer::proactive(CI, ContinuousIntegration::new(params))
                .drain_all_messages(),
            AgentInitializer::reactive(MERGE, MergeBot::default()).drain_all_messages(),
        ])
        .build()
        .unwrap_or_else(|error| panic!("{error}"))
}

fn run_software_team(params: SoftwareTeamParameters) -> SoftwareTeamReport {
    let mut simulation = build_simulation(params);
    simulation.run();
    SoftwareTeamReport::from_simulation(&simulation)
}

fn print_report(params: SoftwareTeamParameters, report: SoftwareTeamReport) {
    println!("software team simulation");
    println!("work days: {}", params.work_days);
    println!("ticks per day: {}", params.ticks_per_day);
    println!(
        "communication load: {} per mille of the workday",
        params.communication_load_per_mille
    );
    println!(
        "meeting load: {} per mille of the workday",
        params.meeting_load_per_mille
    );
    println!("CI wait time: {} ticks", params.ci_wait_time);
    println!("decision latency: {} ticks", params.decision_latency);
    println!("context switch cost: {} ticks", params.context_switch_cost);
    println!();
    println!("released tickets: {}", report.released);
    println!("merged tickets: {}", report.merged);
    println!("review requests: {}", report.review_requests);
    println!("CI requests: {}", report.ci_requests);
    println!("CI failures: {}", report.ci_failures);
    println!("decision requests: {}", report.decision_requests);
    println!();
    println!("coding ticks: {}", report.coding_ticks);
    println!("review ticks: {}", report.review_ticks);
    println!("meeting ticks: {}", report.meeting_ticks);
    println!("Slack/communication ticks: {}", report.slack_ticks);
    println!("context-switch ticks: {}", report.context_switch_ticks);
    println!("decision-wait ticks: {}", report.decision_wait_ticks);
}

fn main() {
    let params = SoftwareTeamParameters::default();
    let report = run_software_team(params);
    print_report(params, report);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn short_params() -> SoftwareTeamParameters {
        SoftwareTeamParameters {
            work_days: 30,
            communication_load_per_mille: 0,
            meeting_load_per_mille: 0,
            ci_wait_time: 2,
            context_switch_cost: 0,
            decision_latency: 0,
            release_interval: 8,
            ci_failure_every: 0,
            ..Default::default()
        }
    }

    #[test]
    fn ticket_assignment_uses_the_full_identifier() {
        assert_eq!(assignee_for_ticket(255), 2);
        assert_eq!(assignee_for_ticket(256), 0);
        assert_eq!(assignee_for_ticket(257), 1);
        assert_eq!(assignee_for_ticket(258), 2);
        assert_eq!(assignee_for_ticket(520), 0);
    }

    #[test]
    fn default_simulation_runs_for_a_work_year() {
        let params = SoftwareTeamParameters::default();
        let report = run_software_team(params);

        assert_eq!(report.elapsed_ticks, params.total_ticks());
    }

    #[test]
    fn meetings_and_slack_take_their_configured_share_of_each_day() {
        let params = SoftwareTeamParameters::default();
        let report = run_software_team(params);

        // 125 per mille of a 16-tick day is two ticks, for three developers.
        assert_eq!(report.meeting_ticks, 260 * 2 * 3);
        assert_eq!(report.slack_ticks, 260 * 2 * 3);
    }

    #[test]
    fn busy_developers_account_for_every_tick() {
        // A ticket per tick, never waiting for a decision, leaves nobody idle
        // once the first tickets arrive at ticks 1, 2, and 3.
        let params = SoftwareTeamParameters {
            release_interval: 1,
            decision_request_every: 0,
            context_switch_cost: 2,
            ..short_params()
        };
        let report = run_software_team(params);
        let ticks = 3 * usize::try_from(params.total_ticks()).unwrap_or(usize::MAX);

        assert_eq!(
            report.coding_ticks + report.review_ticks + report.context_switch_ticks,
            ticks - (1 + 2 + 3)
        );
    }

    #[test]
    fn meetings_and_slack_consume_focus_and_trigger_context_switches() {
        let baseline = run_software_team(short_params());
        let loaded = run_software_team(SoftwareTeamParameters {
            communication_load_per_mille: 250,
            meeting_load_per_mille: 250,
            context_switch_cost: 2,
            ..short_params()
        });

        assert_eq!(baseline.meeting_ticks, 0);
        assert_eq!(baseline.slack_ticks, 0);
        assert!(loaded.meeting_ticks > baseline.meeting_ticks);
        assert!(loaded.slack_ticks > baseline.slack_ticks);
        assert!(loaded.context_switch_ticks > baseline.context_switch_ticks);
        assert!(loaded.coding_ticks < baseline.coding_ticks);
    }

    #[test]
    fn a_busy_ci_runner_starts_the_next_job_as_one_finishes() {
        // A ticket per tick keeps the runner's queue full after the first
        // tickets pass review.
        let params = SoftwareTeamParameters {
            release_interval: 1,
            decision_request_every: 0,
            ci_wait_time: 4,
            ..short_params()
        };
        let warm_up = 40;
        let jobs = (params.total_ticks() - warm_up).div_ceil(params.ci_wait_time);
        let merged = run_software_team(params).merged;

        assert!(
            DiscreteTime::try_from(merged).is_ok_and(|merged| merged >= jobs),
            "{merged} of at least {jobs} jobs"
        );
    }

    #[test]
    fn decision_latency_blocks_ambiguous_work() {
        let fast_decisions = run_software_team(SoftwareTeamParameters {
            decision_request_every: 1,
            decision_latency: 0,
            ..short_params()
        });
        let slow_decisions = run_software_team(SoftwareTeamParameters {
            decision_request_every: 1,
            decision_latency: 8,
            ..short_params()
        });

        assert!(slow_decisions.decision_requests > 0);
        assert!(slow_decisions.decision_wait_ticks > fast_decisions.decision_wait_ticks);
        assert!(fast_decisions.merged >= slow_decisions.merged);
    }
}
