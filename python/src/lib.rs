//! Python (`PyO3`) bindings for `simul`.

use std::cell::RefCell;
use std::cmp::Ordering as CmpOrdering;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pyo3::exceptions::{
    PyAttributeError, PyException, PyMemoryError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::ffi;
use pyo3::gc::{PyTraverseError, PyVisit};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyAny, PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use rustc_hash::FxHashMap;

use simul_core::agent::{
    Agent, AgentContext, AgentId, AgentInitializer, AgentMode, MessageDrain,
    MessageProcessingStatus, SimulationAgent, TimerId, geometric_consumer, geometric_producer,
    periodic_consumer, periodic_producer,
};
use simul_core::experiment::{
    AgentStreams, BernoulliReducer, BernoulliSummary, CandidateId, FiniteValue, MasterSeed,
    MixedCrossEntropyConfig, MixedCrossEntropyOptimizer, MixedCrossEntropySample, MixedDimension,
    MixedValue, ObjectiveDirection, PairedCompareError, ParetoArchive, Probability,
    QuantileReducer, QuantileSummary, ReduceError, ScalarReducer, ScalarSummary, SeedDeriver,
    TrialRng,
    search::{sample_bounded, sample_latin_hypercube, sample_sobol, sample_sobol_scrambled},
};
use simul_core::message::Message;
use simul_core::trace::SimulationTrace;
use simul_core::{
    DiscreteTime, Halt, RunOutcome, Simulation, SimulationMode, UnknownDestinationPolicy,
};

/// Converts an error into a Python `ValueError` whose message includes every
/// cause, since Rust errors keep their causes out of `Display`.
fn value_err(err: impl std::error::Error) -> PyErr {
    let mut message = err.to_string();
    let mut source = err.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    PyValueError::new_err(message)
}

/// Runs `engine` and converts a panic, such as a wake-up time beyond
/// `u64::MAX`, into a Python `RuntimeError`. The simulation it ran has marked
/// itself failed and refuses to run again.
fn catch_engine_panic<T>(engine: impl FnOnce() -> T) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(engine)).map_err(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("simulation engine panicked");

        PyRuntimeError::new_err(message.to_owned())
    })
}

/// Python object payload carried by simulation messages.
#[derive(Default)]
enum PyPayload {
    /// Empty payload (used by built-in periodic/geometric producers).
    #[default]
    None,
    /// Arbitrary Python object payload.
    Obj(Py<PyAny>),
}

impl Clone for PyPayload {
    /// Shares the object, or deep-copies it while a snapshot is taken.
    fn clone(&self) -> Self {
        match self {
            Self::None => Self::None,
            Self::Obj(obj) => Python::attach(|py| Self::Obj(clone_or_deep_copy(py, obj))),
        }
    }
}

/// State of a running `PySimulation::clone_snapshot`.
struct SnapshotCopy {
    /// `copy.deepcopy` memo shared by every agent and payload, so that objects
    /// they share in the original stay shared in the copy.
    memo: Py<PyDict>,
    /// First `copy.deepcopy` failure, since `Clone` cannot return one.
    error: Option<PyErr>,
}

thread_local! {
    /// Tells the `Clone` impls that `Simulation::clone` calls to deep-copy
    /// Python objects; `None` outside `PySimulation::clone_snapshot`.
    static SNAPSHOT_COPY: RefCell<Option<SnapshotCopy>> = const { RefCell::new(None) };
}

thread_local! {
    /// `KeyboardInterrupt` or another exception outside `Exception` that ended
    /// the `repr()` of a traced payload, since `Debug` cannot return one.
    static REPR_INTERRUPT: RefCell<Option<PyErr>> = const { RefCell::new(None) };
}

/// Cached handle to Python's `copy.deepcopy` function.
static PY_DEEPCOPY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Deep-copies `obj` into the snapshot being taken, or returns another
/// reference to it when there is none, when copying already failed, or when
/// `obj` is an immutable scalar that `copy.deepcopy` would return as is.
fn clone_or_deep_copy(py: Python<'_>, obj: &Py<PyAny>) -> Py<PyAny> {
    let bound = obj.bind(py);

    if bound.is_exact_instance_of::<PyInt>()
        || bound.is_exact_instance_of::<PyString>()
        || bound.is_exact_instance_of::<PyFloat>()
        || bound.is_exact_instance_of::<PyBool>()
        || bound.is_exact_instance_of::<PyBytes>()
    {
        return obj.clone_ref(py);
    }

    let memo = SNAPSHOT_COPY.with_borrow(|copy| {
        copy.as_ref()
            .filter(|copy| copy.error.is_none())
            .map(|copy| copy.memo.clone_ref(py))
    });

    let Some(memo) = memo else {
        return obj.clone_ref(py);
    };

    PY_DEEPCOPY
        .get_or_try_init(py, || {
            py.import(pyo3::intern!(py, "copy"))?
                .getattr(pyo3::intern!(py, "deepcopy"))
                .map(Bound::unbind)
        })
        .and_then(|deepcopy| deepcopy.call1(py, (bound, memo)))
        .unwrap_or_else(|err| {
            SNAPSHOT_COPY.with_borrow_mut(|copy| {
                if let Some(copy) = copy {
                    copy.error = Some(err);
                }
            });

            obj.clone_ref(py)
        })
}

impl fmt::Debug for PyPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("None"),
            Self::Obj(obj) => Python::attach(|py| {
                let repr = obj.bind(py).repr();

                if let Some(err) = repr
                    .as_ref()
                    .err()
                    .filter(|err| !err.is_instance_of::<PyException>(py))
                {
                    REPR_INTERRUPT.set(Some(err.clone_ref(py)));
                }

                let text = repr.as_ref().ok().and_then(|r| r.to_cow().ok());
                f.write_str(text.as_deref().unwrap_or("<pyobject>"))
            }),
        }
    }
}

impl PyPayload {
    /// Clones using an already-attached Python token without re-entering `Python::attach`.
    fn clone_with_py(&self, py: Python<'_>) -> Self {
        match self {
            Self::None => Self::None,
            Self::Obj(obj) => Self::Obj(obj.clone_ref(py)),
        }
    }

    /// Shows the payload to the garbage collector.
    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        match self {
            Self::None => Ok(()),
            Self::Obj(obj) => visit.call(obj),
        }
    }

    /// Converts into a Python object (`None` for [`Self::None`]).
    fn to_py(&self, py: Python<'_>) -> Py<PyAny> {
        match self {
            Self::None => py.None(),
            Self::Obj(obj) => obj.clone_ref(py),
        }
    }

    /// Wraps a Python object, keeping Python `None` as [`Self::None`].
    fn from_py(obj: &Bound<'_, PyAny>) -> Self {
        if obj.is_none() {
            Self::None
        } else {
            Self::Obj(obj.clone().unbind())
        }
    }
}

/// Pinned deterministic V1 `ChaCha12` RNG stream exposed to Python.
#[pyclass(name = "TrialRng")]
#[derive(Clone)]
struct PyTrialRng {
    inner: TrialRng,
}

#[pymethods]
impl PyTrialRng {
    /// Creates a `TrialRng` from a 64-bit seed via V1 `SeedDeriver::proposal_seed(0)`.
    #[new]
    fn new(seed: u64) -> Self {
        let rng = SeedDeriver::new(MasterSeed::from_u64(seed))
            .proposal_seed(0)
            .rng();
        Self { inner: rng }
    }

    /// Draws the next uniform `u64`.
    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    /// Draws a uniform float in `[0.0, 1.0)`.
    fn uniform_f64(&mut self) -> f64 {
        self.inner.uniform_f64()
    }

    /// Returns an independent copy positioned at the exact same stream offset.
    fn clone_rng(&self) -> Self {
        self.clone()
    }
}

/// Action buffered by a Python agent callback and replayed onto `AgentContext`.
///
/// Arguments are validated when buffered so that replaying them cannot panic
/// inside the engine.
enum PendingAction {
    SendByName(String, PyPayload),
    SendTo(AgentId, PyPayload),
    SendAfter {
        local_id: u64,
        delay: u64,
        target: AgentId,
        payload: PyPayload,
    },
    CancelTimer(u64),
    SleepFor(u64),
    SetInProgress,
    YieldControl(String),
    HaltInterrupt(String),
}

/// Converts a Python agent ID into an [`AgentId`].
///
/// # Errors
///
/// Returns `ValueError` for `2**32 - 1`, which no agent can have.
fn target_agent_id(target_id: u32) -> PyResult<AgentId> {
    if target_id == u32::MAX {
        return Err(PyValueError::new_err(
            "target_id must be less than 2**32 - 1",
        ));
    }
    Ok(AgentId::new(target_id))
}

/// Read-only view of an incoming message passed to Python `on_message`.
#[pyclass(name = "Message")]
struct PyMessage {
    #[pyo3(get)]
    queued_time: u64,
    #[pyo3(get)]
    source: Option<u32>,
    #[pyo3(get)]
    destination: Option<u32>,
    payload: PyPayload,
}

#[pymethods]
impl PyMessage {
    /// Shows the garbage collector the payload, which may refer to an agent
    /// that keeps this message.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.payload.traverse(&visit)
    }

    /// Drops the payload to break a reference cycle.
    fn __clear__(&mut self) {
        self.payload = PyPayload::None;
    }

    /// Returns the message payload.
    #[getter]
    fn payload(&self, py: Python<'_>) -> Py<PyAny> {
        self.payload.to_py(py)
    }
}

/// Capability object passed into Python `on_message(ctx, msg)` and `on_tick(ctx)`.
#[pyclass(name = "AgentContext")]
struct PyAgentContext {
    #[pyo3(get)]
    id: u32,
    name: Arc<str>,
    py_name: Py<PyString>,
    #[pyo3(get)]
    time: u64,
    #[pyo3(get)]
    queue_len: usize,
    peer_ids: Arc<Py<PyDict>>,
    seed: u64,
    stream_root: Option<AgentStreams>,
    call_index: u64,
    rng: Option<TrialRng>,
    next_local_timer: u64,
    actions: Vec<PendingAction>,
}

impl PyAgentContext {
    /// Lazily initializes this callback's V1 agent stream on the first draw,
    /// matching Rust's `AgentContext::rng` without consuming a call window when
    /// a callback draws no randomness.
    fn ensure_rng(&mut self) -> &mut TrialRng {
        let seed = self.seed;
        let name = &self.name;
        let time = self.time;
        let call_index = &mut self.call_index;
        let stream_root = &mut self.stream_root;
        self.rng.get_or_insert_with(|| {
            let root = *stream_root.get_or_insert_with(|| {
                SeedDeriver::new(MasterSeed::from_u64(seed)).agent_streams(name)
            });
            let stream = root.rng(time, *call_index);
            *call_index += 1;
            stream
        })
    }
}

#[pymethods]
impl PyAgentContext {
    /// Returns the agent's name without allocating a new Python string.
    #[getter]
    fn name(&self, py: Python<'_>) -> Py<PyString> {
        self.py_name.clone_ref(py)
    }

    /// Resolves another agent's numeric ID by name, or `None` if unknown.
    fn agent_id<'py>(&self, name: &Bound<'py, PyString>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.peer_ids.bind(name.py()).get_item(name)
    }

    /// Draws a deterministic uniform float in `[0.0, 1.0)` from this tick's stream.
    fn uniform_f64(&mut self) -> f64 {
        self.ensure_rng().uniform_f64()
    }

    /// Draws a deterministic `u64` from this tick's stream.
    fn next_u64(&mut self) -> u64 {
        self.ensure_rng().next_u64()
    }

    /// Queues a message to `target` (by agent name) for end-of-tick delivery.
    fn send(&mut self, target: &Bound<'_, PyString>, payload: &Bound<'_, PyAny>) -> PyResult<()> {
        let py_payload = PyPayload::from_py(payload);
        self.actions.push(match self.agent_id(target)? {
            Some(id) => PendingAction::SendTo(target_agent_id(id.extract()?)?, py_payload),
            None => PendingAction::SendByName(target.to_cow()?.into_owned(), py_payload),
        });

        Ok(())
    }

    /// Queues a message to `target_id` for end-of-tick delivery.
    ///
    /// # Errors
    ///
    /// Returns `ValueError` if `target_id` is `2**32 - 1`.
    fn send_to(&mut self, target_id: u32, payload: &Bound<'_, PyAny>) -> PyResult<()> {
        let target = target_agent_id(target_id)?;
        self.actions
            .push(PendingAction::SendTo(target, PyPayload::from_py(payload)));
        Ok(())
    }

    /// Schedules a delayed message arriving at `time + delay`, returning a
    /// timer handle that can be passed to `cancel_timer`.
    ///
    /// # Errors
    ///
    /// Returns `ValueError` if `delay` is zero, `time + delay` exceeds
    /// `2**64 - 1`, or `target_id` is `2**32 - 1`.
    fn send_after(
        &mut self,
        delay: u64,
        target_id: u32,
        payload: &Bound<'_, PyAny>,
    ) -> PyResult<u64> {
        if delay == 0 {
            return Err(PyValueError::new_err("delay must be positive"));
        }
        if self.time.checked_add(delay).is_none() {
            return Err(PyValueError::new_err(
                "delay is too large: time + delay exceeds 2**64 - 1",
            ));
        }
        let target = target_agent_id(target_id)?;
        let local_id = self.next_local_timer;
        self.next_local_timer += 1;
        self.actions.push(PendingAction::SendAfter {
            local_id,
            delay,
            target,
            payload: PyPayload::from_py(payload),
        });
        Ok(local_id)
    }

    /// Cancels a pending delayed message previously scheduled by this agent.
    fn cancel_timer(&mut self, timer_handle: u64) {
        self.actions.push(PendingAction::CancelTimer(timer_handle));
    }

    /// Puts the agent to sleep for `ticks` ticks.
    ///
    /// # Errors
    ///
    /// Returns `ValueError` if `time + ticks` exceeds `2**64 - 1`.
    fn sleep_for(&mut self, ticks: u64) -> PyResult<()> {
        if self.time.checked_add(ticks).is_none() {
            return Err(PyValueError::new_err(
                "ticks is too large: time + ticks exceeds 2**64 - 1",
            ));
        }
        self.actions.push(PendingAction::SleepFor(ticks));
        Ok(())
    }

    /// Keeps the current message at the front of the inbox for the next visit.
    fn mark_in_progress(&mut self) {
        self.actions.push(PendingAction::SetInProgress);
    }

    /// Pauses the simulation after this tick and yields control to Python with `tag`.
    fn yield_control(&mut self, tag: String) {
        self.actions.push(PendingAction::YieldControl(tag));
    }

    /// Requests that the simulation stop after this tick with `reason`.
    fn send_halt_interrupt(&mut self, reason: String) {
        self.actions.push(PendingAction::HaltInterrupt(reason));
    }
}

/// Sentinel halt reason used when a Python callback raised an exception.
const PY_ERROR_SENTINEL: &str = "__simul_py_exception__";

/// Returns the Python reference count of `obj`.
fn py_refcnt<T>(_py: Python<'_>, obj: &Py<T>) -> isize {
    // SAFETY: Holding `Python<'_>` proves attachment to the Python interpreter,
    // and `obj` owns a valid live Python object pointer.
    unsafe { pyo3::ffi::Py_REFCNT(obj.as_ptr()) }
}

/// Ticks in the first slice of a run, after which slices adapt.
const FIRST_SLICE_TICKS: u64 = 1024;

/// How long a run may hold the interpreter before it looks for signals and
/// lets other Python threads in.
const SLICE_GOAL: Duration = Duration::from_millis(20);

/// Addition to `SLICE_GOAL` for each agent and delayed message. Starting a
/// slice visits all of them, which must stay a small part of the slice.
const SLICE_GOAL_PER_ITEM: Duration = Duration::from_nanos(200);

/// Smallest `timer_map` size at which fired timers are pruned.
const TIMER_PRUNE_MIN: usize = 64;

/// Wrapper implementing `simul::agent::Agent<PyPayload>` around any Python
/// object providing `on_message(ctx, msg)` and/or `on_tick(ctx)`.
struct PyCustomAgent {
    obj: Py<PyAny>,
    name: Arc<str>,
    py_name: Option<Py<PyString>>,
    /// Every agent's ID by name; a `dict`, so that looking up a Python string
    /// uses its cached hash. Never changes once built.
    peer_ids: Arc<Py<PyDict>>,
    seed_slot: Arc<AtomicU64>,
    cached_streams: Option<(u64, AgentStreams)>,
    last_rng_tick: Option<u64>,
    calls_this_tick: u64,
    /// Python timer handles mapped to engine timers; may still hold timers
    /// that already arrived until the next prune.
    timer_map: FxHashMap<u64, TimerId>,
    /// `timer_map` length that triggers the next prune of arrived timers.
    timer_prune_at: usize,
    next_local_timer: u64,
    /// Receives callback exceptions.
    error_slot: Arc<Mutex<Option<PyErr>>>,
    reusable_ctx: Option<Py<PyAgentContext>>,
    reusable_msg: Option<Py<PyMessage>>,
    /// Whether the last calls of `on_tick` and `on_message` found no such
    /// method, in which case the next one looks before it calls.
    lacks_method: [bool; 2],
    actions_buf: Vec<PendingAction>,
}

impl fmt::Debug for PyCustomAgent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PyCustomAgent").finish_non_exhaustive()
    }
}

impl Clone for PyCustomAgent {
    /// Copies the agent for `PySimulation::clone_snapshot`, which then gives
    /// the copy its own error and seed slots.
    fn clone(&self) -> Self {
        let (cloned_obj, cloned_py_name) = Python::attach(|py| {
            let py_name = self.py_name.as_ref().map(|s| s.clone_ref(py));
            (clone_or_deep_copy(py, &self.obj), py_name)
        });
        Self {
            obj: cloned_obj,
            name: Arc::clone(&self.name),
            py_name: cloned_py_name,
            peer_ids: Arc::clone(&self.peer_ids),
            seed_slot: Arc::clone(&self.seed_slot),
            cached_streams: self.cached_streams,
            last_rng_tick: self.last_rng_tick,
            calls_this_tick: self.calls_this_tick,
            timer_map: self.timer_map.clone(),
            timer_prune_at: self.timer_prune_at,
            next_local_timer: self.next_local_timer,
            error_slot: Arc::clone(&self.error_slot),
            reusable_ctx: None,
            reusable_msg: None,
            lacks_method: self.lacks_method,
            actions_buf: Vec::new(),
        }
    }
}

impl PyCustomAgent {
    /// Replays buffered Python actions onto the real `AgentContext`, retaining
    /// the scratch vector's allocation for future callbacks.
    fn apply_actions(
        &mut self,
        ctx: &mut AgentContext<'_, PyPayload>,
        actions: &mut Vec<PendingAction>,
    ) {
        for action in actions.drain(..) {
            match action {
                PendingAction::SendByName(target, payload) => ctx.send(&target, payload),
                PendingAction::SendTo(target, payload) => ctx.send_to(target, payload),
                PendingAction::SendAfter {
                    local_id,
                    delay,
                    target,
                    payload,
                } => {
                    let timer = ctx.send_after(delay, target, payload);
                    if self.timer_map.len() >= self.timer_prune_at {
                        // A timer that arrived at or before `now` was already
                        // delivered, so cancelling it is a no-op either way.
                        let now = ctx.time();
                        self.timer_map.retain(|_, timer| timer.arrival() > now);
                        self.timer_prune_at =
                            self.timer_map.len().saturating_mul(2).max(TIMER_PRUNE_MIN);
                        // `retain` scans every bucket, so release a burst's
                        // buckets to keep later prunes proportional to the
                        // live timers.
                        self.timer_map.shrink_to(self.timer_prune_at);
                    }
                    self.timer_map.insert(local_id, timer);
                }
                PendingAction::CancelTimer(local_id) => {
                    if let Some(timer) = self.timer_map.remove(&local_id) {
                        ctx.cancel_timer(timer);
                    }
                }
                PendingAction::SleepFor(ticks) => ctx.sleep_for(ticks),
                PendingAction::SetInProgress => {
                    ctx.set_processing_status(MessageProcessingStatus::InProgress);
                }
                PendingAction::YieldControl(tag) => ctx.yield_control(&tag),
                PendingAction::HaltInterrupt(reason) => ctx.send_halt_interrupt(&reason),
            }
        }
    }

    /// Acquires a `Py<PyAgentContext>`, reusing the cached Python shell when no
    /// Python reference escaped the previous callback.
    #[allow(clippy::too_many_arguments)]
    fn acquire_ctx(
        &mut self,
        py: Python<'_>,
        id: u32,
        time: u64,
        queue_len: usize,
        seed: u64,
        stream_root: Option<AgentStreams>,
        actions: Vec<PendingAction>,
    ) -> PyResult<Py<PyAgentContext>> {
        if let Some(existing) = self.reusable_ctx.take() {
            if py_refcnt(py, &existing) == 1 {
                {
                    let mut b = existing.borrow_mut(py);
                    b.id = id;
                    b.time = time;
                    b.queue_len = queue_len;
                    b.seed = seed;
                    b.stream_root = stream_root;
                    b.call_index = self.calls_this_tick;
                    b.rng = None;
                    b.next_local_timer = self.next_local_timer;
                    b.actions = actions;
                }
                return Ok(existing);
            }
        }

        let py_name = self
            .py_name
            .get_or_insert_with(|| PyString::new(py, &self.name).unbind())
            .clone_ref(py);
        Py::new(
            py,
            PyAgentContext {
                id,
                name: Arc::clone(&self.name),
                py_name,
                time,
                queue_len,
                peer_ids: Arc::clone(&self.peer_ids),
                seed,
                stream_root,
                call_index: self.calls_this_tick,
                rng: None,
                next_local_timer: self.next_local_timer,
                actions,
            },
        )
    }

    /// Acquires a `Py<PyMessage>`, reusing the cached Python shell when no
    /// Python reference escaped the previous callback.
    fn acquire_msg(&mut self, py: Python<'_>, m: &Message<PyPayload>) -> PyResult<Py<PyMessage>> {
        let source = m
            .source
            .map(|s| u32::try_from(s.index()).unwrap_or(u32::MAX));
        let destination = m
            .destination
            .map(|d| u32::try_from(d.index()).unwrap_or(u32::MAX));
        let payload = m.payload.clone_with_py(py);

        if let Some(existing) = self.reusable_msg.take() {
            if py_refcnt(py, &existing) == 1 {
                {
                    let mut b = existing.borrow_mut(py);
                    b.queued_time = m.queued_time;
                    b.source = source;
                    b.destination = destination;
                    b.payload = payload;
                }
                return Ok(existing);
            }
        }

        Py::new(
            py,
            PyMessage {
                queued_time: m.queued_time,
                source,
                destination,
                payload,
            },
        )
    }

    /// Returns whether the agent has no method `name`.
    fn is_missing(&self, py: Python<'_>, name: &Bound<'_, PyString>) -> PyResult<bool> {
        Ok(self.obj.bind(py).getattr_opt(name)?.is_none())
    }

    /// Calls method `name` with `ctx` and any `msg`, and does nothing if the
    /// agent has no such method. Recycles the `PyMessage` when Python did not
    /// retain it.
    fn call_agent(
        &mut self,
        py: Python<'_>,
        name: &Bound<'_, PyString>,
        py_ctx: &Py<PyAgentContext>,
        msg: Option<&Message<PyPayload>>,
    ) -> PyResult<()> {
        let py_msg = msg.map(|m| self.acquire_msg(py, m)).transpose()?;
        let msg_ptr = py_msg.as_ref().map_or(std::ptr::null_mut(), Py::as_ptr);
        // SAFETY: the object, the name, and the arguments before the first
        // NULL, which ends the list, are live Python objects. The call returns
        // a new reference, or NULL with an exception set. Unlike looking the
        // method up first, it needs no bound method or argument tuple.
        let result = unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                ffi::PyObject_CallMethodObjArgs(
                    self.obj.as_ptr(),
                    name.as_ptr(),
                    py_ctx.as_ptr(),
                    msg_ptr,
                    std::ptr::null_mut::<ffi::PyObject>(),
                ),
            )
        };

        if let Err(err) = result {
            if !err.is_instance_of::<PyAttributeError>(py) || !self.is_missing(py, name)? {
                return Err(err);
            }

            self.lacks_method[usize::from(msg.is_some())] = true;
        }

        if let Some(py_msg) = py_msg.filter(|m| py_refcnt(py, m) == 1) {
            py_msg.borrow_mut(py).payload = PyPayload::None;
            self.reusable_msg = Some(py_msg);
        }

        Ok(())
    }

    /// Invokes a Python callback method (`on_message` or `on_tick`) if defined.
    fn invoke(&mut self, ctx: &mut AgentContext<'_, PyPayload>, msg: Option<&Message<PyPayload>>) {
        let tick = ctx.time();
        if self.last_rng_tick != Some(tick) {
            self.last_rng_tick = Some(tick);
            self.calls_this_tick = 0;
        }
        let id = u32::try_from(ctx.id().index()).unwrap_or(u32::MAX);
        let queue_len = ctx.state().queue.len();
        let seed = self.seed_slot.load(Ordering::Relaxed);
        let stream_root = match self.cached_streams {
            Some((cached_seed, root)) if cached_seed == seed => Some(root),
            _ => None,
        };
        let mut actions_buf = std::mem::take(&mut self.actions_buf);
        actions_buf.clear();

        let result: Result<(u64, u64, Option<AgentStreams>, Vec<PendingAction>), PyErr> =
            Python::attach(|py| {
                let name = if msg.is_some() {
                    pyo3::intern!(py, "on_message")
                } else {
                    pyo3::intern!(py, "on_tick")
                };

                if self.lacks_method[usize::from(msg.is_some())] {
                    if self.is_missing(py, name)? {
                        return Ok((
                            self.calls_this_tick,
                            self.next_local_timer,
                            stream_root,
                            actions_buf,
                        ));
                    }

                    self.lacks_method[usize::from(msg.is_some())] = false;
                }

                let py_ctx =
                    self.acquire_ctx(py, id, tick, queue_len, seed, stream_root, actions_buf)?;
                let called = self.call_agent(py, name, &py_ctx, msg);
                let (next_calls, next_timer, next_root, actions) = {
                    let mut borrowed = py_ctx.borrow_mut(py);
                    (
                        borrowed.call_index,
                        borrowed.next_local_timer,
                        borrowed.stream_root,
                        std::mem::take(&mut borrowed.actions),
                    )
                };
                // Only after taking the actions, whose payloads would stay in a
                // context that the agent or the traceback keeps.
                called?;

                if py_refcnt(py, &py_ctx) == 1 {
                    py_ctx.borrow_mut(py).rng = None;
                    self.reusable_ctx = Some(py_ctx);
                }

                Ok((next_calls, next_timer, next_root, actions))
            });
        match result {
            Ok((next_calls, next_timer, next_root, mut actions)) => {
                self.calls_this_tick = next_calls;
                self.next_local_timer = next_timer;
                if let Some(root) = next_root {
                    self.cached_streams = Some((seed, root));
                }
                self.apply_actions(ctx, &mut actions);
                self.actions_buf = actions;
            }
            Err(err) => {
                if let Ok(mut slot) = self.error_slot.lock() {
                    slot.get_or_insert(err);
                }
                ctx.send_halt_interrupt(PY_ERROR_SENTINEL);
            }
        }
    }
}

impl Agent<PyPayload> for PyCustomAgent {
    fn on_message(&mut self, ctx: &mut AgentContext<'_, PyPayload>, msg: &Message<PyPayload>) {
        self.invoke(ctx, Some(msg));
    }

    fn on_tick(&mut self, ctx: &mut AgentContext<'_, PyPayload>) {
        self.invoke(ctx, None);
    }
}

/// Outcome returned by `Simulation.run_until_yield`.
#[pyclass(name = "RunOutcome")]
#[derive(Clone)]
struct PyRunOutcome {
    /// Outcome kind (`"halted"`, `"interrupted"`, `"paused_at_time"`, or `"yielded"`).
    #[pyo3(get)]
    kind: &'static str,
    #[pyo3(get)]
    agent_id: Option<u32>,
    #[pyo3(get)]
    tag: Option<String>,
    #[pyo3(get)]
    reason: Option<String>,
}

impl From<RunOutcome> for PyRunOutcome {
    fn from(outcome: RunOutcome) -> Self {
        let (kind, agent_id, tag, reason) = match outcome {
            RunOutcome::Halted => ("halted", None, None, None),
            RunOutcome::Interrupted(reason) => ("interrupted", None, None, Some(reason)),
            RunOutcome::PausedAtTime => ("paused_at_time", None, None, None),
            RunOutcome::Yielded { agent, tag } => (
                "yielded",
                Some(u32::try_from(agent.index()).unwrap_or(u32::MAX)),
                Some(tag),
                None,
            ),
        };
        Self {
            kind,
            agent_id,
            tag,
            reason,
        }
    }
}

/// Configuration for a pending agent added before building `PySimulation`.
struct PendingAgentSpec {
    name: String,
    asleep_until: Option<u64>,
    kind: PendingAgentKind,
}

/// Kind-specific configuration of a [`PendingAgentSpec`].
enum PendingAgentKind {
    PeriodicProducer {
        period: u64,
        target: String,
    },
    PeriodicConsumer {
        period: u64,
    },
    GeometricProducer {
        mean_gap: f64,
        target: String,
    },
    GeometricConsumer {
        mean_gap: f64,
    },
    Custom {
        obj: Py<PyAny>,
        proactive: bool,
        drain_all: bool,
    },
}

/// Validates a geometric agent's mean inter-event gap.
fn checked_mean_gap(mean_gap: f64) -> PyResult<f64> {
    if !mean_gap.is_finite() || mean_gap < 1.0 {
        return Err(PyValueError::new_err("mean_gap must be finite and >= 1.0"));
    }
    Ok(mean_gap)
}

/// Discrete-event simulation exposed to Python, supporting custom Python
/// agents, step/yield control, counterfactual cloning/reseeding, and tracing.
#[pyclass(name = "Simulation", unsendable)]
struct PySimulation {
    halt_time: Option<DiscreteTime>,
    seed: u64,
    seed_slot: Arc<AtomicU64>,
    trace_enabled: bool,
    strict_routing: bool,
    pending: Vec<PendingAgentSpec>,
    built: Option<Simulation<PyPayload>>,
    agent_py_names: Option<Vec<Py<PyString>>>,
    error_slot: Arc<Mutex<Option<PyErr>>>,
}

/// Builds one `AgentInitializer` from a pending Python specification.
fn build_agent_initializer(
    py: Python<'_>,
    spec: &PendingAgentSpec,
    peer_ids: &Arc<Py<PyDict>>,
    seed_slot: &Arc<AtomicU64>,
    error_slot: &Arc<Mutex<Option<PyErr>>>,
) -> PyResult<AgentInitializer<PyPayload>> {
    let PendingAgentSpec {
        name,
        asleep_until,
        kind,
    } = spec;
    let mut init = match kind {
        PendingAgentKind::PeriodicProducer { period, target } => {
            periodic_producer(name, *period, target)
        }
        PendingAgentKind::PeriodicConsumer { period } => periodic_consumer(name, *period),
        PendingAgentKind::GeometricProducer { mean_gap, target } => {
            geometric_producer(name, checked_mean_gap(*mean_gap)?, target)
        }
        PendingAgentKind::GeometricConsumer { mean_gap } => {
            geometric_consumer(name, checked_mean_gap(*mean_gap)?)
        }
        PendingAgentKind::Custom {
            obj,
            proactive,
            drain_all,
        } => {
            let custom = PyCustomAgent {
                obj: obj.clone_ref(py),
                name: Arc::from(name.as_str()),
                py_name: None,
                peer_ids: Arc::clone(peer_ids),
                seed_slot: Arc::clone(seed_slot),
                cached_streams: None,
                last_rng_tick: None,
                calls_this_tick: 0,
                timer_map: FxHashMap::default(),
                timer_prune_at: TIMER_PRUNE_MIN,
                next_local_timer: 1,
                error_slot: Arc::clone(error_slot),
                reusable_ctx: None,
                reusable_msg: None,
                lacks_method: [false; 2],
                actions_buf: Vec::new(),
            };
            let init = if *proactive {
                AgentInitializer::proactive(name, custom)
            } else {
                AgentInitializer::reactive(name, custom)
            };

            if *drain_all {
                init.drain_messages(MessageDrain::All)
            } else {
                init
            }
        }
    };
    if let Some(t) = asleep_until {
        init = init.asleep_until(*t);
    }
    Ok(init)
}

impl PySimulation {
    /// Materializes the underlying Rust `Simulation` on first run or
    /// inspection. Keeps the pending agents on failure, so that trying again
    /// reports the same error instead of running without them.
    fn ensure_built(&mut self) -> PyResult<&mut Simulation<PyPayload>> {
        if self.built.is_none() {
            let halt = self.halt_time.map_or(Halt::Never, Halt::AtTime);
            let seed_slot = Arc::new(AtomicU64::new(self.seed));
            self.seed_slot = Arc::clone(&seed_slot);
            let error_slot = Arc::new(Mutex::new(None));
            self.error_slot = Arc::clone(&error_slot);

            let mut builder = Simulation::<PyPayload>::builder(halt)
                .seed(MasterSeed::from_u64(self.seed))
                .unknown_destination_policy(if self.strict_routing {
                    UnknownDestinationPolicy::Halt
                } else {
                    UnknownDestinationPolicy::Drop
                });
            if self.trace_enabled {
                builder = builder.trace_with_payloads(true);
            }

            let agents = Python::attach(|py| {
                let peer_ids = PyDict::new(py);

                for (index, spec) in self.pending.iter().enumerate() {
                    peer_ids.set_item(&spec.name, index)?;
                }

                let peer_ids = Arc::new(peer_ids.unbind());

                self.pending
                    .iter()
                    .map(|spec| {
                        build_agent_initializer(py, spec, &peer_ids, &seed_slot, &error_slot)
                    })
                    .collect::<PyResult<Vec<_>>>()
            })?;
            let sim = builder.agents(agents).build().map_err(value_err)?;
            self.pending = Vec::new();
            self.built = Some(sim);
        }
        self.built
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("simulation failed to initialize"))
    }

    /// Re-raises any Python exception captured during agent callbacks.
    fn take_callback_error(&self) -> PyResult<()> {
        self.error_slot
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
            .map_or(Ok(()), Err)
    }

    /// Runs until `until`, a yield if `pause_at_yields`, or the end of the run.
    ///
    /// Runs in slices, since pausing never changes a run. Built-in agents
    /// execute no Python code, so without slices nothing would handle Ctrl-C.
    fn run_in_slices(
        &mut self,
        py: Python<'_>,
        until: Option<u64>,
        pause_at_yields: bool,
    ) -> PyResult<PyRunOutcome> {
        let sim = self.ensure_built()?;
        let mut slice = FIRST_SLICE_TICKS;
        let mut slice_start = sim.time();
        let outcome = loop {
            let started = Instant::now();
            let slice_end = slice_start
                .checked_add(slice)
                .filter(|&end| until.is_none_or(|until| end < until));
            let pause_at = slice_end.or(until);
            let outcome = catch_engine_panic(|| {
                if pause_at_yields {
                    return sim.run_until_yield(pause_at);
                }

                match pause_at {
                    Some(time) => sim.run_until(time),
                    None => sim.run(),
                }

                Self::finished_run_outcome(sim)
            });

            if let Some(err) = REPR_INTERRUPT.take() {
                return Err(err);
            }

            if slice_end.is_none() || !matches!(outcome, Ok(RunOutcome::PausedAtTime)) {
                break outcome;
            }

            let items = sim.agents().len() + sim.in_flight().len();
            let items = u32::try_from(items).unwrap_or(u32::MAX);
            let goal = SLICE_GOAL + SLICE_GOAL_PER_ITEM.saturating_mul(items);

            if started.elapsed() < goal {
                slice = slice.saturating_mul(2);
            } else {
                slice = (slice / 2).max(1);
            }

            py.check_signals()?;
            py.detach(|| {});
            // Slices that grew over quiet ticks would last too long once the
            // agents wake.
            slice_start = Self::next_activity(sim);
        };
        self.take_callback_error()?;
        Ok(outcome?.into())
    }

    /// Returns the earliest tick from now on at which an agent can act or a
    /// delayed message arrives, or the current tick if there is none.
    fn next_activity(sim: &Simulation<PyPayload>) -> DiscreteTime {
        let now = sim.time();
        let agents = sim
            .agents()
            .iter()
            .filter_map(|agent| match agent.state.mode {
                AgentMode::Proactive => Some(now),
                AgentMode::Reactive => (!agent.state.queue.is_empty()).then_some(now),
                AgentMode::AsleepUntil { until, .. } => Some(until),
                AgentMode::Dead => None,
            });
        let arrivals = sim
            .in_flight()
            .map(|message| message.queued_time.saturating_add(1));

        agents.chain(arrivals).min().map_or(now, |at| at.max(now))
    }

    /// Reports how the last `Simulation::run` or `Simulation::run_until`
    /// ended. They return nothing and ignore yields, so the mode and halt
    /// reason tell.
    fn finished_run_outcome(sim: &Simulation<PyPayload>) -> RunOutcome {
        match sim.mode() {
            SimulationMode::Completed => sim.halt_reason().map_or(RunOutcome::Halted, |reason| {
                RunOutcome::Interrupted(reason.to_owned())
            }),
            SimulationMode::Paused => RunOutcome::PausedAtTime,
            mode @ (SimulationMode::Constructed
            | SimulationMode::Running
            | SimulationMode::Failed) => {
                panic!("a run that returns has completed or paused, not {mode:?}")
            }
        }
    }

    /// Queues an agent for construction when the simulation is first built.
    fn push_pending(
        &mut self,
        name: String,
        asleep_until: Option<u64>,
        kind: PendingAgentKind,
    ) -> PyResult<()> {
        if self.built.is_some() {
            return Err(PyRuntimeError::new_err(
                "cannot add agents after the simulation has started",
            ));
        }
        self.pending.push(PendingAgentSpec {
            name,
            asleep_until,
            kind,
        });
        Ok(())
    }

    /// Builds a `{agent name: value}` dict over agents for which `value`
    /// returns `Some`, reusing cached Python `str` keys.
    fn agent_dict<'py, V: IntoPyObject<'py>>(
        &mut self,
        py: Python<'py>,
        value: impl Fn(&SimulationAgent<PyPayload>) -> Option<V>,
    ) -> PyResult<Py<PyDict>> {
        let _ = self.ensure_built()?;
        let sim = self
            .built
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("simulation failed to initialize"))?;
        let names = self.agent_py_names.get_or_insert_with(|| {
            sim.agents()
                .iter()
                .map(|agent| PyString::new(py, agent.name()).unbind())
                .collect()
        });
        let dict = PyDict::new(py);
        for (name, agent) in names.iter().zip(sim.agents()) {
            if let Some(v) = value(agent) {
                dict.set_item(name.bind(py), v)?;
            }
        }
        Ok(dict.unbind())
    }
}

#[pymethods]
impl PySimulation {
    /// Shows the garbage collector the agents and payloads held here, so that
    /// an agent that refers back to its simulation does not leak.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for spec in &self.pending {
            if let PendingAgentKind::Custom { obj, .. } = &spec.kind {
                visit.call(obj)?;
            }
        }

        let Some(sim) = &self.built else {
            return Ok(());
        };

        for agent in sim.agents() {
            if let Some(custom) = agent.downcast_ref::<PyCustomAgent>() {
                visit.call(&custom.obj)?;
            }

            for message in &agent.state.queue {
                message.payload.traverse(&visit)?;
            }
        }

        for message in sim.in_flight() {
            message.payload.traverse(&visit)?;
        }

        Ok(())
    }

    /// Drops the agents and payloads to break a reference cycle.
    fn __clear__(&mut self) {
        self.pending = Vec::new();
        self.built = None;
    }

    /// Creates a new simulation with optional `halt_time` (`None` = `Halt::Never`).
    #[new]
    #[pyo3(signature = (halt_time=None, seed=0, trace=false, strict_routing=false))]
    fn new(halt_time: Option<u64>, seed: u64, trace: bool, strict_routing: bool) -> Self {
        Self {
            halt_time,
            seed,
            seed_slot: Arc::new(AtomicU64::new(seed)),
            trace_enabled: trace,
            strict_routing,
            pending: Vec::new(),
            built: None,
            agent_py_names: None,
            error_slot: Arc::new(Mutex::new(None)),
        }
    }

    /// Adds a built-in periodic producer agent.
    #[pyo3(signature = (name, period, target, asleep_until=None))]
    fn add_periodic_producer(
        &mut self,
        name: String,
        period: u64,
        target: String,
        asleep_until: Option<u64>,
    ) -> PyResult<()> {
        let kind = PendingAgentKind::PeriodicProducer { period, target };
        self.push_pending(name, asleep_until, kind)
    }

    /// Adds a built-in periodic consumer agent.
    #[pyo3(signature = (name, period, asleep_until=None))]
    fn add_periodic_consumer(
        &mut self,
        name: String,
        period: u64,
        asleep_until: Option<u64>,
    ) -> PyResult<()> {
        let kind = PendingAgentKind::PeriodicConsumer { period };
        self.push_pending(name, asleep_until, kind)
    }

    /// Adds a built-in geometric producer agent.
    #[pyo3(signature = (name, mean_gap, target, asleep_until=None))]
    fn add_geometric_producer(
        &mut self,
        name: String,
        mean_gap: f64,
        target: String,
        asleep_until: Option<u64>,
    ) -> PyResult<()> {
        let kind = PendingAgentKind::GeometricProducer { mean_gap, target };
        self.push_pending(name, asleep_until, kind)
    }

    /// Adds a built-in geometric consumer agent.
    #[pyo3(signature = (name, mean_gap, asleep_until=None))]
    fn add_geometric_consumer(
        &mut self,
        name: String,
        mean_gap: f64,
        asleep_until: Option<u64>,
    ) -> PyResult<()> {
        let kind = PendingAgentKind::GeometricConsumer { mean_gap };
        self.push_pending(name, asleep_until, kind)
    }

    /// Adds a custom Python agent object implementing `on_message(ctx, msg)`
    /// and/or `on_tick(ctx)`.
    #[pyo3(signature = (name, agent, proactive=false, drain_all=false, asleep_until=None))]
    fn add_agent(
        &mut self,
        name: String,
        agent: Py<PyAny>,
        proactive: bool,
        drain_all: bool,
        asleep_until: Option<u64>,
    ) -> PyResult<()> {
        let kind = PendingAgentKind::Custom {
            obj: agent,
            proactive,
            drain_all,
        };
        self.push_pending(name, asleep_until, kind)
    }

    /// Runs the simulation until it halts or is interrupted; `yield_control`
    /// requests do not stop it.
    ///
    /// # Errors
    ///
    /// Returns the exception a custom agent raised, or `RuntimeError` if time
    /// would exceed `2**64 - 1`, after which `mode` is `"failed"`. An
    /// exception from a signal handler, such as `KeyboardInterrupt`, leaves the
    /// simulation paused between ticks, and another run continues it; but if
    /// the handler ran during an agent's callback, that agent raised it.
    fn run(&mut self, py: Python<'_>) -> PyResult<PyRunOutcome> {
        self.run_in_slices(py, None, false)
    }

    /// Runs until `time` (without executing `time`) unless the run halts or
    /// is interrupted first; `yield_control` requests do not stop it.
    ///
    /// # Errors
    ///
    /// As `run`.
    fn run_until(&mut self, py: Python<'_>, time: u64) -> PyResult<PyRunOutcome> {
        self.run_in_slices(py, Some(time), false)
    }

    /// Runs until an agent yields, `max_time` is reached, or the run halts.
    ///
    /// # Errors
    ///
    /// As `run`.
    #[pyo3(signature = (max_time=None))]
    fn run_until_yield(&mut self, py: Python<'_>, max_time: Option<u64>) -> PyResult<PyRunOutcome> {
        self.run_in_slices(py, max_time, true)
    }

    /// Deep-clones the simulation snapshot for independent counterfactual
    /// branching. Custom agents and undelivered payloads are deep-copied
    /// together, so objects they share stay shared within the branch.
    ///
    /// # Errors
    ///
    /// Returns the `copy.deepcopy` error of any custom agent object or payload
    /// that cannot be deep-copied, rather than a branch sharing it with this
    /// one.
    fn clone_snapshot(&mut self, py: Python<'_>) -> PyResult<Self> {
        let sim = self.ensure_built()?;
        // A `__deepcopy__` method may snapshot another simulation meanwhile.
        let outer = SNAPSHOT_COPY.replace(Some(SnapshotCopy {
            memo: PyDict::new(py).unbind(),
            error: None,
        }));
        let mut cloned = sim.clone();

        if let Some(err) = SNAPSHOT_COPY.replace(outer).and_then(|copy| copy.error) {
            return Err(err);
        }

        // Attach fresh error and seed slots so branches evolve independently.
        let fresh_error_slot = Arc::new(Mutex::new(None));
        let fresh_seed_slot = Arc::new(AtomicU64::new(self.seed));
        for index in 0..cloned.agents().len() {
            let custom = u32::try_from(index)
                .ok()
                .and_then(|idx| cloned.agent_mut(AgentId::new(idx)))
                .and_then(|a| a.downcast_mut::<PyCustomAgent>());

            if let Some(custom) = custom {
                custom.error_slot = Arc::clone(&fresh_error_slot);
                custom.seed_slot = Arc::clone(&fresh_seed_slot);
            }
        }
        Ok(Self {
            halt_time: self.halt_time,
            seed: self.seed,
            seed_slot: fresh_seed_slot,
            trace_enabled: self.trace_enabled,
            strict_routing: self.strict_routing,
            pending: Vec::new(),
            built: Some(cloned),
            agent_py_names: None,
            error_slot: fresh_error_slot,
        })
    }

    /// Replaces the simulation's RNG root seed for all future ticks.
    fn reseed(&mut self, seed: u64) -> PyResult<()> {
        self.seed = seed;
        self.seed_slot.store(seed, Ordering::Relaxed);
        self.ensure_built()?.reseed(MasterSeed::from_u64(seed));
        Ok(())
    }

    /// Pushes an external message directly into `agent_name`'s inbox.
    fn push_message(&mut self, agent_name: &str, payload: &Bound<'_, PyAny>) -> PyResult<()> {
        let sim = self.ensure_built()?;
        let now = sim.time();
        let unknown = || PyValueError::new_err(format!("unknown agent '{agent_name}'"));
        let target_id = sim.agent_id(agent_name).ok_or_else(unknown)?;
        let agent = sim.agent_mut(target_id).ok_or_else(unknown)?;
        let mut msg = Message::new(now, PyPayload::from_py(payload));
        msg.destination = Some(target_id);
        agent.state.queue.push_back(msg);
        Ok(())
    }

    /// Returns the live Python object backing custom agent `name`.
    fn agent(&mut self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        let sim = self.ensure_built()?;
        let custom = sim
            .find_by_name(name)
            .and_then(|a| a.downcast_ref::<PyCustomAgent>())
            .ok_or_else(|| {
                PyValueError::new_err(format!("no custom Python agent named '{name}'"))
            })?;
        Ok(custom.obj.clone_ref(py))
    }

    /// Current simulation tick.
    #[getter]
    fn time(&mut self) -> PyResult<u64> {
        Ok(self.ensure_built()?.time())
    }

    /// Current simulation mode (`"constructed"`, `"running"`, `"paused"`, `"completed"`, `"failed"`).
    #[getter]
    fn mode(&mut self) -> PyResult<&'static str> {
        Ok(match self.ensure_built()?.mode() {
            SimulationMode::Constructed => "constructed",
            SimulationMode::Running => "running",
            SimulationMode::Paused => "paused",
            SimulationMode::Completed => "completed",
            SimulationMode::Failed => "failed",
        })
    }

    /// Halt interrupt reason, if any.
    #[getter]
    fn halt_reason(&mut self) -> PyResult<Option<String>> {
        Ok(self.ensure_built()?.halt_reason().map(ToOwned::to_owned))
    }

    /// Yield tag from the latest `yield_control`, if paused at a yield.
    #[getter]
    fn yield_tag(&mut self) -> PyResult<Option<String>> {
        Ok(self.ensure_built()?.yield_tag().map(ToOwned::to_owned))
    }

    /// Number of messages addressed to unknown destinations.
    #[getter]
    fn unknown_destination_count(&mut self) -> PyResult<u64> {
        Ok(self.ensure_built()?.unknown_destination_count())
    }

    /// Consumed message counts by agent name.
    fn consumed_counts(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.agent_dict(py, |agent| Some(agent.consumed_count()))
    }

    /// Produced message counts by agent name.
    fn produced_counts(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.agent_dict(py, |agent| Some(agent.produced_count()))
    }

    /// Current queue depths by agent name.
    fn queue_lengths(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.agent_dict(py, |agent| Some(agent.state.queue.len()))
    }

    /// Mean message wait durations by agent name.
    fn avg_wait_times(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.agent_dict(py, SimulationAgent::avg_wait)
    }

    /// Enables structured lifecycle tracing (with `repr()` payloads) from the current tick onward.
    fn enable_trace(&mut self) -> PyResult<()> {
        self.ensure_built()?.enable_trace_with_payloads();
        Ok(())
    }

    /// Disables further trace recording while retaining recorded events.
    fn disable_trace(&mut self) -> PyResult<()> {
        self.ensure_built()?.disable_trace();
        Ok(())
    }

    /// Returns recorded trace events serialized as JSONL, or `None` if tracing was never enabled.
    fn trace_jsonl(&mut self) -> PyResult<Option<String>> {
        Ok(self.ensure_built()?.trace().map(SimulationTrace::to_jsonl))
    }

    /// Returns recorded trace events serialized as Chrome Trace / Perfetto JSON.
    fn trace_perfetto_json(&mut self) -> PyResult<Option<String>> {
        Ok(self
            .ensure_built()?
            .trace()
            .map(SimulationTrace::to_perfetto_json))
    }

    /// Runs a windowed forensic trace on a clone of this simulation over
    /// `[start, end)`.
    ///
    /// # Errors
    ///
    /// Returns the exception a custom agent raised during the replay, rather
    /// than the trace of a replay cut short by it.
    #[pyo3(signature = (start, end=None))]
    fn forensic_trace_perfetto(
        &mut self,
        py: Python<'_>,
        start: u64,
        end: Option<u64>,
    ) -> PyResult<String> {
        // As `forensic_replay_with_payloads`, but in slices, so that signals
        // are handled.
        let mut replay = self.clone_snapshot(py)?;
        let sim = replay.ensure_built()?;
        drop(sim.take_trace());

        if start > sim.time() {
            replay.run_in_slices(py, Some(start), false)?;
        }

        let sim = replay.ensure_built()?;
        sim.enable_trace_with_payloads();

        if sim.mode() != SimulationMode::Completed {
            replay.run_in_slices(py, end, false)?;
        }

        let trace = replay.ensure_built()?.take_trace().unwrap_or_default();
        Ok(trace.to_perfetto_json())
    }
}

/// Validates that `obj` is a non-`str` Python sequence using the exact same
/// `PySequence_Check` protocol as `PyO3`'s `Vec<T>` extraction (accepting
/// `list`, `tuple`, `array.array`, `collections.abc.Sequence`, etc. and
/// rejecting `str`, generators, dicts, and sets).
fn validate_py_sequence(obj: &Bound<'_, PyAny>) -> PyResult<()> {
    if obj.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err("Can't extract `str` to `Vec`"));
    }
    // SAFETY: `obj` is a valid live Python object while the GIL is held.
    if unsafe { ffi::PySequence_Check(obj.as_ptr()) } == 0 {
        let type_name = obj.get_type().name().map_or_else(
            |_| "object".to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        return Err(PyTypeError::new_err(format!(
            "'{type_name}' object is not an instance of 'Sequence'"
        )));
    }
    Ok(())
}

/// Longest sequence for which room is reserved before reading it, since
/// `__len__` may claim any length.
const MAX_LEN_HINT: usize = 1 << 20;

/// Capacity hint for streaming `seq`: its length, or 0 for `str` and unsized objects.
fn len_hint(seq: &Bound<'_, PyAny>) -> usize {
    if seq.is_instance_of::<PyString>() {
        0
    } else {
        seq.len().unwrap_or(0).min(MAX_LEN_HINT)
    }
}

/// Raises `MemoryError` if `count` values of `T` cannot be allocated, where
/// allocating them would panic or abort the process.
fn check_allocatable<T>(count: usize) -> PyResult<()> {
    Vec::<T>::new()
        .try_reserve_exact(count)
        .map_err(|err| PyMemoryError::new_err(err.to_string()))
}

/// Exact `list` or `tuple` whose items can be read as borrowed pointers
/// without refcount churn.
trait BorrowedSeq<'py> {
    fn seq_len(&self) -> usize;
    /// Returns item `idx` as a borrowed pointer; callers keep `idx` below the
    /// current length before dereferencing it.
    fn borrowed_item(&self, idx: ffi::Py_ssize_t) -> *mut ffi::PyObject;
    fn owned_item(&self, i: usize) -> PyResult<Bound<'py, PyAny>>;
}

impl<'py> BorrowedSeq<'py> for Bound<'py, PyList> {
    fn seq_len(&self) -> usize {
        self.len()
    }
    fn borrowed_item(&self, idx: ffi::Py_ssize_t) -> *mut ffi::PyObject {
        // SAFETY: `self` is a live list and the GIL is held; out-of-range
        // indices return NULL instead of reading out of bounds.
        unsafe { ffi::PyList_GetItem(self.as_ptr(), idx) }
    }
    fn owned_item(&self, i: usize) -> PyResult<Bound<'py, PyAny>> {
        self.get_item(i)
    }
}

impl<'py> BorrowedSeq<'py> for Bound<'py, PyTuple> {
    fn seq_len(&self) -> usize {
        self.len()
    }
    fn borrowed_item(&self, idx: ffi::Py_ssize_t) -> *mut ffi::PyObject {
        // SAFETY: `self` is a live tuple and the GIL is held; out-of-range
        // indices return NULL instead of reading out of bounds.
        unsafe { ffi::PyTuple_GetItem(self.as_ptr(), idx) }
    }
    fn owned_item(&self, i: usize) -> PyResult<Bound<'py, PyAny>> {
        self.get_item(i)
    }
}

/// Returns the shared length of `a` and `b`, or a `ValueError` with `msg`.
fn equal_len<'py>(
    a: &impl BorrowedSeq<'py>,
    b: &impl BorrowedSeq<'py>,
    msg: &'static str,
) -> PyResult<usize> {
    let len = a.seq_len();
    if len == b.seq_len() {
        Ok(len)
    } else {
        Err(PyValueError::new_err(msg))
    }
}

const PAIR_LEN_ERR: &str = "baseline and challenger must have equal length";

/// Extracts an `f64` from a borrowed `PyObject` pointer inside a `list` or `tuple`
/// without refcount churn when it is an exact Python `float`.
#[inline]
fn extract_borrowed_f64(
    item: *mut ffi::PyObject,
    float_type: *mut ffi::PyTypeObject,
) -> Option<f64> {
    // SAFETY: Caller holds the GIL and `item` is a valid borrowed `PyObject` pointer.
    // For exact `PyFloat`, `PyFloat_AsDouble` reads the double directly without
    // executing Python code or mutating containers.
    unsafe {
        if ffi::Py_TYPE(item) == float_type {
            Some(ffi::PyFloat_AsDouble(item))
        } else {
            None
        }
    }
}

/// Streams `f64` elements from a Python sequence directly into `observe` without
/// allocating an intermediate `Vec<f64>`, keeping `ReduceError` conversion out of
/// the hot loop.
fn for_each_py_f64(
    seq: &Bound<'_, PyAny>,
    mut observe: impl FnMut(f64) -> Result<(), ReduceError>,
) -> PyResult<()> {
    if let Ok(list) = seq.cast_exact::<PyList>() {
        return for_each_borrowed_f64(list, observe);
    }
    if let Ok(tuple) = seq.cast_exact::<PyTuple>() {
        return for_each_borrowed_f64(tuple, observe);
    }
    validate_py_sequence(seq)?;
    for item in seq.try_iter()? {
        observe(item?.extract::<f64>()?).map_err(value_err)?;
    }
    Ok(())
}

/// Fast path of [`for_each_py_f64`] over an exact `list` or `tuple`.
fn for_each_borrowed_f64<'py>(
    seq: &impl BorrowedSeq<'py>,
    mut observe: impl FnMut(f64) -> Result<(), ReduceError>,
) -> PyResult<()> {
    let float_type = &raw mut ffi::PyFloat_Type;
    let mut len = seq.seq_len();
    let mut i = 0;
    while i < len {
        let Ok(idx) = ffi::Py_ssize_t::try_from(i) else {
            break;
        };
        // `i < len == seq.seq_len()`: the length only changes when fallback
        // extraction runs Python code, after which it is re-read.
        let val = if let Some(v) = extract_borrowed_f64(seq.borrowed_item(idx), float_type) {
            v
        } else {
            let v = seq.owned_item(i)?.extract::<f64>()?;
            len = seq.seq_len();
            v
        };
        observe(val).map_err(value_err)?;
        i += 1;
    }
    Ok(())
}

/// Streams exact Python `bool` elements from a sequence without allocating an
/// intermediate `Vec<bool>`, using pointer identity against `Py_True`/`Py_False`.
fn for_each_py_bool(seq: &Bound<'_, PyAny>, mut observe: impl FnMut(bool)) -> PyResult<()> {
    // SAFETY: GIL is held (`seq` carries `'py`); `Py_True`/`Py_False` return singleton pointers.
    let singletons = unsafe { (ffi::Py_True(), ffi::Py_False()) };
    if let Ok(list) = seq.cast_exact::<PyList>() {
        return for_each_borrowed_bool(list, singletons, observe);
    }
    if let Ok(tuple) = seq.cast_exact::<PyTuple>() {
        return for_each_borrowed_bool(tuple, singletons, observe);
    }
    validate_py_sequence(seq)?;
    for item in seq.try_iter()? {
        let item = item?;
        observe(match exact_bool(item.as_ptr(), singletons) {
            Some(b) => b,
            None => item.extract::<bool>()?,
        });
    }
    Ok(())
}

/// Classifies `item` as `True`/`False` by identity against the `(Py_True, Py_False)` singletons.
#[inline]
fn exact_bool(
    item: *mut ffi::PyObject,
    (py_true, py_false): (*mut ffi::PyObject, *mut ffi::PyObject),
) -> Option<bool> {
    if std::ptr::eq(item, py_true) {
        Some(true)
    } else if std::ptr::eq(item, py_false) {
        Some(false)
    } else {
        None
    }
}

/// Fast path of [`for_each_py_bool`] over an exact `list` or `tuple`.
fn for_each_borrowed_bool<'py>(
    seq: &impl BorrowedSeq<'py>,
    singletons: (*mut ffi::PyObject, *mut ffi::PyObject),
    mut observe: impl FnMut(bool),
) -> PyResult<()> {
    for i in 0..seq.seq_len() {
        let Ok(idx) = ffi::Py_ssize_t::try_from(i) else {
            break;
        };
        // No Python code runs on the identity path, so `i` stays in bounds.
        observe(match exact_bool(seq.borrowed_item(idx), singletons) {
            Some(b) => b,
            None => seq.owned_item(i)?.extract::<bool>()?,
        });
    }
    Ok(())
}

/// Streams matched `(baseline, challenger)` float pairs from two exact `list`s
/// or two exact `tuple`s.
fn for_each_borrowed_pair<'py, S: BorrowedSeq<'py>>(
    b_seq: &S,
    c_seq: &S,
    mut observe: impl FnMut(f64, f64),
) -> PyResult<usize> {
    let float_type = &raw mut ffi::PyFloat_Type;
    let mut len = equal_len(b_seq, c_seq, PAIR_LEN_ERR)?;
    let mut i = 0;
    while i < len {
        let Ok(idx) = ffi::Py_ssize_t::try_from(i) else {
            break;
        };
        // `i < len` matches both current lengths, which only change when
        // fallback extraction runs Python code, after which they are re-read.
        let (b_val, c_val) = if let (Some(b), Some(c)) = (
            extract_borrowed_f64(b_seq.borrowed_item(idx), float_type),
            extract_borrowed_f64(c_seq.borrowed_item(idx), float_type),
        ) {
            (b, c)
        } else {
            let b = b_seq.owned_item(i)?.extract::<f64>()?;
            let c = c_seq.owned_item(i)?.extract::<f64>()?;
            len = equal_len(b_seq, c_seq, PAIR_LEN_ERR)?;
            (b, c)
        };
        observe(b_val, c_val);
        i += 1;
    }
    Ok(len)
}

/// Streams matched `(baseline, challenger)` float pairs from two Python sequences
/// in lockstep without allocating intermediate `Vec` or `TrialRecord` buffers.
fn for_each_py_f64_pair(
    baseline: &Bound<'_, PyAny>,
    challenger: &Bound<'_, PyAny>,
    mut observe: impl FnMut(f64, f64),
) -> PyResult<usize> {
    if let (Ok(b_list), Ok(c_list)) = (
        baseline.cast_exact::<PyList>(),
        challenger.cast_exact::<PyList>(),
    ) {
        return for_each_borrowed_pair(b_list, c_list, observe);
    }
    if let (Ok(b_tup), Ok(c_tup)) = (
        baseline.cast_exact::<PyTuple>(),
        challenger.cast_exact::<PyTuple>(),
    ) {
        return for_each_borrowed_pair(b_tup, c_tup, observe);
    }
    validate_py_sequence(baseline)?;
    validate_py_sequence(challenger)?;
    let mut b_iter = baseline.try_iter()?;
    let mut c_iter = challenger.try_iter()?;
    let mut count = 0_usize;
    loop {
        match (b_iter.next(), c_iter.next()) {
            (Some(b), Some(c)) => {
                observe(b?.extract::<f64>()?, c?.extract::<f64>()?);
                count += 1;
            }
            (None, None) => return Ok(count),
            _ => return Err(PyValueError::new_err(PAIR_LEN_ERR)),
        }
    }
}

/// Finite scalar summary with two-sided 95% Student-t confidence intervals.
#[pyclass(name = "ScalarSummary")]
#[derive(Clone)]
struct PyScalarSummary {
    inner: ScalarSummary,
}

#[pymethods]
impl PyScalarSummary {
    /// Reduces a sequence of finite floats without intermediate allocation.
    #[staticmethod]
    fn from_values(values: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut reducer = ScalarReducer::default();
        for_each_py_f64(values, |val| reducer.observe(val))?;
        let inner = reducer.finish().map_err(value_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn count(&self) -> u64 {
        self.inner.count()
    }
    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean()
    }
    #[getter]
    fn sample_variance(&self) -> Option<f64> {
        self.inner.sample_variance()
    }
    #[getter]
    fn standard_error(&self) -> Option<f64> {
        self.inner.standard_error()
    }
    #[getter]
    fn min(&self) -> f64 {
        self.inner.min()
    }
    #[getter]
    fn max(&self) -> f64 {
        self.inner.max()
    }

    /// Two-sided 95% Student-t confidence interval `(lower, upper)`.
    fn ci_95(&self) -> Option<(f64, f64)> {
        self.inner.ci_95()
    }
}

/// Bernoulli summary with Wilson-score confidence intervals.
#[pyclass(name = "BernoulliSummary")]
#[derive(Clone)]
struct PyBernoulliSummary {
    inner: BernoulliSummary,
}

#[pymethods]
impl PyBernoulliSummary {
    /// Reduces a sequence of booleans with optional custom Wilson z-score.
    #[staticmethod]
    #[pyo3(signature = (results, wilson_z=None))]
    fn from_results(results: &Bound<'_, PyAny>, wilson_z: Option<f64>) -> PyResult<Self> {
        let mut reducer = match wilson_z {
            Some(z) => BernoulliReducer::new(z).map_err(value_err)?,
            None => BernoulliReducer::default(),
        };
        for_each_py_bool(results, |ok| reducer.observe(ok))?;
        let inner = reducer.finish().map_err(value_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn attempts(&self) -> u64 {
        self.inner.attempts()
    }
    #[getter]
    fn successes(&self) -> u64 {
        self.inner.successes()
    }
    #[getter]
    fn rate(&self) -> f64 {
        self.inner.rate()
    }
    #[getter]
    fn wilson_lower(&self) -> f64 {
        self.inner.wilson_lower()
    }
    #[getter]
    fn wilson_upper(&self) -> f64 {
        self.inner.wilson_upper()
    }
}

/// Exact empirical quantile and `CVaR` summary.
#[pyclass(name = "QuantileSummary")]
#[derive(Clone)]
struct PyQuantileSummary {
    inner: QuantileSummary,
}

#[pymethods]
impl PyQuantileSummary {
    /// Reduces a sequence of finite floats into exact order statistics.
    #[staticmethod]
    fn from_values(values: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut reducer = QuantileReducer::with_capacity(len_hint(values));
        for_each_py_f64(values, |val| reducer.observe(val))?;
        let inner = reducer.finish().map_err(value_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn count(&self) -> u64 {
        self.inner.count()
    }
    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean()
    }
    #[getter]
    fn min(&self) -> f64 {
        self.inner.min()
    }
    #[getter]
    fn max(&self) -> f64 {
        self.inner.max()
    }
    fn median(&self) -> f64 {
        self.inner.median()
    }
    fn p90(&self) -> f64 {
        self.inner.p90()
    }
    fn p95(&self) -> f64 {
        self.inner.p95()
    }
    fn p99(&self) -> f64 {
        self.inner.p99()
    }
    fn p999(&self) -> f64 {
        self.inner.p999()
    }
    fn quantile(&self, p: f64) -> PyResult<f64> {
        Ok(self.inner.quantile(Probability::new(p).map_err(value_err)?))
    }
    fn upper_cvar(&self, alpha: f64) -> PyResult<f64> {
        Ok(self
            .inner
            .upper_cvar(Probability::new(alpha).map_err(value_err)?))
    }
    fn lower_cvar(&self, tail: f64) -> PyResult<f64> {
        Ok(self
            .inner
            .lower_cvar(Probability::new(tail).map_err(value_err)?))
    }
}

/// Paired-difference CRN comparison (`challenger - baseline`).
#[pyclass(name = "PairedScalarSummary")]
#[derive(Clone)]
struct PyPairedScalarSummary {
    usable_pairs: u32,
    challenger_wins: u32,
    baseline_wins: u32,
    ties: u32,
    difference: ScalarSummary,
    baseline: ScalarSummary,
    challenger: ScalarSummary,
}

#[pymethods]
impl PyPairedScalarSummary {
    /// Compares matched sequences `baseline` and `challenger` replication by replication.
    #[staticmethod]
    fn from_pairs(baseline: &Bound<'_, PyAny>, challenger: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut diff_reducer = ScalarReducer::default();
        let mut base_reducer = ScalarReducer::default();
        let mut chal_reducer = ScalarReducer::default();
        let mut baseline_non_finite = 0_u32;
        let mut challenger_non_finite = 0_u32;
        let mut usable_pairs = 0_u32;
        let mut challenger_wins = 0_u32;
        let mut baseline_wins = 0_u32;
        let mut ties = 0_u32;
        let mut reduction = Ok(());

        let count = for_each_py_f64_pair(baseline, challenger, |b_raw, c_raw| {
            let base_val = FiniteValue::new(b_raw).ok();
            if base_val.is_none() {
                baseline_non_finite += 1;
            }
            let chal_val = FiniteValue::new(c_raw).ok();
            if chal_val.is_none() {
                challenger_non_finite += 1;
            }
            if let (Some(b), Some(c)) = (base_val, chal_val) {
                usable_pairs += 1;
                match c.cmp(&b) {
                    CmpOrdering::Greater => challenger_wins += 1,
                    CmpOrdering::Less => baseline_wins += 1,
                    CmpOrdering::Equal => ties += 1,
                }
                let diff = c.get() - b.get();
                if diff.is_finite() {
                    reduction = reduction
                        .and_then(|()| diff_reducer.observe(diff))
                        .and_then(|()| base_reducer.observe(b.get()))
                        .and_then(|()| chal_reducer.observe(c.get()));
                } else {
                    reduction = Err(ReduceError::ArithmeticOverflow);
                }
            }
        })?;

        if count == 0 {
            return Err(value_err(PairedCompareError::Empty));
        }
        if u32::try_from(count).is_err() {
            return Err(value_err(PairedCompareError::TooManyRecords));
        }
        if baseline_non_finite > 0 || challenger_non_finite > 0 {
            return Err(value_err(PairedCompareError::NonFinite {
                baseline_observations: baseline_non_finite,
                challenger_observations: challenger_non_finite,
            }));
        }
        if usable_pairs == 0 {
            return Err(value_err(PairedCompareError::NoUsablePairs));
        }

        let finish = |res: Result<(), ReduceError>, r: ScalarReducer| {
            res.and_then(|()| r.finish())
                .map_err(|_| value_err(PairedCompareError::ArithmeticOverflow))
        };
        let difference = finish(reduction, diff_reducer)?;
        let baseline_summary = finish(Ok(()), base_reducer)?;
        let challenger_summary = finish(Ok(()), chal_reducer)?;

        Ok(Self {
            usable_pairs,
            challenger_wins,
            baseline_wins,
            ties,
            difference,
            baseline: baseline_summary,
            challenger: challenger_summary,
        })
    }

    #[getter]
    fn usable_pairs(&self) -> u32 {
        self.usable_pairs
    }
    #[getter]
    fn challenger_wins(&self) -> u32 {
        self.challenger_wins
    }
    #[getter]
    fn baseline_wins(&self) -> u32 {
        self.baseline_wins
    }
    #[getter]
    fn ties(&self) -> u32 {
        self.ties
    }
    #[getter]
    fn mean_diff(&self) -> f64 {
        self.difference.mean()
    }
    #[getter]
    fn standard_error(&self) -> Option<f64> {
        self.difference.standard_error()
    }
    fn ci_95(&self) -> Option<(f64, f64)> {
        self.difference.ci_95()
    }
    fn variance_reduction_ratio(&self) -> Option<f64> {
        let b_var = self.baseline.sample_variance()?;
        let c_var = self.challenger.sample_variance()?;
        let d_var = self.difference.sample_variance()?;
        if d_var <= 0.0 {
            return None;
        }
        let ratio = (b_var + c_var) / d_var;
        ratio.is_finite().then_some(ratio)
    }
}

/// Dimension specification for `MixedCrossEntropyOptimizer`.
#[pyclass(name = "MixedDimension", from_py_object)]
#[derive(Clone, Copy)]
struct PyMixedDimension {
    inner: MixedDimension,
}

#[pymethods]
impl PyMixedDimension {
    #[staticmethod]
    fn continuous(lower: f64, upper: f64) -> Self {
        Self {
            inner: MixedDimension::continuous(lower, upper),
        }
    }
    #[staticmethod]
    fn circular(lower: f64, upper: f64) -> Self {
        Self {
            inner: MixedDimension::circular(lower, upper),
        }
    }
    #[staticmethod]
    fn categorical(categories: usize) -> Self {
        Self {
            inner: MixedDimension::categorical(categories),
        }
    }
    #[staticmethod]
    fn integer(min: i64, max: i64) -> Self {
        Self {
            inner: MixedDimension::integer(min, max),
        }
    }
}

/// Adapter converting [`MixedValue`] directly into a Python `float` or `int`.
#[derive(Clone, Copy)]
struct MixedValPy(MixedValue);

impl<'py> IntoPyObject<'py> for MixedValPy {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = std::convert::Infallible;

    #[inline]
    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        Ok(match self.0 {
            MixedValue::Continuous(v) => v.into_pyobject(py)?.into_any(),
            MixedValue::Category(c) => c.into_pyobject(py)?.into_any(),
            MixedValue::Integer(i) => i.into_pyobject(py)?.into_any(),
        })
    }
}

/// Adapter letting `PyList::new` consume fallible element producers directly.
struct PyFallible<T>(PyResult<T>);

impl<'py, T> IntoPyObject<'py> for PyFallible<T>
where
    T: IntoPyObject<'py>,
    PyErr: From<T::Error>,
{
    type Target = T::Target;
    type Output = T::Output;
    type Error = PyErr;

    #[inline]
    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        self.0?.into_pyobject(py).map_err(Into::into)
    }
}

/// Extracts an integer from a borrowed `PyObject` pointer when it is an exact
/// `PyLong`, via `convert` (`PyLong_AsSize_t` or `PyLong_AsLongLong`), whose
/// `error_value` result may signal a pending Python exception.
#[inline]
fn extract_borrowed_int<T: Copy + PartialEq>(
    py: Python<'_>,
    item: *mut ffi::PyObject,
    long_type: *mut ffi::PyTypeObject,
    convert: unsafe extern "C" fn(*mut ffi::PyObject) -> T,
    error_value: T,
) -> PyResult<Option<T>> {
    // SAFETY: Caller holds the GIL and `item` is a valid borrowed `PyObject` pointer.
    // For exact `PyLong`, `convert` executes no Python code.
    unsafe {
        if ffi::Py_TYPE(item) != long_type {
            return Ok(None);
        }
        let v = convert(item);
        if v == error_value {
            if let Some(err) = PyErr::take(py) {
                return Err(err);
            }
        }
        Ok(Some(v))
    }
}

const TELL_LEN_ERR: &str = "points and scores must have equal length";

/// Error for a point whose coordinate count does not match the optimizer.
fn coord_count_err(expected: usize, got: impl fmt::Display) -> PyErr {
    PyValueError::new_err(format!("expected {expected} coordinates, got {got}"))
}

/// Mixed continuous/circular/integer/categorical cross-entropy optimizer.
#[pyclass(name = "MixedCrossEntropyOptimizer")]
struct PyMixedCrossEntropyOptimizer {
    inner: MixedCrossEntropyOptimizer,
    kinds: Vec<MixedDimension>,
}

impl PyMixedCrossEntropyOptimizer {
    /// Converts a Rust slice of [`MixedValue`] into an exact-sized Python list.
    fn point_to_py(py: Python<'_>, point: &[MixedValue]) -> PyResult<Py<PyList>> {
        Ok(PyList::new(py, point.iter().copied().map(MixedValPy))?.unbind())
    }

    /// Extracts one coordinate matching `spec` from a borrowed `PyObject` pointer,
    /// returning `Ok(None)` when the element requires generic Python extraction.
    #[inline]
    fn extract_borrowed_coord(
        py: Python<'_>,
        item: *mut ffi::PyObject,
        spec: MixedDimension,
        float_type: *mut ffi::PyTypeObject,
        long_type: *mut ffi::PyTypeObject,
    ) -> PyResult<Option<MixedValue>> {
        match spec {
            MixedDimension::Continuous { .. } | MixedDimension::Circular { .. } => {
                Ok(extract_borrowed_f64(item, float_type).map(MixedValue::Continuous))
            }
            MixedDimension::Categorical { .. } => {
                let v =
                    extract_borrowed_int(py, item, long_type, ffi::PyLong_AsSize_t, usize::MAX)?;
                Ok(v.map(MixedValue::Category))
            }
            MixedDimension::Integer { .. } => {
                let v = extract_borrowed_int(py, item, long_type, ffi::PyLong_AsLongLong, -1)?;
                Ok(v.map(MixedValue::Integer))
            }
        }
    }

    /// Extracts one coordinate matching `spec` from an owned Python object.
    #[inline]
    fn extract_coord(item: &Bound<'_, PyAny>, spec: MixedDimension) -> PyResult<MixedValue> {
        match spec {
            MixedDimension::Continuous { .. } | MixedDimension::Circular { .. } => {
                Ok(MixedValue::Continuous(item.extract::<f64>()?))
            }
            MixedDimension::Categorical { .. } => {
                Ok(MixedValue::Category(item.extract::<usize>()?))
            }
            MixedDimension::Integer { .. } => Ok(MixedValue::Integer(item.extract::<i64>()?)),
        }
    }

    /// Fast-path extraction from an exact `list` or `tuple` without allocating
    /// a temporary `Vec<Bound<PyAny>>` or bumping element refcounts.
    fn borrowed_seq_to_point<'py>(
        &self,
        py: Python<'py>,
        seq: &impl BorrowedSeq<'py>,
    ) -> PyResult<Vec<MixedValue>> {
        let expected = self.kinds.len();
        let mut len = seq.seq_len();
        if len != expected {
            return Err(coord_count_err(expected, len));
        }
        let float_type = &raw mut ffi::PyFloat_Type;
        let long_type = &raw mut ffi::PyLong_Type;
        let mut out = Vec::with_capacity(expected);
        for (i, &spec) in self.kinds.iter().enumerate() {
            let Ok(idx) = ffi::Py_ssize_t::try_from(i) else {
                break;
            };
            // The length only changes when fallback extraction runs Python
            // code, after which it is re-read and checked here.
            if i >= len {
                return Err(coord_count_err(expected, len));
            }
            let item = seq.borrowed_item(idx);
            let val = if let Some(v) =
                Self::extract_borrowed_coord(py, item, spec, float_type, long_type)?
            {
                v
            } else {
                let v = Self::extract_coord(&seq.owned_item(i)?, spec)?;
                len = seq.seq_len();
                v
            };
            out.push(val);
        }
        Ok(out)
    }

    /// Converts a Python sequence into a `Vec<MixedValue>` matching `self.kinds`.
    fn py_to_point(&self, py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<MixedValue>> {
        if let Ok(list) = seq.cast_exact::<PyList>() {
            return self.borrowed_seq_to_point(py, list);
        }
        if let Ok(tuple) = seq.cast_exact::<PyTuple>() {
            return self.borrowed_seq_to_point(py, tuple);
        }
        validate_py_sequence(seq)?;
        let expected = self.kinds.len();
        let mut out = Vec::with_capacity(expected);
        let mut count = 0_usize;
        for item in seq.try_iter()? {
            let item = item?;
            if let Some(&spec) = self.kinds.get(count) {
                out.push(Self::extract_coord(&item, spec)?);
            }
            count += 1;
        }
        if count != expected {
            return Err(coord_count_err(expected, count));
        }
        Ok(out)
    }

    /// Extracts a point from a borrowed exact `list` of exact `float`/`int`
    /// coordinates, returning `Ok(None)` when generic extraction is needed.
    fn borrowed_list_point(
        &self,
        py: Python<'_>,
        pt_ptr: *mut ffi::PyObject,
    ) -> PyResult<Option<Vec<MixedValue>>> {
        // SAFETY: `pt_ptr` is a valid borrowed `PyObject` from a live list.
        if unsafe { ffi::Py_TYPE(pt_ptr) } != &raw mut ffi::PyList_Type {
            return Ok(None);
        }
        let expected = self.kinds.len();
        // SAFETY: `pt_ptr` is an exact `PyList`.
        let inner_len = unsafe { ffi::PyList_Size(pt_ptr) };
        if usize::try_from(inner_len) != Ok(expected) {
            return Err(coord_count_err(expected, inner_len));
        }
        let float_type = &raw mut ffi::PyFloat_Type;
        let long_type = &raw mut ffi::PyLong_Type;
        let mut coords = Vec::with_capacity(expected);
        for (j, &spec) in self.kinds.iter().enumerate() {
            let Ok(j_idx) = ffi::Py_ssize_t::try_from(j) else {
                break;
            };
            // SAFETY: `pt_ptr` is a live `PyList` of length `expected` and no Python code ran.
            let c_ptr = unsafe { ffi::PyList_GetItem(pt_ptr, j_idx) };
            match Self::extract_borrowed_coord(py, c_ptr, spec, float_type, long_type)? {
                Some(val) => coords.push(val),
                None => return Ok(None),
            }
        }
        Ok(Some(coords))
    }

    /// Fast-path extraction of `tell(points, scores)` when both inputs are exact `list`s.
    fn extract_tell_lists(
        &self,
        py: Python<'_>,
        pts_list: &Bound<'_, PyList>,
        sc_list: &Bound<'_, PyList>,
    ) -> PyResult<Vec<MixedCrossEntropySample>> {
        let mut len = equal_len(pts_list, sc_list, TELL_LEN_ERR)?;
        let float_type = &raw mut ffi::PyFloat_Type;
        let mut samples = Vec::with_capacity(len);
        let mut i = 0;
        while i < len {
            let Ok(idx) = ffi::Py_ssize_t::try_from(i) else {
                break;
            };
            // `i < len` matches both current lengths, which only change when
            // fallback extraction runs Python code, after which they are re-read.
            let score =
                if let Some(v) = extract_borrowed_f64(sc_list.borrowed_item(idx), float_type) {
                    v
                } else {
                    let v = sc_list.get_item(i)?.extract::<f64>()?;
                    len = equal_len(pts_list, sc_list, TELL_LEN_ERR)?;
                    if i >= len {
                        break;
                    }
                    v
                };
            let pt = if let Some(pt) = self.borrowed_list_point(py, pts_list.borrowed_item(idx))? {
                pt
            } else {
                let pt = self.py_to_point(py, &pts_list.get_item(i)?)?;
                len = equal_len(pts_list, sc_list, TELL_LEN_ERR)?;
                pt
            };
            samples.push(MixedCrossEntropySample::new(pt, score));
            i += 1;
        }
        Ok(samples)
    }
}

#[pymethods]
impl PyMixedCrossEntropyOptimizer {
    #[new]
    #[pyo3(signature = (dimensions, elite_fraction=0.15, learning_rate=0.7))]
    fn new(
        dimensions: Vec<PyMixedDimension>,
        elite_fraction: f64,
        learning_rate: f64,
    ) -> PyResult<Self> {
        let kinds: Vec<MixedDimension> = dimensions.into_iter().map(|d| d.inner).collect();

        for kind in &kinds {
            if let MixedDimension::Categorical { categories, .. } = kind {
                check_allocatable::<f64>(*categories)?;
            }
        }

        let config = MixedCrossEntropyConfig::new(kinds.clone())
            .with_elite_fraction(elite_fraction)
            .with_learning_rate(learning_rate);
        let inner = MixedCrossEntropyOptimizer::new(&config).map_err(value_err)?;
        Ok(Self { inner, kinds })
    }

    fn ask(&self, py: Python<'_>, rng: &mut PyTrialRng) -> PyResult<Py<PyList>> {
        let pt = self.inner.ask(&mut rng.inner);
        Self::point_to_py(py, &pt)
    }

    fn ask_batch(
        &self,
        py: Python<'_>,
        rng: &mut PyTrialRng,
        count: usize,
    ) -> PyResult<Py<PyList>> {
        check_allocatable::<Py<PyList>>(count)?;
        let list = PyList::new(
            py,
            (0..count).map(|_| {
                let pt = self.inner.ask(&mut rng.inner);
                PyFallible(Self::point_to_py(py, &pt))
            }),
        )?;
        Ok(list.unbind())
    }

    fn tell(
        &mut self,
        py: Python<'_>,
        points: &Bound<'_, PyAny>,
        scores: &Bound<'_, PyAny>,
    ) -> PyResult<Option<(u64, f64)>> {
        let mut samples = if let (Ok(pts_list), Ok(sc_list)) =
            (points.cast_exact::<PyList>(), scores.cast_exact::<PyList>())
        {
            self.extract_tell_lists(py, pts_list, sc_list)?
        } else {
            validate_py_sequence(points)?;
            validate_py_sequence(scores)?;
            let mut pts_iter = points.try_iter()?;
            let mut sc_iter = scores.try_iter()?;
            let mut out = Vec::with_capacity(len_hint(points));

            loop {
                match (pts_iter.next(), sc_iter.next()) {
                    (Some(pt_obj), Some(sc_obj)) => {
                        let pt = self.py_to_point(py, &pt_obj?)?;
                        let score = sc_obj?.extract::<f64>()?;
                        out.push(MixedCrossEntropySample::new(pt, score));
                    }
                    (None, None) => break,
                    _ => return Err(PyValueError::new_err(TELL_LEN_ERR)),
                }
            }
            out
        };
        let update = self.inner.tell(&mut samples).map_err(value_err)?;
        Ok(update.map(|u| (u.generation, u.best_score)))
    }

    #[getter]
    fn generation(&self) -> u64 {
        self.inner.generation()
    }

    fn best(&self, py: Python<'_>) -> PyResult<Option<(Py<PyList>, f64)>> {
        match self.inner.best() {
            Some(sample) => Ok(Some((Self::point_to_py(py, &sample.point)?, sample.score))),
            None => Ok(None),
        }
    }

    fn categorical_probabilities(&self, dimension: usize) -> Option<Vec<f64>> {
        self.inner
            .categorical_probabilities(dimension)
            .map(<[f64]>::to_vec)
    }

    fn dimension_mean(&self, dimension: usize) -> Option<f64> {
        self.inner.dimension_mean(dimension)
    }
}

/// Multi-objective Pareto frontier archive.
#[pyclass(name = "ParetoArchive")]
struct PyParetoArchive {
    inner: ParetoArchive<Py<PyAny>>,
}

#[pymethods]
impl PyParetoArchive {
    /// Shows the garbage collector the payloads, which may refer back to this
    /// archive.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for entry in self.inner.frontier() {
            visit.call(&entry.payload)?;
        }

        Ok(())
    }

    /// Drops the payloads to break a reference cycle.
    fn __clear__(&mut self) {
        if let Ok(empty) = ParetoArchive::new(self.inner.directions().to_vec()) {
            self.inner = empty;
        }
    }

    /// Creates an archive from direction strings (`"max"` or `"min"`).
    #[new]
    fn new(directions: Vec<String>) -> PyResult<Self> {
        let mut parsed = Vec::with_capacity(directions.len());
        for dir in directions {
            match dir.as_str() {
                "max" | "maximize" => parsed.push(ObjectiveDirection::Maximize),
                "min" | "minimize" => parsed.push(ObjectiveDirection::Minimize),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "invalid objective direction '{other}'; expected 'max' or 'min'"
                    )));
                }
            }
        }
        let inner = ParetoArchive::new(parsed).map_err(value_err)?;
        Ok(Self { inner })
    }

    fn insert(
        &mut self,
        candidate_id: u64,
        payload: Py<PyAny>,
        objectives: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let mut objs = Vec::with_capacity(len_hint(objectives));
        for_each_py_f64(objectives, |v| {
            objs.push(v);
            Ok(())
        })?;
        self.inner
            .insert(CandidateId::new(candidate_id), payload, objs)
            .map_err(value_err)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Returns frontier entries as list of dicts `{"candidate_id", "payload", "objectives"}`.
    fn frontier(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let k_id = pyo3::intern!(py, "candidate_id");
        let k_payload = pyo3::intern!(py, "payload");
        let k_objectives = pyo3::intern!(py, "objectives");
        let list = PyList::new(
            py,
            self.inner.frontier().iter().map(|entry| {
                PyFallible((|| {
                    let dict = PyDict::new(py);
                    dict.set_item(k_id, entry.candidate.value())?;
                    dict.set_item(k_payload, entry.payload.bind(py))?;
                    dict.set_item(k_objectives, PyList::new(py, &entry.objectives)?)?;
                    Ok(dict)
                })())
            }),
        )?;
        Ok(list.unbind())
    }

    fn crowding_distances(&self) -> Vec<f64> {
        self.inner.crowding_distances()
    }

    fn hypervolume_2d(&self, ref_x: f64, ref_y: f64) -> PyResult<f64> {
        self.inner.hypervolume_2d([ref_x, ref_y]).map_err(value_err)
    }
}

/// Uniform bounded random sampling using V1 proposal streams.
#[pyfunction(name = "sample_bounded")]
#[allow(clippy::needless_pass_by_value)]
fn py_sample_bounded(seed: u64, budget: usize, bounds: Vec<(f64, f64)>) -> PyResult<Vec<Vec<f64>>> {
    check_allocatable::<Vec<f64>>(budget)?;
    sample_bounded(MasterSeed::from_u64(seed), budget, &bounds).map_err(value_err)
}

/// Latin Hypercube space-filling sampling.
#[pyfunction(name = "sample_latin_hypercube")]
#[allow(clippy::needless_pass_by_value)]
fn py_sample_latin_hypercube(
    seed: u64,
    samples: usize,
    bounds: Vec<(f64, f64)>,
) -> PyResult<Vec<Vec<f64>>> {
    check_allocatable::<Vec<f64>>(samples)?;
    sample_latin_hypercube(MasterSeed::from_u64(seed), samples, &bounds).map_err(value_err)
}

/// Unscrambled Joe & Kuo Sobol low-discrepancy sequence (up to 32 dimensions).
#[pyfunction(name = "sample_sobol")]
#[allow(clippy::needless_pass_by_value)]
fn py_sample_sobol(samples: usize, bounds: Vec<(f64, f64)>) -> PyResult<Vec<Vec<f64>>> {
    sample_sobol(samples, &bounds).map_err(value_err)
}

/// Seeded digitally shifted Sobol quasi-random sequence (up to 32 dimensions).
#[pyfunction(name = "sample_sobol_scrambled")]
#[allow(clippy::needless_pass_by_value)]
fn py_sample_sobol_scrambled(
    seed: u64,
    samples: usize,
    bounds: Vec<(f64, f64)>,
) -> PyResult<Vec<Vec<f64>>> {
    sample_sobol_scrambled(MasterSeed::from_u64(seed), samples, &bounds).map_err(value_err)
}

/// Native Python module `simul`.
#[pymodule(name = "simul")]
fn simul_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTrialRng>()?;
    m.add_class::<PyMessage>()?;
    m.add_class::<PyAgentContext>()?;
    m.add_class::<PyRunOutcome>()?;
    m.add_class::<PySimulation>()?;
    m.add_class::<PyScalarSummary>()?;
    m.add_class::<PyBernoulliSummary>()?;
    m.add_class::<PyQuantileSummary>()?;
    m.add_class::<PyPairedScalarSummary>()?;
    m.add_class::<PyMixedDimension>()?;
    m.add_class::<PyMixedCrossEntropyOptimizer>()?;
    m.add_class::<PyParetoArchive>()?;
    m.add_function(wrap_pyfunction!(py_sample_bounded, m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_latin_hypercube, m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_sobol, m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_sobol_scrambled, m)?)?;
    Ok(())
}
