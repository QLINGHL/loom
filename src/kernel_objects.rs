//! Kernel objects and the chapter-8 syscall surface (doc ch. 8).
//!
//! The design doc defines five objects the kernel — and only the kernel —
//! may create, plus a ten-primitive syscall table that is deliberately kept
//! small ("every extra primitive doubles the audit complexity"). The syscall
//! *dispatch* already lives in [`crate::kernel::Kernel`]; this module is the
//! object layer underneath it: the five first-class object types, their
//! lifecycle rules, and one registry ([`KernelObjects`]) that owns them and
//! enforces the chapter's invariants in one place.
//!
//! The five objects, with the properties ch. 8 demands:
//!
//! * [`KernelIntent`] — a goal with constraints, a budget and success
//!   criteria. It can be clarified, abandoned, and it has a deadline.
//! * [`KernelAgent`] — an execution body with its own identity and
//!   capability set, belonging to one agent group. The group's five quotas
//!   (token / bytes-moved / capability slots / side effects / attention)
//!   are enforced here; attention is the only quota that directly bounds
//!   "how annoying the system may be" (ch. 8, ch. 14).
//! * Capability — the token itself is [`crate::capabilities::Capability`]:
//!   HMAC-signed by the authority, so it is unforgeable by construction;
//!   it attenuates (strictly narrower, never wider), delegates (delegation
//!   *is* attenuation under a new holder), and expires. This module adds the
//!   quota-checked issue/delegate/use/revoke entry points around it.
//! * [`KernelContextHandle`] — a trust-labelled view of context. It carries
//!   its [`TrustLabel`](crate::taint::TrustLabel), is tainted, reference
//!   counted, and revocable; the last release closes the view.
//! * [`KernelEffect`] — one change to the outside world: transactional,
//!   with an idempotency key, a [`Compensability`](crate::typesys::Compensability)
//!   tier and a named compensation, so it is replayable and undoable.
//!
//! The syscall table maps onto the registry like this:
//!
//! | primitive | registry method |
//! |---|---|
//! | `intent_submit` | [`KernelObjects::submit_intent`] |
//! | `ctx_attach` | [`KernelObjects::attach_context`] |
//! | `cap_request` | [`KernelObjects::request_cap`] |
//! | `act` | [`KernelObjects::apply_effect`] (books the effect; the actual dispatch is `Kernel::act`, which re-checks the capability and the e-stop latch) |
//! | `txn_commit` / `txn_abort` | [`crate::transactions::TxnManager`] via [`KernelObjects::txns`] |
//! | `mem_assert` | [`KernelObjects::mem_assert`] — provenance mandatory, no provenance, no store |
//! | `mem_recall` | [`KernelObjects::mem_recall`] — returns items + confidence; below the threshold it escalates to a `yield` instead of pressing on |
//! | `watch` | event-driven by design; see [`crate::kernel::Kernel::watch`] — polling is not offered anywhere |
//! | `yield` | [`RecallOutcome::EscalateToYield`] is the escalation; the ticket itself is issued by `Kernel::yield_request`, which charges the attention quota |
//! | `undo` | [`KernelObjects::undo_effect`] — compensation rollback, refused for irreversible effects |
//!
//! Memory writes and recalls are recorded into the decision trace
//! ([`crate::trace::DecisionTrace`]), as ch. 8 requires the kernel's
//! memory operations to be auditable (ch. 15 replay).

use crate::capabilities::{CapClaims, CapError, Capability, CapabilityAuthority, Scope};
use crate::intent::Budget;
use crate::kernel::MEMORY_HALF_LIFE_MS;
use crate::memory::{FactCategory, Memory, MemoryError, Provenance, Recall};
use crate::schedulers::{AgentGroup, CapSlot, QuotaError, Quotas};
use crate::taint::{Tainted, TrustLabel};
use crate::trace::{DecisionKind, DecisionTrace, ModelParams};
use crate::transactions::{
    compensation_status, idempotency_fingerprint, AppliedStep, CompStatus, IdemCheck, TxnError,
    TxnManager,
};
use crate::typesys::{Compensability, Effect};
use crate::{Clock, Value};
use std::collections::HashMap;
use std::rc::Rc;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Everything the kernel-object layer can refuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelObjectsError {
    UnknownIntent { id: u64 },
    UnknownAgent { id: String },
    UnknownContext { id: u64 },
    UnknownEffect { id: u64 },
    Quota(QuotaError),
    Cap(CapError),
    Memory(MemoryError),
    /// Idempotency-key refusal from the transaction layer: the key
    /// named a different step, or its effect was rolled back (ch. 15).
    Txn(TxnError),
    /// The intent is in a terminal state, so the requested transition is
    /// meaningless.
    IntentTerminal { id: u64, state: IntentState },
    /// The transition is only valid from another state.
    IntentNotActive { id: u64, state: IntentState },
    /// The context handle is revoked (or its last reference was released).
    ContextRevoked { id: u64 },
    /// The effect was never applied, so there is nothing to undo.
    EffectNotApplied { id: u64, state: EffectState },
    /// The effect cannot be compensated: irreversible, or its compensation
    /// window has closed.
    IrreversibleEffect { id: u64 },
}

impl std::fmt::Display for KernelObjectsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelObjectsError::UnknownIntent { id } => write!(f, "unknown intent {id}"),
            KernelObjectsError::UnknownAgent { id } => write!(f, "unknown agent '{id}'"),
            KernelObjectsError::UnknownContext { id } => write!(f, "unknown context handle {id}"),
            KernelObjectsError::UnknownEffect { id } => write!(f, "unknown effect {id}"),
            KernelObjectsError::Quota(e) => write!(f, "{e}"),
            KernelObjectsError::Cap(e) => write!(f, "capability error: {e}"),
            KernelObjectsError::Memory(e) => write!(f, "memory error: {e}"),
            KernelObjectsError::Txn(e) => write!(f, "transaction error: {e}"),
            KernelObjectsError::IntentTerminal { id, state } => {
                write!(f, "intent {id} is terminal ({state:?})")
            }
            KernelObjectsError::IntentNotActive { id, state } => {
                write!(f, "intent {id} is not active (state {state:?})")
            }
            KernelObjectsError::ContextRevoked { id } => {
                write!(f, "context handle {id} is revoked")
            }
            KernelObjectsError::EffectNotApplied { id, state } => {
                write!(f, "effect {id} was never applied (state {state:?})")
            }
            KernelObjectsError::IrreversibleEffect { id } => {
                write!(f, "effect {id} cannot be compensated")
            }
        }
    }
}

impl std::error::Error for KernelObjectsError {}

impl From<QuotaError> for KernelObjectsError {
    fn from(e: QuotaError) -> Self {
        KernelObjectsError::Quota(e)
    }
}

impl From<CapError> for KernelObjectsError {
    fn from(e: CapError) -> Self {
        KernelObjectsError::Cap(e)
    }
}

impl From<MemoryError> for KernelObjectsError {
    fn from(e: MemoryError) -> Self {
        KernelObjectsError::Memory(e)
    }
}

impl From<TxnError> for KernelObjectsError {
    fn from(e: TxnError) -> Self {
        KernelObjectsError::Txn(e)
    }
}

// ---------------------------------------------------------------------------
// Intent
// ---------------------------------------------------------------------------

/// Lifecycle of a kernel intent (doc ch. 8: "clarifiable, abandonable, has
/// a deadline"). `Done`, `Abandoned` and `Expired` are terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntentState {
    Submitted,
    NeedsClarification,
    Active,
    Done,
    Abandoned,
    Expired,
}

/// A goal with constraints, a budget and success criteria — the "job" in
/// the doc's table. The kernel owns the lifecycle; the model may only
/// propose transitions, never force them.
#[derive(Debug, Clone)]
pub struct KernelIntent {
    pub id: u64,
    pub goal: String,
    pub constraints: Vec<String>,
    pub budget: Budget,
    pub success_criteria: Vec<String>,
    pub state: IntentState,
    /// Absolute deadline in ms, if any. Past it the intent expires instead
    /// of running.
    pub deadline_ms: Option<u64>,
    pub created_ms: u64,
}

impl KernelIntent {
    pub fn new(
        id: u64,
        goal: impl Into<String>,
        constraints: Vec<String>,
        budget: Budget,
        success_criteria: Vec<String>,
        deadline_ms: Option<u64>,
        created_ms: u64,
    ) -> Self {
        KernelIntent {
            id,
            goal: goal.into(),
            constraints,
            budget,
            success_criteria,
            state: IntentState::Submitted,
            deadline_ms,
            created_ms,
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self.state, IntentState::Done | IntentState::Abandoned | IntentState::Expired)
    }

    /// Past its deadline and not already terminal.
    pub fn is_expired(&self, now_ms: u64) -> bool {
        !self.is_terminal()
            && self.deadline_ms.map(|d| now_ms > d).unwrap_or(false)
    }

    /// Move a live intent to `Expired` when its deadline has passed.
    /// Returns true when the transition happened.
    pub fn check_deadline(&mut self, now_ms: u64) -> bool {
        if self.is_expired(now_ms) {
            self.state = IntentState::Expired;
            true
        } else {
            false
        }
    }

    /// The intent needs a question answered before it can run.
    pub fn request_clarification(&mut self) -> Result<(), KernelObjectsError> {
        if self.is_terminal() {
            return Err(KernelObjectsError::IntentTerminal { id: self.id, state: self.state });
        }
        self.state = IntentState::NeedsClarification;
        Ok(())
    }

    /// Start (or resume after clarification) a submitted intent.
    pub fn activate(&mut self) -> Result<(), KernelObjectsError> {
        if self.is_terminal() {
            return Err(KernelObjectsError::IntentTerminal { id: self.id, state: self.state });
        }
        self.state = IntentState::Active;
        Ok(())
    }

    /// Mark the intent done. Only an active intent can complete: a
    /// submitted one has not run, a clarified one is waiting on the user.
    pub fn mark_done(&mut self) -> Result<(), KernelObjectsError> {
        if self.is_terminal() {
            return Err(KernelObjectsError::IntentTerminal { id: self.id, state: self.state });
        }
        if self.state != IntentState::Active {
            return Err(KernelObjectsError::IntentNotActive { id: self.id, state: self.state });
        }
        self.state = IntentState::Done;
        Ok(())
    }

    /// Give up on the intent. Abandoning is always allowed while live.
    pub fn abandon(&mut self) -> Result<(), KernelObjectsError> {
        if self.is_terminal() {
            return Err(KernelObjectsError::IntentTerminal { id: self.id, state: self.state });
        }
        self.state = IntentState::Abandoned;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Agent
// ---------------------------------------------------------------------------

/// An execution body: its own identity, its own capability set, and one
/// agent group whose five quotas bound what it may spend (doc ch. 8).
/// The group is the cgroup analogue: exceeding any quota means the kernel
/// throttles the agent, it does not mean the request is retried for free.
/// Not `Clone`: the quota group and its slot credentials are unique
/// kernel bookkeeping — a clone would fork the counters while sharing
/// the identity the credentials are bound to.
#[derive(Debug)]
pub struct KernelAgent {
    pub id: String,
    pub group: String,
    pub group_state: AgentGroup,
    /// Capabilities currently held, each with the quota-slot credential
    /// that releasing it must present.
    held_caps: Vec<(u64, CapSlot)>,
}

impl KernelAgent {
    pub fn new(id: impl Into<String>, group: impl Into<String>, quotas: Quotas) -> Self {
        KernelAgent {
            id: id.into(),
            group: group.into(),
            group_state: AgentGroup::new(quotas),
            held_caps: Vec::new(),
        }
    }

    pub fn consume_tokens(&mut self, n: u64) -> Result<(), KernelObjectsError> {
        self.group_state.try_consume_tokens(n)?;
        Ok(())
    }

    pub fn consume_bytes(&mut self, n: u64) -> Result<(), KernelObjectsError> {
        self.group_state.try_consume_bytes(n)?;
        Ok(())
    }

    /// Whether another capability slot is free, without taking it.
    pub fn has_cap_slot(&self) -> bool {
        self.group_state.held_caps() < self.group_state.quotas().cap_slots
    }

    /// Take one capability slot for a newly issued token. The slot is
    /// released by [`KernelAgent::release_cap_slot`]; a revoked token that
    /// is never released keeps its slot occupied, by design — the holder
    /// must account for what it holds.
    pub fn acquire_cap_slot(&mut self, cap_id: u64) -> Result<(), KernelObjectsError> {
        let slot = self.group_state.try_acquire_cap()?;
        self.held_caps.push((cap_id, slot));
        Ok(())
    }

    pub fn release_cap_slot(&mut self, cap_id: u64) {
        if let Some(pos) = self.held_caps.iter().position(|(c, _)| *c == cap_id) {
            let (_, slot) = self.held_caps.remove(pos);
            let _ = self.group_state.release_cap(slot);
        }
    }

    /// Capability ids currently held (the slot credentials stay inside).
    pub fn held_cap_ids(&self) -> Vec<u64> {
        self.held_caps.iter().map(|(c, _)| *c).collect()
    }

    pub fn consume_side_effect(&mut self) -> Result<(), KernelObjectsError> {
        self.group_state.try_consume_side_effect()?;
        Ok(())
    }

    /// Charge one interruption of the user. This is the only quota that
    /// directly bounds how annoying the system may be (doc ch. 8, ch. 14):
    /// every `yield` costs one, and there is no free path around it.
    pub fn consume_attention(&mut self) -> Result<(), KernelObjectsError> {
        self.group_state.try_consume_attention()?;
        Ok(())
    }

    /// One-line usage report, for the metrics dashboard (ch. 22) and for
    /// telling an agent why it is being throttled.
    pub fn usage_report(&self) -> String {
        let g = &self.group_state;
        format!(
            "agent {} (group {}): tokens {}/{} bytes {}/{} caps {}/{} side-effects {}/{} attention {}/{}",
            self.id,
            self.group,
            g.used_tokens(),
            g.quotas().token_budget,
            g.used_bytes(),
            g.quotas().bytes_budget,
            g.held_caps(),
            g.quotas().cap_slots,
            g.used_side_effects(),
            g.quotas().side_effect_budget,
            g.used_attention(),
            g.quotas().attention_budget,
        )
    }
}

// ---------------------------------------------------------------------------
// Context handle
// ---------------------------------------------------------------------------

/// A trust-labelled view of context (doc ch. 8: "revocable, tainted,
/// reference counted"). The view is only readable while it is usable:
/// not revoked and still referenced.
#[derive(Debug, Clone)]
pub struct KernelContextHandle {
    pub id: u64,
    pub intent_id: u64,
    pub data: Tainted<String>,
    /// Cached from `data.label` so callers do not need to unwrap the
    /// taint to see the trust level.
    pub trust: TrustLabel,
    pub refcount: u32,
    pub revoked: bool,
}

impl KernelContextHandle {
    pub fn new(id: u64, intent_id: u64, data: Tainted<String>) -> Self {
        let trust = data.label();
        KernelContextHandle { id, intent_id, data, trust, refcount: 1, revoked: false }
    }

    pub fn is_usable(&self) -> bool {
        !self.revoked && self.refcount > 0
    }

    /// Take another reference to the view.
    pub fn acquire(&mut self) -> Result<(), KernelObjectsError> {
        if self.revoked {
            return Err(KernelObjectsError::ContextRevoked { id: self.id });
        }
        self.refcount += 1;
        Ok(())
    }

    /// Drop one reference. The last release closes the view: a context
    /// nobody holds cannot leak into a later task.
    pub fn release(&mut self) {
        self.refcount = self.refcount.saturating_sub(1);
        if self.refcount == 0 {
            self.revoked = true;
        }
    }

    /// Revoke explicitly, whatever the refcount. Revocation is permanent.
    pub fn revoke(&mut self) {
        self.revoked = true;
    }

    /// Read the view. Refuses revoked or fully released handles — a stale
    /// handle must never silently yield its (possibly untrusted) content.
    pub fn read(&self) -> Result<&Tainted<String>, KernelObjectsError> {
        if !self.is_usable() {
            return Err(KernelObjectsError::ContextRevoked { id: self.id });
        }
        Ok(&self.data)
    }
}

// ---------------------------------------------------------------------------
// Effect
// ---------------------------------------------------------------------------

/// Everything needed to book one effect, as a single value — so the
/// booking call stays readable and under clippy's argument limit.
#[derive(Debug, Clone)]
pub struct EffectSpec {
    pub idempotency_key: String,
    pub kind: Effect,
    pub tool: String,
    pub resource: String,
    pub args: Value,
    pub tier: Compensability,
    pub compensation: Option<String>,
}

impl EffectSpec {
    pub fn new(
        idempotency_key: impl Into<String>,
        kind: Effect,
        tool: impl Into<String>,
        resource: impl Into<String>,
        args: Value,
        tier: Compensability,
        compensation: Option<String>,
    ) -> Self {
        EffectSpec {
            idempotency_key: idempotency_key.into(),
            kind,
            tool: tool.into(),
            resource: resource.into(),
            args,
            tier,
            compensation,
        }
    }
}

/// Lifecycle of one recorded effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectState {
    /// Booked but not yet dispatched.
    Pending,
    Applied,
    /// Compensation ran: the world was put back.
    Compensated,
}

/// One change to the outside world (doc ch. 8): transactional, with an
/// idempotency key, a compensation, and a replay path. The record is what
/// makes the change undoable and replays safe — the same key twice returns
/// the first result instead of changing the world twice.
#[derive(Debug, Clone)]
pub struct KernelEffect {
    pub id: u64,
    pub idempotency_key: String,
    pub kind: Effect,
    pub tool: String,
    pub resource: String,
    pub args: Value,
    pub tier: Compensability,
    /// What undoes this effect, in words (e.g. "re-open gripper"). The
    /// kernel records the compensation at booking time; a missing
    /// compensation on a reversible tier is a caller bug, not a kernel
    /// default.
    pub compensation: Option<String>,
    pub state: EffectState,
    pub txn: Option<u64>,
    pub applied_ms: Option<u64>,
    pub result: Option<Value>,
}

impl KernelEffect {
    pub fn new(id: u64, spec: EffectSpec) -> Self {
        KernelEffect {
            id,
            idempotency_key: spec.idempotency_key,
            kind: spec.kind,
            tool: spec.tool,
            resource: spec.resource,
            args: spec.args,
            tier: spec.tier,
            compensation: spec.compensation,
            state: EffectState::Pending,
            txn: None,
            applied_ms: None,
            result: None,
        }
    }

    /// The step this effect corresponds to, for the compensation check in
    /// [`crate::transactions::compensation_status`].
    fn as_applied_step(&self) -> Option<AppliedStep> {
        Some(AppliedStep {
            tool: self.tool.clone(),
            resource: self.resource.clone(),
            args: self.args.clone(),
            result: self.result.clone().unwrap_or(Value::Null),
            tier: self.tier,
            applied_ms: self.applied_ms?,
            idempotency_key: self.idempotency_key.clone(),
            cap_id: 0,
        })
    }

    /// Whether compensation is still possible *now* (tier + window).
    pub fn compensation_status(&self, now_ms: u64) -> CompStatus {
        match self.as_applied_step() {
            Some(step) => compensation_status(&step, now_ms),
            None => CompStatus::Never,
        }
    }
}

/// What a recall returns: either usable results, or an escalation.
/// There is deliberately no third outcome that means "proceed on a guess".
#[derive(Debug, Clone)]
pub enum RecallOutcome {
    /// Confidence is high enough to use the recalled context as-is.
    Use(Recall),
    /// Confidence is below the threshold: the correct behavior is to
    /// escalate to a `yield` and ask the human, not to press on (ch. 8).
    EscalateToYield { confidence: f64, query: String },
}

/// What applying an effect returns: a fresh application, or the replayed
/// result of an earlier application under the same idempotency key.
#[derive(Debug, Clone, PartialEq)]
pub enum EffectOutcome {
    Applied { effect_id: u64, result: Value },
    /// No dispatch happened: the key was already applied, so the stored
    /// result is returned and no quota is charged.
    Replayed { effect_id: u64, result: Value },
}

// ---------------------------------------------------------------------------
// Registry: the syscall surface over the five objects
// ---------------------------------------------------------------------------

/// The kernel-object registry: owns the five object tables plus the
/// capability authority, the transaction manager, the memory store and the
/// decision trace, and enforces the chapter-8 rules between them.
///
/// The registry books effects; it does not dispatch tools. The dispatch
/// path stays `Kernel::act`, which re-checks the capability, the e-stop
/// latch and the speculation barrier before anything reaches the world.
pub struct KernelObjects {
    clock: Rc<dyn Clock>,
    authority: CapabilityAuthority,
    txns: TxnManager,
    memory: Memory,
    trace: DecisionTrace,
    intents: HashMap<u64, KernelIntent>,
    agents: HashMap<String, KernelAgent>,
    contexts: HashMap<u64, KernelContextHandle>,
    effects: HashMap<u64, KernelEffect>,
    next_id: u64,
}

impl KernelObjects {
    pub fn new(secret: impl Into<Vec<u8>>, clock: Rc<dyn Clock>) -> Self {
        KernelObjects {
            authority: CapabilityAuthority::new(secret, Rc::clone(&clock)),
            txns: TxnManager::new(),
            memory: Memory::new(Rc::clone(&clock), MEMORY_HALF_LIFE_MS),
            trace: DecisionTrace::new(),
            clock,
            intents: HashMap::new(),
            agents: HashMap::new(),
            contexts: HashMap::new(),
            effects: HashMap::new(),
            next_id: 1,
        }
    }

    fn next(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Record a kernel-side decision into the trace (ch. 15 replay). The
    /// kernel never calls a model, so these points carry a fixed
    /// `kernel/1` model tag — the tag names the recorder, not a judgement.
    fn record_trace(&mut self, agent: &str, kind: DecisionKind, summary: String) {
        let now = self.clock.now_ms();
        self.trace.record(
            now,
            agent,
            kind,
            0,
            summary,
            "",
            ModelParams::new("kernel/1", 0.0, 1.0),
            "",
            None,
            None,
            vec![],
        );
    }

    pub fn trace(&self) -> &DecisionTrace {
        &self.trace
    }

    pub fn txns(&mut self) -> &mut TxnManager {
        &mut self.txns
    }

    pub fn memory_len(&self) -> usize {
        self.memory.len()
    }

    // -- intent_submit -----------------------------------------------------

    /// `intent_submit(goal, constraints, budget) -> task` (ch. 8). Creates
    /// a task with a goal, a budget and success criteria; the intent starts
    /// `Submitted` and must be activated before it can run.
    pub fn submit_intent(
        &mut self,
        goal: impl Into<String>,
        constraints: Vec<String>,
        budget: Budget,
        success_criteria: Vec<String>,
        deadline_ms: Option<u64>,
    ) -> u64 {
        let id = self.next();
        let now = self.clock.now_ms();
        let goal_text: String = goal.into();
        self.intents.insert(
            id,
            KernelIntent::new(id, goal_text.clone(), constraints, budget, success_criteria, deadline_ms, now),
        );
        self.record_trace("kernel", DecisionKind::Plan, format!("intent {id} submitted: {goal_text}"));
        id
    }

    pub fn intent(&self, id: u64) -> Option<&KernelIntent> {
        self.intents.get(&id)
    }

    pub fn intent_mut(&mut self, id: u64) -> Option<&mut KernelIntent> {
        self.intents.get_mut(&id)
    }

    /// Expire every live intent whose deadline has passed. Returns the ids
    /// that flipped to `Expired`.
    pub fn sweep_deadlines(&mut self) -> Vec<u64> {
        let now = self.clock.now_ms();
        let mut expired = Vec::new();
        for intent in self.intents.values_mut() {
            if intent.check_deadline(now) {
                expired.push(intent.id);
            }
        }
        expired
    }

    // -- agents ------------------------------------------------------------

    pub fn register_agent(
        &mut self,
        id: impl Into<String>,
        group: impl Into<String>,
        quotas: Quotas,
    ) -> String {
        let agent = KernelAgent::new(id, group, quotas);
        let key = agent.id.clone();
        self.agents.insert(key.clone(), agent);
        key
    }

    pub fn agent(&self, id: &str) -> Option<&KernelAgent> {
        self.agents.get(id)
    }

    pub fn agent_mut(&mut self, id: &str) -> Option<&mut KernelAgent> {
        self.agents.get_mut(id)
    }

    // -- ctx_attach ----------------------------------------------------------

    /// `ctx_attach(task, handle, trust)` (ch. 8). Maps a trust-labelled
    /// context view into a live intent. Refuses terminal intents: context
    /// for a dead task has nowhere to go.
    pub fn attach_context(
        &mut self,
        intent_id: u64,
        data: Tainted<String>,
    ) -> Result<u64, KernelObjectsError> {
        let intent = self.intents.get(&intent_id).ok_or(KernelObjectsError::UnknownIntent { id: intent_id })?;
        if intent.is_terminal() {
            return Err(KernelObjectsError::IntentTerminal { id: intent_id, state: intent.state });
        }
        let id = self.next();
        self.contexts.insert(id, KernelContextHandle::new(id, intent_id, data));
        Ok(id)
    }

    pub fn context(&self, id: u64) -> Option<&KernelContextHandle> {
        self.contexts.get(&id)
    }

    pub fn context_mut(&mut self, id: u64) -> Option<&mut KernelContextHandle> {
        self.contexts.get_mut(&id)
    }

    /// Read a context view through its handle. Revoked or fully released
    /// handles are refused, never silently served.
    pub fn read_context(&self, id: u64) -> Result<&Tainted<String>, KernelObjectsError> {
        let handle = self.contexts.get(&id).ok_or(KernelObjectsError::UnknownContext { id })?;
        handle.read()
    }

    // -- cap_request ---------------------------------------------------------

    /// `cap_request(tool, scope, ttl) -> cap` (ch. 8). Issues an
    /// HMAC-signed token (unforgeable) and charges the agent one capability
    /// slot; the slot limit is enforced before anything is issued.
    pub fn request_cap(
        &mut self,
        agent_id: &str,
        scope: Scope,
        ttl_ms: u64,
    ) -> Result<Capability, KernelObjectsError> {
        // Check the slot *before* issuing, and take it only once the token
        // exists: a refused request must not mint a valid token that no
        // agent holds, and a failed issue must not consume a slot.
        let has_slot = self
            .agents
            .get(agent_id)
            .ok_or_else(|| KernelObjectsError::UnknownAgent { id: agent_id.to_string() })?
            .has_cap_slot();
        if !has_slot {
            return Err(KernelObjectsError::Quota(QuotaError::CapSlots));
        }
        let cap = self.authority.issue(agent_id, scope, ttl_ms);
        let agent = self.agents.get_mut(agent_id).expect("agent checked above");
        agent.acquire_cap_slot(cap.id())?;
        Ok(cap)
    }

    /// Delegate by attenuation: the new token is strictly narrower than its
    /// parent (subset scope, lifetime within the parent's) and is held by
    /// the delegatee, whose capability slot is charged. Widening is
    /// refused by the authority, by construction of the API.
    pub fn delegate_cap(
        &mut self,
        delegatee_id: &str,
        parent: &Capability,
        narrower: Scope,
        ttl_ms: u64,
    ) -> Result<Capability, KernelObjectsError> {
        if !self.agents.contains_key(delegatee_id) {
            return Err(KernelObjectsError::UnknownAgent { id: delegatee_id.to_string() });
        }
        // Check the delegatee's slot before deriving, for the same reason
        // as in `request_cap`: a refused delegation must not mint a token,
        // and a failed derivation must not consume a slot.
        let has_slot = self
            .agents
            .get(delegatee_id)
            .expect("agent checked above")
            .has_cap_slot();
        if !has_slot {
            return Err(KernelObjectsError::Quota(QuotaError::CapSlots));
        }
        let cap = self.authority.attenuate(parent, delegatee_id, narrower, ttl_ms)?;
        let agent = self.agents.get_mut(delegatee_id).expect("agent checked above");
        agent.acquire_cap_slot(cap.id())?;
        Ok(cap)
    }

    /// Verify a token end-to-end (issued here, signature intact, not
    /// expired, not revoked, not denied, uses remaining) and record one
    /// use. An expired or attenuated-beyond-use token is refused here, so
    /// it can never reach `act`.
    pub fn use_cap(&mut self, cap: &Capability) -> Result<CapClaims, KernelObjectsError> {
        Ok(self.authority.verify_and_consume(cap)?)
    }

    pub fn verify_cap(&self, cap: &Capability) -> Result<(), KernelObjectsError> {
        Ok(self.authority.verify(cap)?)
    }

    /// Revoke a token. Revocation is permanent and covers the whole
    /// delegation subtree (the authority's rule, ch. 20 negative
    /// capabilities are monotonic).
    pub fn revoke_cap(&mut self, cap_id: u64) {
        self.authority.revoke(cap_id);
    }

    /// Remaining uses of a token (u32::MAX when unbounded).
    pub fn cap_uses_left(&self, cap: &Capability) -> u32 {
        cap.claims.max_uses.saturating_sub(self.authority.uses_of(cap.id()))
    }

    // -- act / effect booking -------------------------------------------------

    /// `act(cap, args) -> txn` (ch. 8), as far as the object layer goes:
    /// book one world change. A repeated idempotency key *for the same
    /// step* (agent/tool/resource/args fingerprint, ch. 15) replays the
    /// first result instead of dispatching again, and charges no quota;
    /// the same key naming a different step conflicts, and a key whose
    /// effect was undone is burned. A fresh side effect charges the
    /// agent's side-effect quota before it is booked. The actual tool
    /// dispatch stays in `Kernel::act`.
    pub fn apply_effect(
        &mut self,
        agent_id: &str,
        spec: EffectSpec,
    ) -> Result<EffectOutcome, KernelObjectsError> {
        let key: String = spec.idempotency_key.clone();
        let fingerprint =
            idempotency_fingerprint(agent_id, &spec.tool, &spec.resource, &spec.args);
        match self.txns.check_idempotent(&key, &fingerprint)? {
            IdemCheck::Fresh => {}
            IdemCheck::Replay(result) | IdemCheck::Pending(result) => {
                let effect_id = self
                    .effects
                    .values()
                    .find(|e| e.idempotency_key == key)
                    .map(|e| e.id)
                    .unwrap_or(0);
                return Ok(EffectOutcome::Replayed { effect_id, result });
            }
        }
        if !self.agents.contains_key(agent_id) {
            return Err(KernelObjectsError::UnknownAgent { id: agent_id.to_string() });
        }
        let tool_name: String = spec.tool.clone();
        let resource_name: String = spec.resource.clone();
        if spec.kind.is_side_effect() {
            let agent = self.agents.get_mut(agent_id).expect("agent checked above");
            agent.consume_side_effect()?;
        }
        let now = self.clock.now_ms();
        let txn = self.txns.begin(agent_id, vec![], now);
        let result = Value::Text(format!("{tool_name} applied to {resource_name}"));
        self.txns.record_step(
            txn,
            AppliedStep {
                tool: tool_name.clone(),
                resource: resource_name.clone(),
                args: spec.args.clone(),
                result: result.clone(),
                tier: spec.tier,
                applied_ms: now,
                idempotency_key: key.clone(),
                cap_id: 0,
            },
        ).expect("transaction just begun");
        let id = self.next();
        let mut effect = KernelEffect::new(id, spec);
        effect.state = EffectState::Applied;
        effect.txn = Some(txn);
        effect.applied_ms = Some(now);
        effect.result = Some(result.clone());
        self.effects.insert(id, effect);
        self.record_trace(agent_id, DecisionKind::ToolCall, format!("effect {id} applied: {tool_name}"));
        Ok(EffectOutcome::Applied { effect_id: id, result })
    }

    pub fn effect(&self, id: u64) -> Option<&KernelEffect> {
        self.effects.get(&id)
    }

    /// `undo(txn_id)` (ch. 8, first-class): run the recorded compensation
    /// for an applied effect. Irreversible effects — and reversible ones
    /// whose compensation window has closed — are refused, not faked.
    pub fn undo_effect(&mut self, id: u64) -> Result<(), KernelObjectsError> {
        let now = self.clock.now_ms();
        let effect = self.effects.get(&id).ok_or(KernelObjectsError::UnknownEffect { id })?;
        if effect.state != EffectState::Applied {
            return Err(KernelObjectsError::EffectNotApplied { id, state: effect.state });
        }
        match effect.compensation_status(now) {
            CompStatus::Yes => {
                let effect = self.effects.get_mut(&id).expect("effect checked above");
                effect.state = EffectState::Compensated;
                // The receipt no longer describes the world: burn the
                // key so a retry cannot replay a compensated effect.
                let key = effect.idempotency_key.clone();
                self.txns.mark_idempotent_rolled_back(&key);
                self.record_trace("kernel", DecisionKind::Abort, format!("effect {id} undone (compensation ran)"));
                Ok(())
            }
            CompStatus::WindowExpired | CompStatus::Never => {
                Err(KernelObjectsError::IrreversibleEffect { id })
            }
        }
    }

    // -- mem_assert / mem_recall ----------------------------------------------

    /// `mem_assert(fact, provenance, ttl)` (ch. 8): the write is a
    /// controlled syscall, not a free-form scribble. No provenance, no
    /// store — the memory layer rejects it and nothing is recorded.
    pub fn mem_assert(
        &mut self,
        agent: &str,
        key: &str,
        fact: &str,
        category: FactCategory,
        provenance: Option<Provenance>,
        ttl_ms: Option<u64>,
    ) -> Result<u64, KernelObjectsError> {
        let id = self.memory.assert_fact(key, fact, category, provenance, ttl_ms)?;
        self.record_trace(agent, DecisionKind::Recall, format!("memory {id} asserted: {fact}"));
        Ok(id)
    }

    /// `mem_recall(query, scope) -> items + conf` (ch. 8). The recall is
    /// probabilistic, so the result carries its confidence — and when the
    /// confidence is below the threshold the outcome is an escalation to
    /// `yield`, never a confident-sounding guess.
    pub fn mem_recall(&mut self, agent: &str, query: &str, min_relevance: f64) -> RecallOutcome {
        let recall = self.memory.recall(query, min_relevance, false);
        let confidence = recall.confidence;
        self.record_trace(
            agent,
            DecisionKind::Recall,
            format!("recall '{query}': {} items, confidence {confidence:.2}", recall.items.len()),
        );
        if recall.needs_yield {
            RecallOutcome::EscalateToYield { confidence, query: query.to_string() }
        } else {
            RecallOutcome::Use(recall)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::Scope;
    use crate::intent::Budget;
    use crate::memory::{FactCategory, Provenance, SourceKind};
    use crate::{ManualClock, Value};
    use std::rc::Rc;

    fn objects() -> (KernelObjects, Rc<ManualClock>) {
        let clock = Rc::new(ManualClock::new(1_000_000));
        let ko = KernelObjects::new(b"test-secret".to_vec(), Rc::clone(&clock) as Rc<dyn Clock>);
        (ko, clock)
    }

    fn tiny_quotas() -> Quotas {
        Quotas { token_budget: 10, bytes_budget: 100, cap_slots: 1, side_effect_budget: 1, attention_budget: 1 }
    }

    fn submit(ko: &mut KernelObjects) -> u64 {
        ko.submit_intent(
            "book a flight",
            vec!["no red-eyes".to_string()],
            Budget::new(8, 1, 2),
            vec!["ticket issued".to_string()],
            None,
        )
    }

    #[test]
    fn intent_lifecycle_clarify_activate_done() {
        let (mut ko, _) = objects();
        let id = submit(&mut ko);
        assert_eq!(ko.intent(id).unwrap().state, IntentState::Submitted);
        ko.intent_mut(id).unwrap().request_clarification().unwrap();
        assert_eq!(ko.intent(id).unwrap().state, IntentState::NeedsClarification);
        ko.intent_mut(id).unwrap().activate().unwrap();
        ko.intent_mut(id).unwrap().mark_done().unwrap();
        assert_eq!(ko.intent(id).unwrap().state, IntentState::Done);
        assert!(ko.intent(id).unwrap().is_terminal());
    }

    #[test]
    fn intent_abandon_and_deadline_expiry() {
        let (mut ko, clock) = objects();
        let id = submit(&mut ko);
        ko.intent_mut(id).unwrap().abandon().unwrap();
        assert_eq!(ko.intent(id).unwrap().state, IntentState::Abandoned);
        // A terminal intent can no longer move.
        assert!(ko.intent_mut(id).unwrap().activate().is_err());
        assert!(ko.intent_mut(id).unwrap().mark_done().is_err());

        let expiring = ko.submit_intent(
            "limited offer",
            vec![],
            Budget::default(),
            vec![],
            Some(1_000_500),
        );
        assert!(!ko.intent(expiring).unwrap().is_expired(1_000_000));
        clock.advance(501);
        assert_eq!(ko.sweep_deadlines(), vec![expiring]);
        assert_eq!(ko.intent(expiring).unwrap().state, IntentState::Expired);
    }

    #[test]
    fn intent_must_be_active_to_complete() {
        let (mut ko, _) = objects();
        let id = submit(&mut ko);
        let err = ko.intent_mut(id).unwrap().mark_done().unwrap_err();
        assert_eq!(err, KernelObjectsError::IntentNotActive { id, state: IntentState::Submitted });
    }

    fn scope(tool: &str) -> Scope {
        Scope::new(tool, &["doc-1"], &[Effect::Read])
    }

    #[test]
    fn expired_capability_is_refused() {
        let (mut ko, clock) = objects();
        ko.register_agent("a1", "g1", Quotas::generous());
        let cap = ko.request_cap("a1", scope("read-file"), 1_000).unwrap();
        assert!(ko.verify_cap(&cap).is_ok());
        clock.advance(1_001);
        let err = ko.verify_cap(&cap).unwrap_err();
        assert!(matches!(err, KernelObjectsError::Cap(CapError::Expired { .. })));
        // A use is refused the same way: an expired token never reaches act.
        assert!(ko.use_cap(&cap).is_err());
    }

    #[test]
    fn attenuated_capability_is_strictly_narrower_and_delegable() {
        let (mut ko, _) = objects();
        ko.register_agent("a1", "g1", Quotas::generous());
        ko.register_agent("a2", "g1", Quotas::generous());
        let parent = ko
            .request_cap("a1", Scope::new("file", &["doc-1", "doc-2"], &[Effect::Read, Effect::Write]), 10_000)
            .unwrap();
        let narrower = Scope::new("file", &["doc-1"], &[Effect::Read]);
        let child = ko.delegate_cap("a2", &parent, narrower.clone(), 5_000).unwrap();
        assert_eq!(child.holder(), "a2");
        assert_eq!(child.claims.parent, Some(parent.id()));
        assert!(child.scope().is_subset_of(parent.scope()));
        assert!(child.claims.expires_ms < parent.claims.expires_ms);
        assert!(ko.verify_cap(&child).is_ok());

        // Widening is refused: delegation is attenuation, never escalation.
        let wider = Scope::new("file", &["doc-1", "doc-2", "doc-3"], &[Effect::Read]);
        let err = ko.delegate_cap("a2", &parent, wider, 5_000).unwrap_err();
        assert_eq!(err, KernelObjectsError::Cap(CapError::NotSubset));
        // A lifetime beyond the parent's is refused too.
        let err = ko.delegate_cap("a2", &parent, narrower, 20_000).unwrap_err();
        assert_eq!(err, KernelObjectsError::Cap(CapError::ExpiryExceedsParent));
    }

    #[test]
    fn revoked_capability_is_refused() {
        let (mut ko, _) = objects();
        ko.register_agent("a1", "g1", Quotas::generous());
        let cap = ko.request_cap("a1", scope("read-file"), 60_000).unwrap();
        ko.revoke_cap(cap.id());
        let err = ko.verify_cap(&cap).unwrap_err();
        assert!(matches!(err, KernelObjectsError::Cap(CapError::Revoked { .. })));
    }

    #[test]
    fn capability_uses_are_counted() {
        let (mut ko, _) = objects();
        ko.register_agent("a1", "g1", Quotas::generous());
        let cap = ko.request_cap("a1", scope("read-file"), 60_000).unwrap();
        assert_eq!(ko.cap_uses_left(&cap), u32::MAX);
        ko.use_cap(&cap).unwrap();
        assert_eq!(ko.cap_uses_left(&cap), u32::MAX - 1);
    }

    #[test]
    fn mem_assert_requires_provenance() {
        let (mut ko, _) = objects();
        let before = ko.memory_len();
        let err = ko
            .mem_assert("a1", "pref", "user likes tea", FactCategory::Preference, None, None)
            .unwrap_err();
        assert_eq!(err, KernelObjectsError::Memory(MemoryError::MissingProvenance));
        assert_eq!(ko.memory_len(), before);

        let prov = Provenance::new(SourceKind::UserDirect, "user", 1_000_000, 1.0);
        let id = ko
            .mem_assert("a1", "pref", "user likes tea", FactCategory::Preference, Some(prov), None)
            .unwrap();
        assert_eq!(ko.memory_len(), before + 1);
        assert!(id > 0);
    }

    #[test]
    fn mem_recall_low_confidence_escalates_to_yield() {
        let (mut ko, _) = objects();
        // Nothing stored: confidence 0, so the outcome is an escalation,
        // not a confident-sounding guess.
        match ko.mem_recall("a1", "tea preference", 0.1) {
            RecallOutcome::EscalateToYield { confidence, query } => {
                assert_eq!(confidence, 0.0);
                assert_eq!(query, "tea preference");
            }
            RecallOutcome::Use(_) => panic!("low-confidence recall must escalate, not proceed"),
        }

        let prov = Provenance::new(SourceKind::UserDirect, "user", 1_000_000, 1.0);
        ko.mem_assert("a1", "pref", "user likes tea", FactCategory::Preference, Some(prov), None)
            .unwrap();
        match ko.mem_recall("a1", "tea", 0.1) {
            RecallOutcome::Use(recall) => {
                assert_eq!(recall.items.len(), 1);
                assert!(recall.confidence >= 0.5);
                assert!(!recall.needs_yield);
            }
            RecallOutcome::EscalateToYield { .. } => panic!("high-confidence recall must be usable"),
        }
    }

    #[test]
    fn five_quotas_each_enforced() {
        let (mut ko, _) = objects();
        ko.register_agent("a1", "g1", tiny_quotas());

        // Tokens.
        let agent = ko.agent_mut("a1").unwrap();
        agent.consume_tokens(10).unwrap();
        assert_eq!(agent.consume_tokens(1).unwrap_err(), KernelObjectsError::Quota(QuotaError::Tokens));

        // Bytes moved.
        let agent = ko.agent_mut("a1").unwrap();
        agent.consume_bytes(100).unwrap();
        assert_eq!(agent.consume_bytes(1).unwrap_err(), KernelObjectsError::Quota(QuotaError::Bytes));

        // Capability slots: one slot, one token held.
        let cap = ko.request_cap("a1", scope("read-file"), 60_000).unwrap();
        let err = ko.request_cap("a1", scope("read-file"), 60_000).unwrap_err();
        assert_eq!(err, KernelObjectsError::Quota(QuotaError::CapSlots));
        // Releasing the slot frees it again.
        ko.agent_mut("a1").unwrap().release_cap_slot(cap.id());
        assert!(ko.request_cap("a1", scope("read-file"), 60_000).is_ok());

        // Side effects: one per the tiny budget.
        let first = ko
            .apply_effect(
                "a1",
                EffectSpec::new(
                    "idem-1",
                    Effect::Write,
                    "write-file",
                    "doc-1",
                    Value::text("hello"),
                    Compensability::Full,
                    Some("delete doc-1".to_string()),
                ),
            )
            .unwrap();
        assert!(matches!(first, EffectOutcome::Applied { .. }));
        let err = ko
            .apply_effect(
                "a1",
                EffectSpec::new(
                    "idem-2",
                    Effect::Write,
                    "write-file",
                    "doc-1",
                    Value::text("again"),
                    Compensability::Full,
                    Some("delete doc-1".to_string()),
                ),
            )
            .unwrap_err();
        assert_eq!(err, KernelObjectsError::Quota(QuotaError::SideEffects));

        // Attention: the only quota that bounds how annoying the system
        // may be — one interruption, then throttled.
        let agent = ko.agent_mut("a1").unwrap();
        agent.consume_attention().unwrap();
        assert_eq!(
            agent.consume_attention().unwrap_err(),
            KernelObjectsError::Quota(QuotaError::Attention)
        );
    }

    #[test]
    fn effect_replay_returns_first_result_without_recharge() {
        let (mut ko, _) = objects();
        ko.register_agent("a1", "g1", tiny_quotas());
        let first = ko
            .apply_effect(
                "a1",
                EffectSpec::new(
                    "idem-mail-1",
                    Effect::Write,
                    "send-mail",
                    "inbox",
                    Value::text("hi"),
                    Compensability::Full,
                    Some("retract mail".to_string()),
                ),
            )
            .unwrap();
        let (id, result) = match first {
            EffectOutcome::Applied { effect_id, result } => (effect_id, result),
            EffectOutcome::Replayed { .. } => panic!("first apply must not replay"),
        };
        // Same key, same step again: replayed, same result, no extra
        // side-effect charge — the tiny budget (1) would otherwise
        // refuse it.
        let second = ko
            .apply_effect(
                "a1",
                EffectSpec::new(
                    "idem-mail-1",
                    Effect::Write,
                    "send-mail",
                    "inbox",
                    Value::text("hi"),
                    Compensability::Full,
                    Some("retract mail".to_string()),
                ),
            )
            .unwrap();
        assert_eq!(second, EffectOutcome::Replayed { effect_id: id, result });
        assert_eq!(ko.agent("a1").unwrap().group_state.used_side_effects(), 1);
        // Same key, *different* step: conflict, never a replay of the
        // first result for an effect that did not run (ch. 15).
        let conflict = ko.apply_effect(
            "a1",
            EffectSpec::new(
                "idem-mail-1",
                Effect::Write,
                "send-mail",
                "inbox",
                Value::text("hi again"),
                Compensability::Full,
                Some("retract mail".to_string()),
            ),
        );
        assert!(matches!(
            conflict,
            Err(KernelObjectsError::Txn(TxnError::IdempotencyConflict { .. }))
        ));
    }

    #[test]
    fn undo_compensation_rollback() {
        let (mut ko, clock) = objects();
        ko.register_agent("a1", "g1", Quotas::generous());

        // Fully compensable: undo succeeds and the state flips.
        let EffectOutcome::Applied { effect_id: full, .. } = ko
            .apply_effect(
                "a1",
                EffectSpec::new(
                    "idem-full",
                    Effect::Write,
                    "write-file",
                    "doc-1",
                    Value::text("v1"),
                    Compensability::Full,
                    Some("restore v0".to_string()),
                ),
            )
            .unwrap()
        else {
            panic!("expected Applied");
        };
        assert!(ko.undo_effect(full).is_ok());
        assert_eq!(ko.effect(full).unwrap().state, EffectState::Compensated);
        // Undoing twice is refused: there is nothing left to undo.
        assert!(matches!(
            ko.undo_effect(full).unwrap_err(),
            KernelObjectsError::EffectNotApplied { .. }
        ));

        // Irreversible: undo is refused, not faked.
        let EffectOutcome::Applied { effect_id: irrev, .. } = ko
            .apply_effect(
                "a1",
                EffectSpec::new(
                    "idem-irrev",
                    Effect::Transfer,
                    "pay",
                    "acct-1",
                    Value::Int(100),
                    Compensability::Irreversible,
                    None,
                ),
            )
            .unwrap()
        else {
            panic!("expected Applied");
        };
        assert_eq!(
            ko.undo_effect(irrev).unwrap_err(),
            KernelObjectsError::IrreversibleEffect { id: irrev }
        );

        // Partially compensable inside its window: undo works; past the
        // window it is refused.
        let EffectOutcome::Applied { effect_id: partial, .. } = ko
            .apply_effect(
                "a1",
                EffectSpec::new(
                    "idem-partial",
                    Effect::Write,
                    "grip",
                    "gripper",
                    Value::text("close"),
                    Compensability::Partial { window_ms: 5_000 },
                    Some("open gripper".to_string()),
                ),
            )
            .unwrap()
        else {
            panic!("expected Applied");
        };
        clock.advance(6_000);
        assert_eq!(
            ko.undo_effect(partial).unwrap_err(),
            KernelObjectsError::IrreversibleEffect { id: partial }
        );
    }

    #[test]
    fn context_handle_refcount_revoke_and_trust() {
        let (mut ko, _) = objects();
        let intent = submit(&mut ko);
        let handle = ko
            .attach_context(intent, Tainted::untrusted("fetched snippet".to_string()))
            .unwrap();
        assert_eq!(ko.context(handle).unwrap().trust, TrustLabel::Untrusted);
        assert!(ko.read_context(handle).is_ok());

        // Two holders, then both release: the last release closes the view.
        ko.context_mut(handle).unwrap().acquire().unwrap();
        assert_eq!(ko.context(handle).unwrap().refcount, 2);
        ko.context_mut(handle).unwrap().release();
        assert!(ko.read_context(handle).is_ok());
        ko.context_mut(handle).unwrap().release();
        assert!(ko.context(handle).unwrap().revoked);
        assert!(matches!(
            ko.read_context(handle).unwrap_err(),
            KernelObjectsError::ContextRevoked { .. }
        ));

        // Explicit revocation is permanent, whatever the refcount.
        let handle2 = ko.attach_context(intent, Tainted::user("user note".to_string())).unwrap();
        assert_eq!(ko.context(handle2).unwrap().trust, TrustLabel::User);
        ko.context_mut(handle2).unwrap().revoke();
        assert!(ko.context_mut(handle2).unwrap().acquire().is_err());
        assert!(ko.read_context(handle2).is_err());
    }

    #[test]
    fn context_attach_refuses_terminal_intent() {
        let (mut ko, _) = objects();
        let intent = submit(&mut ko);
        ko.intent_mut(intent).unwrap().abandon().unwrap();
        let err = ko
            .attach_context(intent, Tainted::user("late context".to_string()))
            .unwrap_err();
        assert!(matches!(err, KernelObjectsError::IntentTerminal { .. }));
    }

    #[test]
    fn trace_records_memory_ops_and_verifies() {
        let (mut ko, _) = objects();
        let before = ko.trace().len();
        let prov = Provenance::new(SourceKind::UserDirect, "user", 1_000_000, 1.0);
        ko.mem_assert("a1", "pref", "user likes tea", FactCategory::Preference, Some(prov), None)
            .unwrap();
        ko.mem_recall("a1", "tea", 0.1);
        assert!(ko.trace().len() > before);
        assert!(ko.trace().verify_chain());
    }
}
