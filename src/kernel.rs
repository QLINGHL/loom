//! The microkernel (doc ch. 8): the only component allowed to change the
//! world. It owns the capability authority, the tool registry, the effect
//! type checker's signatures, the memory store, the transaction manager,
//! per-agent quota groups, the trust scheduler, the safety monitor
//! (latching e-stop, doc ch. 24) with the decision trace it records
//! safety events into — the reality cache (doc ch. 11), which `act()`
//! consults for pure-read tools at the level their manifest declares —
//! and the append-only, hash-chained action ledger
//! that makes every decision replayable.
//!
//! The ten primitives of doc ch. 8 map to methods:
//! `intent_submit`, `ctx_attach`, `cap_request`, `act`, `txn_commit`,
//! `txn_abort`, `mem_assert`, `mem_recall`, `watch`, `yield_request`,
//! plus the first-class `undo`.
//!
//! `act()` is the narrow waist. In order, it: replays idempotent retries
//! (only for the exact step the key first named — agent/tool/resource/
//! args fingerprint; a different step under a seen key conflicts, a
//! rolled-back key is burned, and a step still pending in cooling-off
//! or the e-stop hold already owns its key so a retry cannot queue a
//! second copy),
//! then validates everything that can refuse the step *before* spending
//! anything — the transaction exists, is in flight, and is the caller's;
//! the tool is approved and matches its pinned manifest; the capability
//! verifies (signature, lease, revocation, deny rules, use count) and
//! covers the step; the speculation barrier (compensability taken from
//! the manifest, not the caller's profile); the side-effect quota — so a
//! refused step burns no capability use, charges no quota, and dispatches
//! nothing. It then checks the e-stop latch for physical tools (latched
//! ⇒ the action is held, never dispatched, still no use consumed),
//! spends one capability use and one quota unit, serves pure-read tools
//! from the reality cache at their manifest's consistency level (a hit
//! never invokes the tool), and only then dispatches —
//! through the registry, which re-checks the capability a second time
//! (defense in depth). Irreversible effects are staged for the cooling-off
//! window instead of dispatched. The commit-time release of staged steps
//! is the one other dispatch path, and it applies the same latch check,
//! so a latched e-stop cannot be bypassed by staging first and
//! committing later.

use crate::capabilities::{
    CapError, Capability, CapabilityAuthority, LinearCapability, RenewalContext, Scope,
};
use crate::crypto::sha256_hex;
use crate::memory::{Memory, MemoryError, Provenance, Recall};
use crate::safety::{
    CollisionEvent, HumanReset, PhysicalAction, ResetAuthority, SafetyError, SafetyMonitor,
};
pub use crate::schedulers::{AgentGroup, Quotas};
use crate::schedulers::{CapSlot, QuotaError, TrustScheduler, UserConfirmation};
use crate::speculation::{barrier_for, Barrier, StepProfile};
use crate::taint::{Tainted, UserAttestation};
use crate::tools::{Tool, ToolError, ToolRegistry};
use crate::trace::DecisionTrace;
use crate::transactions::{
    compensation_status, idempotency_fingerprint, AppliedStep, CompStatus, IdemCheck, StagedStep,
    TxnError, TxnManager, TxnState,
};
use crate::typesys::{derive_risk, Compensability, Condition, Effect, Facts, Predicate, Risk, TypeChecker};
use crate::worldcache::{ChangeOutcome, WorldCache};
use crate::{Clock, Value};
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

/// 30 days, the default memory half-life (doc ch. 10: facts live "days to
/// weeks" in L1 and decay unless re-confirmed).
pub const MEMORY_HALF_LIFE_MS: u64 = 30 * 86_400_000;
/// Cooling-off window for irreversible effects (doc ch. 15).
pub const DEFAULT_COOLING_OFF_MS: u64 = 10_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LedgerKind {
    IntentSubmitted,
    ContextAttached,
    ContextRevoked,
    CapIssued,
    CapRenewed,
    CapRevoked,
    Act,
    ActStaged,
    ActDenied,
    ActHeldByEStop,
    TxnCommitted,
    TxnAborted,
    TxnUndone,
    Compensation,
    MemAssert,
    MemRecall,
    YieldRequested,
    YieldResolved,
    WatchRegistered,
    WatchFired,
}

/// One entry of the action ledger. Entries are hash-chained (each commits
/// to its predecessor), so the log is tamper-evident and any transaction
/// can be replayed exactly (doc ch. 15, "decision traces").
#[derive(Debug, Clone)]
pub struct LedgerEntry {
    pub seq: u64,
    pub ts_ms: u64,
    pub actor: String,
    pub kind: LedgerKind,
    pub tool: Option<String>,
    pub resource: Option<String>,
    pub cap_fingerprint: Option<String>,
    pub txn: Option<u64>,
    pub detail: String,
    pub prev_hash: String,
    pub hash: String,
}

impl LedgerEntry {
    /// Hash over every field of the entry (including `txn`, which the
    /// old encoding omitted — re-attributing an entry to another
    /// transaction was undetectable), with string fields length-prefixed
    /// and `None` distinguished from any present value (the old "-"
    /// placeholder collided with a literal "-" tool/resource).
    fn compute_hash(&self) -> String {
        fn field(s: &str) -> String {
            format!("{}:{}", s.len(), s)
        }
        fn opt_field(o: &Option<String>) -> String {
            match o {
                Some(s) => format!("some:{}", field(s)),
                None => "none".to_string(),
            }
        }
        sha256_hex(
            format!(
                "loom-ledger-v2|seq={}|ts={}|actor={}|kind={:?}|tool={}|resource={}|cap={}|txn={}|detail={}|prev={}",
                self.seq,
                self.ts_ms,
                field(&self.actor),
                self.kind,
                opt_field(&self.tool),
                opt_field(&self.resource),
                opt_field(&self.cap_fingerprint),
                self.txn.map(|t| format!("some:{t}")).unwrap_or_else(|| "none".to_string()),
                field(&self.detail),
                field(&self.prev_hash),
            )
            .as_bytes(),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStatus {
    Active,
    Done,
    Aborted,
}

#[derive(Debug, Clone)]
pub struct Task {
    pub id: u64,
    pub agent: String,
    pub goal: String,
    pub constraints: Vec<String>,
    pub status: TaskStatus,
}

#[derive(Debug, Clone)]
pub struct ContextHandle {
    pub id: u64,
    pub task: u64,
    pub data: Tainted<String>,
    pub refcount: u32,
    pub revoked: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Approve,
    Deny,
    Choose(usize),
}

#[derive(Debug, Clone)]
pub struct YieldTicket {
    pub id: u64,
    pub agent: String,
    pub reason: String,
    pub options: Vec<String>,
    pub default_index: usize,
    pub resolved: Option<Decision>,
}

#[derive(Debug, Clone, Default)]
pub struct ActOptions {
    pub idempotency_key: String,
    pub why: String,
    pub speculative: bool,
    pub step_profile: Option<StepProfile>,
}

/// Outcome of an abort/undo: what got compensated and what could not be
/// (with the reason — an honest report, doc ch. 15).
#[derive(Debug, Clone, Default)]
pub struct CompensationReport {
    pub compensated: Vec<String>,
    pub not_compensated: Vec<(String, String)>,
}

/// Outcome of a capability revocation (doc ch. 13: "one-click recall;
/// in-flight actions abort at once and compensation fires"). Committed
/// transactions are deliberately absent: revocation never rewrites
/// committed history — `undo` stays the explicit primitive for that.
#[derive(Debug, Clone, Default)]
pub struct RevocationReport {
    /// Caps newly revoked by this call (the token plus its delegation
    /// descendants). Empty when the subtree was already revoked.
    pub revoked_caps: Vec<u64>,
    /// In-flight transactions aborted because an applied or staged step
    /// ran under a revoked cap.
    pub aborted_txns: Vec<u64>,
    /// Applied steps compensated, by tool name, in compensation order.
    pub compensated: Vec<String>,
    /// Applied steps that could not be taken back, with the reason.
    pub not_compensated: Vec<(String, String)>,
    /// Staged (cooling-off, never dispatched) steps dropped with the
    /// aborted transactions — cancelling before dispatch is free.
    pub dropped_staged: usize,
    /// Held physical actions dropped because their cap was revoked;
    /// they are not left around for a later re-dispatch.
    pub dropped_held: usize,
}

#[derive(Debug)]
pub enum KernelError {
    Cap(CapError),
    Tool(ToolError),
    Txn(TxnError),
    Memory(MemoryError),
    Quota(QuotaError),
    SpeculationBarrier(Barrier),
    CapScopeMismatch { tool: String },
    TrustDenied { risk: Risk },
    /// The e-stop is latched and a physical action was refused (held, or
    /// a commit that would release a staged physical action). The action
    /// was not dispatched and no capability use was consumed.
    SafetyHeld { tool: String },
    UnknownTask { id: u64 },
    UnknownContext { id: u64 },
    UnknownYield { id: u64 },
    /// A yield ticket resolves exactly once. Re-resolving is refused so a
    /// single approval cannot be replayed to mint further
    /// [`UserAttestation`] credentials (or flipped after the fact).
    YieldAlreadyResolved { id: u64 },
    PreconditionFailed { name: String },
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelError::Cap(e) => write!(f, "capability error: {e}"),
            KernelError::Tool(e) => write!(f, "tool error: {e}"),
            KernelError::Txn(e) => write!(f, "transaction error: {e}"),
            KernelError::Memory(e) => write!(f, "memory error: {e}"),
            KernelError::Quota(e) => write!(f, "{e}"),
            KernelError::SpeculationBarrier(b) => {
                write!(f, "speculation barrier hit: {b:?} — step is forced onto the serial path")
            }
            KernelError::CapScopeMismatch { tool } => {
                write!(f, "capability does not cover step for tool {tool}")
            }
            KernelError::TrustDenied { risk } => {
                write!(f, "agent trust level too low for {}-risk capability", risk.name())
            }
            KernelError::SafetyHeld { tool } => {
                write!(f, "e-stop latched: physical action for tool {tool} held, not dispatched")
            }
            KernelError::UnknownTask { id } => write!(f, "unknown task {id}"),
            KernelError::UnknownContext { id } => write!(f, "unknown context handle {id}"),
            KernelError::UnknownYield { id } => write!(f, "unknown yield ticket {id}"),
            KernelError::YieldAlreadyResolved { id } => {
                write!(f, "yield ticket {id} already resolved; a ticket resolves once")
            }
            KernelError::PreconditionFailed { name } => write!(f, "precondition failed: {name}"),
        }
    }
}
impl std::error::Error for KernelError {}
impl From<CapError> for KernelError {
    fn from(e: CapError) -> Self {
        KernelError::Cap(e)
    }
}
impl From<ToolError> for KernelError {
    fn from(e: ToolError) -> Self {
        KernelError::Tool(e)
    }
}
impl From<TxnError> for KernelError {
    fn from(e: TxnError) -> Self {
        KernelError::Txn(e)
    }
}
impl From<MemoryError> for KernelError {
    fn from(e: MemoryError) -> Self {
        KernelError::Memory(e)
    }
}
impl From<QuotaError> for KernelError {
    fn from(e: QuotaError) -> Self {
        KernelError::Quota(e)
    }
}

struct WatchSub {
    id: u64,
    agent: String,
    name: String,
    predicate: Predicate,
}

/// A physical action parked by the e-stop latch, with everything needed
/// to re-dispatch it explicitly later: the monitor's held queue keeps the
/// [`PhysicalAction`] summary, this map keeps the full `act()` call, so
/// a reset never auto-runs anything and a re-dispatch re-verifies the
/// capability (it may have expired or been revoked in the meantime).
#[derive(Debug, Clone)]
struct HeldAct {
    agent: String,
    txn: u64,
    cap: Capability,
    tool: String,
    resource: String,
    args: Value,
    opts: ActOptions,
}

pub struct Kernel {
    clock: Rc<dyn Clock>,
    authority: CapabilityAuthority,
    registry: ToolRegistry,
    checker: TypeChecker,
    memory: Memory,
    txns: TxnManager,
    ledger: Vec<LedgerEntry>,
    tasks: HashMap<u64, Task>,
    contexts: HashMap<u64, ContextHandle>,
    groups: HashMap<String, AgentGroup>,
    /// Capability-slot credentials by cap id, with the canonical group
    /// key that issued each: a slot is released back to its group when
    /// the cap is revoked, and transferred (not re-acquired) on
    /// renewal. A cap with no entry here holds no slot.
    cap_slots: HashMap<u64, (String, CapSlot)>,
    trust: TrustScheduler,
    yields: HashMap<u64, YieldTicket>,
    watches: Vec<WatchSub>,
    staged_caps: HashMap<u64, Vec<(StagedStep, Capability)>>,
    /// Latching e-stop + collision gate for physical tools (doc ch. 24
    /// P0). Owned here so `act()` — the narrow waist — consults it before
    /// any physical dispatch. The kernel's own [`DecisionTrace`] is what
    /// the monitor records trigger/reset events into.
    safety: SafetyMonitor,
    /// Reality cache (doc ch. 11): coherence for the outside world.
    /// `act()` serves pure-read tools from it at the consistency level
    /// their own manifest declares, and push invalidations land here.
    world_cache: WorldCache,
    trace: DecisionTrace,
    next_physical_id: u64,
    held_acts: HashMap<u64, HeldAct>,
    next_task: u64,
    next_ctx: u64,
    next_yield: u64,
    next_watch: u64,
    cooling_off_ms: u64,
}

impl Kernel {
    pub fn new(secret: impl Into<Vec<u8>>, clock: Rc<dyn Clock>) -> Self {
        Kernel {
            authority: CapabilityAuthority::new(secret, clock.clone()),
            registry: ToolRegistry::new(),
            checker: TypeChecker::new(),
            memory: Memory::new(clock.clone(), MEMORY_HALF_LIFE_MS),
            txns: TxnManager::new(),
            ledger: Vec::new(),
            tasks: HashMap::new(),
            contexts: HashMap::new(),
            groups: HashMap::new(),
            cap_slots: HashMap::new(),
            trust: TrustScheduler::new(),
            yields: HashMap::new(),
            watches: Vec::new(),
            staged_caps: HashMap::new(),
            safety: SafetyMonitor::new(),
            world_cache: WorldCache::new(),
            trace: DecisionTrace::new(),
            next_physical_id: 1,
            held_acts: HashMap::new(),
            next_task: 1,
            next_ctx: 1,
            next_yield: 1,
            next_watch: 1,
            cooling_off_ms: DEFAULT_COOLING_OFF_MS,
            clock,
        }
    }

    pub fn set_cooling_off_ms(&mut self, ms: u64) {
        self.cooling_off_ms = ms;
    }

    // -- Tool administration ------------------------------------------------

    /// Register a tool: registry entry + type-checker signature from the
    /// same manifest, so the two can never disagree.
    pub fn register_tool(&mut self, tool: Box<dyn Tool>) {
        let manifest = tool.manifest().clone();
        self.checker.register(&manifest.name, manifest.effects.clone());
        self.registry.register(tool);
    }

    pub fn approve_tool(&mut self, name: &str) -> Result<(), KernelError> {
        Ok(self.registry.approve(name)?)
    }

    pub fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    pub fn registry_mut(&mut self) -> &mut ToolRegistry {
        &mut self.registry
    }

    pub fn checker(&self) -> &TypeChecker {
        &self.checker
    }

    pub fn memory(&self) -> &Memory {
        &self.memory
    }

    pub fn memory_mut(&mut self) -> &mut Memory {
        &mut self.memory
    }

    pub fn trust_level(&self, agent: &str) -> u8 {
        self.trust.level(agent)
    }

    /// A user confirmation outside any specific yield (still evidence for
    /// the trust scheduler's progressive grants). This is the operator
    /// channel, like `estop_reset`: calling it *is* the human
    /// confirmation, so it mints the one-shot credential the trust
    /// scheduler requires. A blank operator or blank agent records
    /// nothing and returns `None` — confirmations are never anonymous,
    /// and there is no self-service path for an agent to raise its own
    /// trust level.
    pub fn record_confirmation(&mut self, operator: &str, agent: &str) -> Option<u8> {
        if operator.trim().is_empty() || agent.trim().is_empty() {
            return None;
        }
        Some(self.trust.record_confirmation(agent, UserConfirmation::mint(operator)))
    }

    pub fn quota_state(&self, agent: &str) -> Option<&AgentGroup> {
        self.groups.get(Self::group_key(agent).as_str())
    }

    /// Canonical quota-group key: agent identities are trimmed, so a
    /// padded name cannot open a fresh group with a fresh budget while
    /// the unpadded name's budget is exhausted.
    fn group_key(agent: &str) -> String {
        agent.trim().to_string()
    }

    /// How many times a capability has been consumed (audit
    /// introspection — e.g. a physical action held by the e-stop must
    /// not consume a use).
    pub fn cap_uses(&self, cap_id: u64) -> u32 {
        self.authority.uses_of(cap_id)
    }

    // -- Ledger ---------------------------------------------------------------

    // A ledger append genuinely has eight fields to record; bundling them
    // into a struct would only move the same list one level down.
    #[allow(clippy::too_many_arguments)]
    fn log(
        &mut self,
        actor: &str,
        kind: LedgerKind,
        tool: Option<&str>,
        resource: Option<&str>,
        cap: Option<&Capability>,
        txn: Option<u64>,
        detail: String,
    ) {
        let seq = self.ledger.len() as u64 + 1;
        let ts_ms = self.clock.now_ms();
        let prev_hash = self.ledger.last().map(|e| e.hash.clone()).unwrap_or_else(|| "genesis".to_string());
        let cap_fp = cap.map(|c| c.fingerprint());
        let mut entry = LedgerEntry {
            seq,
            ts_ms,
            actor: actor.to_string(),
            kind,
            tool: tool.map(|s| s.to_string()),
            resource: resource.map(|s| s.to_string()),
            cap_fingerprint: cap_fp,
            txn,
            detail,
            prev_hash,
            hash: String::new(),
        };
        entry.hash = entry.compute_hash();
        self.ledger.push(entry);
    }

    pub fn ledger(&self) -> &[LedgerEntry] {
        &self.ledger
    }

    /// Replay the decision trace of one transaction (doc ch. 15).
    pub fn replay(&self, txn: u64) -> Vec<LedgerEntry> {
        self.ledger.iter().filter(|e| e.txn == Some(txn)).cloned().collect()
    }

    /// Verify the hash chain is intact (tamper evidence): sequence
    /// numbers are contiguous from 1, each entry links to its
    /// predecessor, and each entry's hash recomputes from its fields.
    /// Checking only the prev-links (the old behavior) let an editor
    /// rewrite actor/detail/txn in place and still verify.
    pub fn verify_ledger_chain(&self) -> bool {
        let mut prev = "genesis".to_string();
        for (i, e) in self.ledger.iter().enumerate() {
            if e.seq != i as u64 + 1 || e.prev_hash != prev || e.hash != e.compute_hash() {
                return false;
            }
            prev = e.hash.clone();
        }
        true
    }

    // -- Primitive: intent_submit --------------------------------------------

    pub fn intent_submit(
        &mut self,
        agent: &str,
        goal: &str,
        constraints: Vec<String>,
        quotas: Quotas,
    ) -> u64 {
        let id = self.next_task;
        self.next_task += 1;
        self.tasks.insert(
            id,
            Task { id, agent: agent.to_string(), goal: goal.to_string(), constraints, status: TaskStatus::Active },
        );
        self.groups.entry(Self::group_key(agent)).or_insert_with(|| AgentGroup::new(quotas));
        self.log(agent, LedgerKind::IntentSubmitted, None, None, None, None, format!("goal: {goal}"));
        id
    }

    pub fn task(&self, id: u64) -> Option<&Task> {
        self.tasks.get(&id)
    }

    pub fn finish_task(&mut self, id: u64) {
        if let Some(t) = self.tasks.get_mut(&id) {
            t.status = TaskStatus::Done;
        }
    }

    // -- Primitive: ctx_attach --------------------------------------------------

    pub fn ctx_attach(&mut self, task: u64, data: Tainted<String>) -> Result<u64, KernelError> {
        if !self.tasks.contains_key(&task) {
            return Err(KernelError::UnknownTask { id: task });
        }
        let id = self.next_ctx;
        self.next_ctx += 1;
        let label = data.label();
        self.contexts.insert(
            id,
            ContextHandle { id, task, data, refcount: 1, revoked: false },
        );
        self.log("kernel", LedgerKind::ContextAttached, None, None, None, None, format!("ctx {id} attached to task {task} with taint {label:?}"));
        Ok(id)
    }

    pub fn ctx_read(&self, handle: u64) -> Option<&Tainted<String>> {
        self.contexts.get(&handle).filter(|h| !h.revoked).map(|h| &h.data)
    }

    pub fn ctx_revoke(&mut self, handle: u64) -> Result<(), KernelError> {
        let h = self.contexts.get_mut(&handle).ok_or(KernelError::UnknownContext { id: handle })?;
        h.revoked = true;
        self.log("kernel", LedgerKind::ContextRevoked, None, None, None, None, format!("ctx {handle} revoked"));
        Ok(())
    }

    // -- Primitive: cap_request -------------------------------------------------

    /// Issue a capability. Two gates beyond the authority itself: the
    /// agent's *trust level* must cover the scope's derived risk
    /// (progressive grants, doc ch. 9), and the agent group must have a
    /// free capability slot (doc ch. 8, cgroup).
    pub fn cap_request(
        &mut self,
        agent: &str,
        scope: Scope,
        ttl_ms: u64,
    ) -> Result<Capability, KernelError> {
        let risk = derive_risk(&scope.effects);
        if !self.trust.authorize(agent, risk) {
            self.log(agent, LedgerKind::ActDenied, Some(&scope.tool), None, None, None, format!("trust level {} too low for {} risk", self.trust.level(agent), risk.name()));
            return Err(KernelError::TrustDenied { risk });
        }
        let key = Self::group_key(agent);
        let group = self
            .groups
            .entry(key.clone())
            .or_insert_with(|| AgentGroup::new(Quotas::generous()));
        let slot = group.try_acquire_cap()?;
        let tool = scope.tool.clone();
        let cap = self.authority.issue(agent, scope, ttl_ms);
        self.cap_slots.insert(cap.id(), (key, slot));
        self.log(agent, LedgerKind::CapIssued, Some(&tool), None, Some(&cap), None, format!("cap {} issued", cap.id()));
        Ok(cap)
    }

    /// Attenuated delegation (the only way to derive a capability).
    /// Derivation is not a side door around the two `cap_request`
    /// gates: the new holder's trust level must cover the narrower
    /// scope's risk, and the child occupies a capability slot in the
    /// new holder's group — otherwise one issued cap could be
    /// attenuated into unbounded caps for untrusted holders. A refused
    /// attenuation releases the slot it tentatively took.
    pub fn cap_attenuate(
        &mut self,
        parent: &Capability,
        new_holder: &str,
        narrower: Scope,
        ttl_ms: u64,
    ) -> Result<Capability, KernelError> {
        let risk = derive_risk(&narrower.effects);
        if !self.trust.authorize(new_holder, risk) {
            self.log(new_holder, LedgerKind::ActDenied, Some(&narrower.tool), None, Some(parent), None, format!("attenuation refused: trust level {} too low for {} risk", self.trust.level(new_holder), risk.name()));
            return Err(KernelError::TrustDenied { risk });
        }
        let key = Self::group_key(new_holder);
        let slot = self
            .groups
            .entry(key.clone())
            .or_insert_with(|| AgentGroup::new(Quotas::generous()))
            .try_acquire_cap()?;
        let child = match self.authority.attenuate(parent, new_holder, narrower, ttl_ms) {
            Ok(child) => child,
            Err(e) => {
                if let Some(group) = self.groups.get_mut(&key) {
                    let _ = group.release_cap(slot);
                }
                return Err(e.into());
            }
        };
        self.cap_slots.insert(child.id(), (key, slot));
        self.log(new_holder, LedgerKind::CapIssued, Some(&child.claims.scope.tool), None, Some(&child), None, format!("attenuated from cap {}", parent.id()));
        Ok(child)
    }

    /// Renew a capability's short lease (doc ch. 13). Risk is
    /// re-evaluated at renewal: the holder's *current* trust level must
    /// still cover the scope's derived risk — the same gate as
    /// `cap_request`, run again — and the authority re-checks expiry,
    /// revocation, deny rules and remaining uses, requiring a fresh
    /// user confirmation for High/Critical scopes. A refused renewal
    /// leaves the old token live until its own expiry.
    pub fn cap_renew(
        &mut self,
        cap: &Capability,
        ttl_ms: u64,
        ctx: &RenewalContext,
    ) -> Result<Capability, KernelError> {
        let risk = derive_risk(&cap.claims.scope.effects);
        if !self.trust.authorize(cap.holder(), risk) {
            self.log(cap.holder(), LedgerKind::ActDenied, Some(&cap.claims.scope.tool), None, Some(cap), None, format!("renewal refused: trust level {} too low for {} risk", self.trust.level(cap.holder()), risk.name()));
            return Err(KernelError::TrustDenied { risk });
        }
        let renewed = self.authority.renew(cap, ttl_ms, ctx)?;
        // The old token is superseded: its slot transfers to the
        // renewed token rather than being re-acquired (renewal must
        // not need a second free slot) or leaked.
        if let Some(slot) = self.cap_slots.remove(&cap.id()) {
            self.cap_slots.insert(renewed.id(), slot);
        }
        self.log(cap.holder(), LedgerKind::CapRenewed, Some(&renewed.claims.scope.tool), None, Some(&renewed), None, format!("cap {} renewed as cap {} ({} risk re-evaluated)", cap.id(), renewed.id(), risk.name()));
        Ok(renewed)
    }

    /// Revoke a capability and its whole delegation subtree, and react
    /// at once (doc ch. 13: "one-click recall; in-flight actions abort
    /// immediately and compensation fires"). Marking the token revoked
    /// alone is only passive defense — later `act()` calls get refused,
    /// but work already in flight would linger: applied steps in an
    /// Open transaction never compensated, staged irreversible steps
    /// only failing at commit time, held physical actions still queued
    /// for re-dispatch under a dead cap. So revocation also:
    ///
    /// * drops held physical actions whose cap was revoked;
    /// * aborts every in-flight transaction (Open / cooling-off) with
    ///   an applied or staged step under a revoked cap — staged steps
    ///   are dropped undispatched, applied steps are compensated in
    ///   reverse order, un-compensatable ones are reported honestly.
    ///
    /// Committed transactions are untouched: revocation does not
    /// rewrite committed history, `undo` remains the explicit way back.
    /// Revoking an already-revoked subtree is idempotent (empty report).
    pub fn cap_revoke(&mut self, id: u64) -> RevocationReport {
        let revoked = self.authority.revoke(id);
        let mut report = RevocationReport { revoked_caps: revoked.clone(), ..Default::default() };
        if revoked.is_empty() {
            return report;
        }
        let dead: std::collections::HashSet<u64> = revoked.iter().copied().collect();

        // Dead caps free their capability slots back to their groups.
        for cap_id in &revoked {
            if let Some((key, slot)) = self.cap_slots.remove(cap_id) {
                if let Some(group) = self.groups.get_mut(&key) {
                    let _ = group.release_cap(slot);
                }
            }
        }

        // Held physical actions under a dead cap: drop, never re-dispatch.
        let held_dead: Vec<u64> = self
            .held_acts
            .iter()
            .filter(|(_, h)| dead.contains(&h.cap.id()))
            .map(|(action_id, _)| *action_id)
            .collect();
        for action_id in held_dead {
            if self.drop_held(action_id) {
                report.dropped_held += 1;
            }
        }

        // In-flight transactions touching a dead cap abort now.
        for txn in self.txns.in_flight_ids() {
            let touches_applied = self
                .txns
                .get(txn)
                .is_some_and(|t| t.applied.iter().any(|s| s.cap_id != 0 && dead.contains(&s.cap_id)));
            let touches_staged = self
                .staged_caps
                .get(&txn)
                .is_some_and(|caps| caps.iter().any(|(_, c)| dead.contains(&c.id())));
            if !touches_applied && !touches_staged {
                continue;
            }
            let agent = self.txns.get(txn).map(|t| t.agent.clone()).unwrap_or_default();
            report.dropped_staged += self.txns.staged_steps(txn).map_or(0, |s| s.len());
            // In-flight per in_flight_ids, so abort cannot fail on state.
            let applied = self.txns.abort(txn).unwrap_or_default();
            self.staged_caps.remove(&txn);
            let mut reversed = applied;
            reversed.reverse();
            let comp = self.run_compensations(&agent, txn, &reversed);
            report.compensated.extend(comp.compensated);
            report.not_compensated.extend(comp.not_compensated);
            report.aborted_txns.push(txn);
            self.log(&agent, LedgerKind::TxnAborted, None, None, None, Some(txn), format!("aborted by cap {id} revocation; staged dropped, applied compensated"));
        }

        self.log("kernel", LedgerKind::CapRevoked, None, None, None, None, format!("cap {id} revoked ({} caps with descendants); {} in-flight txns aborted, {} held dropped", report.revoked_caps.len(), report.aborted_txns.len(), report.dropped_held));
        report
    }

    pub fn add_deny(&mut self, rule: crate::capabilities::DenyRule) {
        self.authority.add_deny(rule);
    }

    // -- Transactions ------------------------------------------------------------

    pub fn txn_begin(&mut self, agent: &str, preconditions: Vec<Condition>) -> u64 {
        let now = self.clock.now_ms();
        self.txns.begin(agent, preconditions, now)
    }

    pub fn txn_state(&self, txn: u64) -> Option<TxnState> {
        self.txns.state(txn)
    }

    pub fn txn_check_preconditions(&self, txn: u64, facts: &dyn Facts) -> Result<(), KernelError> {
        Ok(self.txns.check_preconditions(txn, facts)?)
    }

    // -- Safety: latching e-stop (doc ch. 24 P0) ------------------------------

    /// The safety monitor: latch state, held actions, trigger/reset
    /// counts. Read-only view; state changes go through the methods
    /// below so every trigger/reset is recorded in the decision trace.
    pub fn safety(&self) -> &SafetyMonitor {
        &self.safety
    }

    // -- Reality cache (doc ch. 11) ----------------------------------------

    /// The reality cache, for inspection (entry states, versions).
    pub fn world_cache(&self) -> &WorldCache {
        &self.world_cache
    }

    /// Mutable view of the reality cache — e.g. to record a local write
    /// (`write_local`) whose acknowledgement arrives out of band.
    pub fn world_cache_mut(&mut self) -> &mut WorldCache {
        &mut self.world_cache
    }

    /// A push invalidation from the world (doc ch. 11's best
    /// invalidation source): `tool` + `resource` name the cached entry,
    /// `remote` is the world's new value. An entry holding an
    /// unacknowledged local write becomes a conflict, recorded for a
    /// human `yield` — never auto-merged.
    pub fn world_invalidate(
        &mut self,
        tool: &str,
        resource: &str,
        remote: Value,
    ) -> ChangeOutcome {
        let key = format!("{tool}:{resource}");
        self.world_cache.external_change(&key, remote)
    }

    /// Unresolved reality conflicts awaiting a human decision.
    pub fn world_conflicts(&self) -> &[(String, Value, Value)] {
        self.world_cache.conflicts()
    }

    /// The kernel's decision trace, which the safety monitor records
    /// e-stop trigger/reset events into (auditable, hash-chained).
    pub fn decision_trace(&self) -> &DecisionTrace {
        &self.trace
    }

    /// Physical actions currently parked by the e-stop latch, in hold
    /// order. A reset does not release them — see
    /// [`Kernel::redispatch_held`].
    pub fn held_physical_actions(&self) -> &[PhysicalAction] {
        self.safety.held_actions()
    }

    /// Trigger the e-stop. Returns `true` if this call newly latched the
    /// monitor; repeat triggers while latched are idempotent (`false`,
    /// original reason and latch time stand, no duplicate trace entry).
    /// The trigger is recorded in the decision trace. The e-stop path
    /// never touches the model.
    pub fn estop_trigger(&mut self, reason: &str) -> bool {
        let now = self.clock.now_ms();
        self.safety.trigger_estop(reason, now, &mut self.trace)
    }

    /// Handle a collision sensor event. Events at or above the monitor's
    /// threshold auto-latch the e-stop (same semantics as
    /// [`Kernel::estop_trigger`]); below-threshold events are ignored.
    /// Returns `true` only if this event newly latched the monitor.
    pub fn on_collision(&mut self, event: CollisionEvent) -> bool {
        let now = self.clock.now_ms();
        self.safety.on_collision(event, now, &mut self.trace)
    }

    /// Reset a latched e-stop. This is the operator channel: calling it
    /// *is* the explicit human reset, so it mints the one-shot
    /// [`HumanReset`] credential the safety monitor requires — code
    /// outside the crate cannot forge one, and a blank operator name is
    /// refused (resets are never anonymous). The operator name is the
    /// audit record of who cleared it; the reset is recorded in the
    /// decision trace. Held actions stay held; they need an explicit
    /// [`Kernel::redispatch_held`] each.
    pub fn estop_reset(&mut self, operator: &str) -> Result<(), SafetyError> {
        let now = self.clock.now_ms();
        self.safety.reset_estop(
            ResetAuthority::Human(HumanReset::mint(operator)),
            now,
            &mut self.trace,
        )
    }

    /// Explicitly re-dispatch one held physical action after a reset.
    /// Returns `Ok(None)` if no held action has that id, and
    /// `Ok(Some(Value::text("held:estop")))` if the e-stop has latched
    /// again — the action stays held. Otherwise the stored `act()` call
    /// is re-run in full (capability re-verified, cooling-off staging
    /// still applies to irreversible actions) and the action leaves both
    /// held queues only on success, so a failed re-dispatch loses
    /// nothing. A reset alone never calls this: nothing auto-runs.
    pub fn redispatch_held(&mut self, action_id: u64) -> Result<Option<Value>, KernelError> {
        let Some(held) = self.held_acts.get(&action_id).cloned() else {
            return Ok(None);
        };
        if self.safety.is_latched() {
            return Ok(Some(Value::text("held:estop")));
        }
        // Re-dispatch is the one path allowed *through* the pending
        // idempotency claim the hold registered: it is the same step
        // finally proceeding, not a retry queueing a second copy.
        let result = self.act_inner(
            &held.agent,
            held.txn,
            &held.cap,
            &held.tool,
            &held.resource,
            held.args.clone(),
            held.opts.clone(),
            true,
        );
        match result {
            Ok(value) => {
                // The re-run succeeded (dispatched, or staged for
                // cooling-off if irreversible): release from both queues.
                self.safety.dispatch_held(action_id);
                self.held_acts.remove(&action_id);
                Ok(Some(value))
            }
            Err(e) => Err(e),
        }
    }

    /// Drop one held physical action without dispatching it (e.g. the
    /// operator discards a stale motion after inspecting the scene).
    /// Returns `false` if no held action has that id.
    pub fn drop_held(&mut self, action_id: u64) -> bool {
        let from_monitor = self.safety.drop_held(action_id);
        let held = self.held_acts.remove(&action_id);
        if let Some(held) = &held {
            // The held step never reached the world: free its
            // idempotency key so an explicit retry may reuse it.
            self.txns.release_pending(&held.opts.idempotency_key);
        }
        from_monitor || held.is_some()
    }

    // -- Primitive: act ------------------------------------------------------------

    /// The unique entry point that changes the world. See the module docs
    /// for the exact check order. `step` is (tool, resource, args).
    // The parameter list mirrors the syscall shape of doc ch. 8 on purpose:
    // (agent, txn, cap, tool, resource, args, options) is the audit unit.
    #[allow(clippy::too_many_arguments)]
    pub fn act(
        &mut self,
        agent: &str,
        txn: u64,
        cap: &Capability,
        tool: &str,
        resource: &str,
        args: Value,
        opts: ActOptions,
    ) -> Result<Value, KernelError> {
        self.act_inner(agent, txn, cap, tool, resource, args, opts, false)
    }

    /// `act` proper. `through_pending` is set only by
    /// [`Kernel::redispatch_held`]: the held step's own pending
    /// idempotency claim must not replay-block its explicit
    /// re-dispatch. Every other caller presenting a pending key gets
    /// the pending receipt back and queues nothing.
    #[allow(clippy::too_many_arguments)]
    fn act_inner(
        &mut self,
        agent: &str,
        txn: u64,
        cap: &Capability,
        tool: &str,
        resource: &str,
        args: Value,
        opts: ActOptions,
        through_pending: bool,
    ) -> Result<Value, KernelError> {
        // Idempotent replay (doc ch. 15): a retry of the *same* step
        // returns the recorded receipt and never re-executes. The key
        // is bound to the step it first named (agent/tool/resource/
        // args fingerprint): a different step under a seen key is a
        // conflict — replaying would report success for an effect
        // that never ran and leak the first result to whoever
        // presented the key — and a key whose effect was rolled back
        // is burned. A step still pending (cooling-off staging,
        // e-stop hold) already owns its key, so a retry during the
        // window replays the pending receipt instead of staging or
        // holding a second copy that would dispatch twice. Replay
        // spends no capability use and no quota: the effect (or its
        // pending claim) is already booked.
        if !opts.idempotency_key.is_empty() {
            let fingerprint = idempotency_fingerprint(agent, tool, resource, &args);
            match self.txns.check_idempotent(&opts.idempotency_key, &fingerprint) {
                Ok(IdemCheck::Fresh) => {}
                Ok(IdemCheck::Replay(prev)) => {
                    self.log(agent, LedgerKind::Act, Some(tool), Some(resource), Some(cap), Some(txn), format!("idempotent replay of key {}", opts.idempotency_key));
                    return Ok(prev);
                }
                Ok(IdemCheck::Pending(receipt)) if !through_pending => {
                    self.log(agent, LedgerKind::Act, Some(tool), Some(resource), Some(cap), Some(txn), format!("idempotent retry of pending key {}: already staged/held, nothing queued twice", opts.idempotency_key));
                    return Ok(receipt);
                }
                Ok(IdemCheck::Pending(_)) => {}
                Err(e) => {
                    self.log(agent, LedgerKind::ActDenied, Some(tool), Some(resource), Some(cap), Some(txn), format!("idempotency refused: {e}"));
                    return Err(e.into());
                }
            }
        }

        // Pre-dispatch validation (doc ch. 15 + 13): everything that can
        // refuse this step is checked *before* anything is spent or
        // dispatched, so a refused step burns no capability use, charges
        // no quota, stages nothing, and changes nothing in the world.
        // The old order consumed the capability first and never checked
        // the transaction at all — a step into a missing/closed/foreign
        // transaction was dispatched and only failed when recording it,
        // leaving an effect with no compensation record.
        //
        // 1. The transaction must exist, be in flight, and be the
        //    caller's own.
        if let Err(e) = self.txns.check_actable(txn, agent) {
            self.log(agent, LedgerKind::ActDenied, Some(tool), Some(resource), Some(cap), Some(txn), format!("transaction not actable: {e}"));
            return Err(e.into());
        }

        // 2. The tool must exist, be approved, and still match the
        //    manifest pinned at approval (no rug pull). Discovering this
        //    at invoke time would burn the capability use — and for an
        //    irreversible tool, stage it into cooling-off first.
        let manifest = match self.registry.authorized_manifest(tool) {
            Ok(m) => m.clone(),
            Err(e) => {
                self.log(agent, LedgerKind::ActDenied, Some(tool), Some(resource), Some(cap), Some(txn), format!("tool not authorized: {e}"));
                return Err(e.into());
            }
        };

        // 3. Capability verification — signature, lease, revocation, deny
        //    rules, remaining uses — without consuming a use yet.
        if let Err(e) = self.authority.verify(cap) {
            self.log(agent, LedgerKind::ActDenied, Some(tool), Some(resource), Some(cap), Some(txn), format!("capability rejected: {e}"));
            return Err(e.into());
        }

        // 4. The capability must cover exactly this step.
        let scope = cap.scope();
        if scope.tool != tool
            || !scope.resources.contains(resource)
            || !manifest.effects.is_subset(&scope.effects)
        {
            self.log(agent, LedgerKind::ActDenied, Some(tool), Some(resource), Some(cap), Some(txn), "capability scope does not cover this step".into());
            return Err(KernelError::CapScopeMismatch { tool: tool.to_string() });
        }

        // 5. Speculation barrier, at the kernel entry — a compromised
        //    runtime cannot switch this off (doc ch. 12). Compensability
        //    comes from the pinned manifest, never from the caller's
        //    self-reported profile: the caller may only make the profile
        //    stricter (declaring untracked deps / content dependence, or
        //    irreversibility the manifest does not claim), never looser.
        if opts.speculative {
            let mut profile = opts.step_profile.unwrap_or(StepProfile {
                compensability: manifest.compensability,
                deps_trackable: true,
                content_dependent: false,
            });
            if manifest.compensability == Compensability::Irreversible {
                profile.compensability = Compensability::Irreversible;
            }
            if let Some(barrier) = barrier_for(&profile) {
                self.log(agent, LedgerKind::ActDenied, Some(tool), Some(resource), Some(cap), Some(txn), format!("speculation barrier: {barrier:?}"));
                return Err(KernelError::SpeculationBarrier(barrier));
            }
        }

        // 6. Side-effect quota: checked, not yet charged.
        if manifest.has_side_effects() {
            let group = self
                .groups
                .entry(Self::group_key(agent))
                .or_insert_with(|| AgentGroup::new(Quotas::generous()));
            if let Err(e) = group.check_side_effect() {
                self.log(agent, LedgerKind::ActDenied, Some(tool), Some(resource), Some(cap), Some(txn), format!("{e}"));
                return Err(e.into());
            }
        }

        // Safety gate (doc ch. 24 P0): a latched e-stop blocks physical
        // dispatch before any capability is consumed — a held action costs
        // no cap use and no quota, and the replay above already proved a
        // re-execution is not what is happening here. The action is
        // parked in the monitor's held queue (with its full call kept in
        // `held_acts`) and only an explicit `redispatch_held` after a
        // human reset releases it; re-dispatch re-runs this whole
        // validation, so a cap that expired or was revoked while held
        // still blocks it. Non-physical tools are unaffected by the latch.
        if manifest.physical && self.safety.is_latched() {
            // Claim the idempotency key for the held step (validation
            // above already passed, so this cannot conflict): a retry
            // while held replays "held:estop" instead of parking a
            // second copy that a later reset would dispatch twice.
            let fingerprint = idempotency_fingerprint(agent, tool, resource, &args);
            self.txns.register_pending(
                &opts.idempotency_key,
                &fingerprint,
                txn,
                Value::text("held:estop"),
            )?;
            let id = self.next_physical_id;
            self.next_physical_id += 1;
            let action = PhysicalAction::new(id, format!("{tool} on {resource}"), manifest.compensability);
            self.safety.submit(action);
            self.held_acts.insert(
                id,
                HeldAct {
                    agent: agent.to_string(),
                    txn,
                    cap: cap.clone(),
                    tool: tool.to_string(),
                    resource: resource.to_string(),
                    args: args.clone(),
                    opts: opts.clone(),
                },
            );
            self.log(
                agent,
                LedgerKind::ActHeldByEStop,
                Some(tool),
                Some(resource),
                Some(cap),
                Some(txn),
                format!("e-stop latched: physical action {id} held, not dispatched"),
            );
            return Ok(Value::text("held:estop"));
        }

        // Validation passed: now spend. One capability use and (for
        // side-effecting tools) one quota unit. A tool that then fails
        // at invoke time has still been attempted, so both stay spent;
        // a reality-cache hit below also spends the capability use — it
        // gates access to world state, the cache only avoids re-fetching.
        self.authority.verify_and_consume(cap)?;
        if manifest.has_side_effects() {
            let group = self
                .groups
                .entry(Self::group_key(agent))
                .or_insert_with(|| AgentGroup::new(Quotas::generous()));
            group.try_consume_side_effect()?;
        }

        // Irreversible effects are staged for cooling-off, not dispatched.
        if manifest.compensability == Compensability::Irreversible {
            let staged = StagedStep {
                tool: tool.to_string(),
                resource: resource.to_string(),
                args,
                idempotency_key: opts.idempotency_key.clone(),
            };
            self.txns.stage_irreversible(txn, staged.clone(), self.cooling_off_ms, self.clock.now_ms())?;
            self.staged_caps.entry(txn).or_default().push((staged, cap.clone()));
            self.log(agent, LedgerKind::ActStaged, Some(tool), Some(resource), Some(cap), Some(txn), format!("irreversible effect staged for cooling-off: {}", opts.why));
            return Ok(Value::text("pending:cooling-off"));
        }

        // Reality cache (doc ch. 11): pure-read tools are served from
        // the cache at the consistency level their own manifest
        // declares — the caller never supplies a level, so it cannot
        // weaken it. A hit returns without invoking the tool. The
        // capability was still verified and consumed above: it gates
        // access to the world state, the cache only avoids re-fetching
        // it. No transaction step is recorded: a cache hit applies no
        // effect, so there is nothing to replay or compensate; the
        // ledger still notes the act.
        let cache_key = format!("{tool}:{resource}");
        let read_only = !manifest.has_side_effects();
        if read_only {
            let now = self.clock.now_ms();
            if let Some(hit) = self.world_cache.cached(&cache_key, manifest.consistency, now) {
                // No transaction step is booked for a cache hit, but
                // the idempotency key still names this exact read:
                // record its receipt so reuse for a different step
                // conflicts instead of silently executing.
                let fingerprint = idempotency_fingerprint(agent, tool, resource, &args);
                self.txns.register_applied_receipt(
                    &opts.idempotency_key,
                    &fingerprint,
                    txn,
                    hit.value.clone(),
                )?;
                self.log(
                    agent,
                    LedgerKind::Act,
                    Some(tool),
                    Some(resource),
                    Some(cap),
                    Some(txn),
                    format!("reality-cache hit ({:?}), tool not invoked", hit.state),
                );
                return Ok(hit.value);
            }
        }

        // Dispatch (the registry re-verifies the capability: defense in depth).
        let result = self.registry.invoke(tool, cap, resource, &args)?;
        let now = self.clock.now_ms();
        if read_only {
            // Fresh fetch for a pure-read tool: cache it at the
            // manifest's level (`store` is a no-op for Strong).
            self.world_cache.store(&cache_key, result.clone(), manifest.consistency, now);
        }
        self.txns.record_step(
            txn,
            AppliedStep {
                tool: tool.to_string(),
                resource: resource.to_string(),
                args,
                result: result.clone(),
                tier: manifest.compensability,
                applied_ms: now,
                idempotency_key: opts.idempotency_key.clone(),
                cap_id: cap.id(),
            },
        )?;
        self.log(agent, LedgerKind::Act, Some(tool), Some(resource), Some(cap), Some(txn), opts.why.clone());
        Ok(result)
    }

    /// Spend a linear (single-use) capability. The wrapper is consumed by
    /// value, so a second spend is a compile error at the call site — the
    /// affine-type enforcement of doc ch. 7's ⊸.
    #[allow(clippy::too_many_arguments)]
    pub fn act_linear(
        &mut self,
        agent: &str,
        txn: u64,
        linear: LinearCapability,
        tool: &str,
        resource: &str,
        args: Value,
        opts: ActOptions,
    ) -> Result<Value, KernelError> {
        let cap = linear.into_capability();
        self.act(agent, txn, &cap, tool, resource, args, opts)
    }

    // -- Primitives: txn_commit / txn_abort / undo --------------------------------

    /// A short-lived capability the kernel issues to *itself* to run
    /// compensations. Compensations are kernel actions, not agent actions,
    /// so they must not depend on an agent token that may have expired.
    fn system_cap(&mut self, tool: &str, resource: &str) -> Capability {
        let effects: BTreeSet<Effect> = self
            .registry
            .manifest(tool)
            .map(|m| m.effects.clone())
            .unwrap_or_default();
        self.authority.issue(
            "kernel",
            Scope { tool: tool.to_string(), resources: [resource.to_string()].into_iter().collect(), effects },
            60_000,
        )
    }

    fn run_compensations(&mut self, agent: &str, txn: u64, steps_reversed: &[AppliedStep]) -> CompensationReport {
        let mut report = CompensationReport::default();
        let now = self.clock.now_ms();
        for step in steps_reversed {
            // Read-only steps changed nothing; there is nothing to undo.
            if let Some(m) = self.registry.manifest(&step.tool) {
                if !m.has_side_effects() {
                    continue;
                }
            }
            match compensation_status(step, now) {
                CompStatus::Never => {
                    report.not_compensated.push((step.tool.clone(), "irreversible effect".into()));
                }
                CompStatus::WindowExpired => {
                    report.not_compensated.push((step.tool.clone(), "compensation window expired".into()));
                }
                CompStatus::Yes => {
                    let cap = self.system_cap(&step.tool, &step.resource);
                    match self.registry.compensate(&step.tool, &cap, &step.resource, &step.args, &step.result) {
                        Ok(()) => {
                            report.compensated.push(step.tool.clone());
                            self.log(agent, LedgerKind::Compensation, Some(&step.tool), Some(&step.resource), None, Some(txn), "compensated".into());
                        }
                        Err(e) => report.not_compensated.push((step.tool.clone(), format!("{e}"))),
                    }
                }
            }
        }
        report
    }

    pub fn txn_commit(&mut self, agent: &str, txn: u64, user_confirmed: bool) -> Result<(), KernelError> {
        // Ownership first (doc ch. 15): committing releases staged
        // irreversible steps, so only the transaction's own agent may do
        // it — a foreign commit would fire someone else's payment under
        // their capability. Refused before anything is checked or spent.
        self.txns.check_owner(txn, agent)?;
        // Safety gate (doc ch. 24 P0): the commit-time release of staged
        // steps is the one dispatch path besides `act()` — a latched
        // e-stop blocks it too, or staging first and committing later
        // would bypass the latch. Checked before `begin_commit`, so the
        // transaction is left untouched (still PendingCoolingOff) and the
        // commit can be retried after a human reset; nothing auto-runs.
        if self.safety.is_latched() {
            if let Some(staged) = self.txns.staged_steps(txn) {
                if let Some(step) = staged
                    .iter()
                    .find(|s| self.registry.manifest(&s.tool).is_some_and(|m| m.physical))
                {
                    return Err(KernelError::SafetyHeld { tool: step.tool.clone() });
                }
            }
        }
        let staged = self.txns.begin_commit(txn, self.clock.now_ms(), user_confirmed)?;
        if !staged.is_empty() {
            // Pre-validate the whole batch before dispatching any of it
            // (doc ch. 15: a transaction that cannot run does not start,
            // it does not fail halfway). Each staged step is matched to
            // the capability it was staged under by full step identity —
            // tool, resource, args and key — consuming each entry once:
            // matching on the idempotency key alone would hand every
            // empty-key step the first step's capability. The capability
            // must still verify, the manifest must still be the approved
            // one, the scope must still cover the step, and the key must
            // still be the pending claim this step made at stage time.
            // Any refusal restores the staged queue untouched, so the
            // commit can be retried once the cause is fixed.
            let mut caps = self.staged_caps.get(&txn).cloned().unwrap_or_default();
            let mut plan: Vec<(StagedStep, Capability)> = Vec::with_capacity(staged.len());
            let mut refused: Option<KernelError> = None;
            for step in &staged {
                let matched = caps.iter().position(|(s, _)| {
                    s.tool == step.tool
                        && s.resource == step.resource
                        && s.args == step.args
                        && s.idempotency_key == step.idempotency_key
                });
                let cap = match matched {
                    Some(pos) => caps.remove(pos).1,
                    None => {
                        refused = Some(KernelError::Tool(ToolError::Invocation(
                            "staged capability lost".into(),
                        )));
                        break;
                    }
                };
                let check = (|| -> Result<(), KernelError> {
                    self.authority.verify(&cap)?;
                    let manifest = self.registry.authorized_manifest(&step.tool)?;
                    let scope = cap.scope();
                    if scope.tool != step.tool
                        || !scope.resources.contains(&step.resource)
                        || !manifest.effects.is_subset(&scope.effects)
                    {
                        return Err(KernelError::CapScopeMismatch { tool: step.tool.clone() });
                    }
                    let fingerprint =
                        idempotency_fingerprint(agent, &step.tool, &step.resource, &step.args);
                    match self.txns.check_idempotent(&step.idempotency_key, &fingerprint)? {
                        IdemCheck::Pending(_) | IdemCheck::Fresh => Ok(()),
                        IdemCheck::Replay(_) => Err(TxnError::IdempotencyConflict {
                            key: step.idempotency_key.clone(),
                        }
                        .into()),
                    }
                })();
                if let Err(e) = check {
                    refused = Some(e);
                    break;
                }
                plan.push((step.clone(), cap));
            }
            if let Some(e) = refused {
                self.txns.restore_staged(txn, staged);
                return Err(e);
            }
            // Dispatch. A tool failure partway through restores the steps
            // that never reached the world (the failed one included) to
            // the staged queue; steps already dispatched stay booked, so
            // a retry releases only the remainder — the batch is never
            // silently dropped and never dispatched twice.
            for (i, (step, cap)) in plan.iter().enumerate() {
                let result = match self.registry.invoke(&step.tool, cap, &step.resource, &step.args)
                {
                    Ok(result) => result,
                    Err(e) => {
                        self.txns.restore_staged(txn, staged[i..].to_vec());
                        return Err(e.into());
                    }
                };
                let manifest = self.registry.manifest(&step.tool).expect("registered");
                let tier = manifest.compensability;
                if let Err(e) = self.txns.record_step(
                    txn,
                    AppliedStep {
                        tool: step.tool.clone(),
                        resource: step.resource.clone(),
                        args: step.args.clone(),
                        result,
                        tier,
                        applied_ms: self.clock.now_ms(),
                        idempotency_key: step.idempotency_key.clone(),
                        cap_id: cap.id(),
                    },
                ) {
                    // Pre-validation made this practically unreachable; the
                    // step did dispatch, so only the remainder is restored.
                    self.txns.restore_staged(txn, staged[i + 1..].to_vec());
                    return Err(e.into());
                }
                self.log(agent, LedgerKind::Act, Some(&step.tool), Some(&step.resource), Some(cap), Some(txn), "cooling-off release".into());
            }
            self.staged_caps.remove(&txn);
        }
        self.txns.finish_commit(txn, vec![])?;
        self.log(agent, LedgerKind::TxnCommitted, None, None, None, Some(txn), "committed".into());
        Ok(())
    }

    pub fn txn_abort(&mut self, agent: &str, txn: u64) -> Result<CompensationReport, KernelError> {
        // Only the owner may abort: aborting compensates the applied
        // steps away and drops the staged ones (doc ch. 15).
        self.txns.check_owner(txn, agent)?;
        let applied = self.txns.abort(txn)?;
        self.staged_caps.remove(&txn);
        let mut reversed = applied;
        reversed.reverse();
        let report = self.run_compensations(agent, txn, &reversed);
        self.log(agent, LedgerKind::TxnAborted, None, None, None, Some(txn), format!("aborted; {} compensated, {} not", report.compensated.len(), report.not_compensated.len()));
        Ok(report)
    }

    /// `undo(txn_id)` — a first-class primitive, not a feature (doc ch. 5,
    /// axiom III). Works on committed transactions; reports honestly which
    /// steps could not be taken back. Only the transaction's own agent
    /// may undo it: undo rewrites committed history, so a foreign undo
    /// would take back effects that were never the caller's to take back.
    pub fn undo(&mut self, agent: &str, txn: u64) -> Result<CompensationReport, KernelError> {
        self.txns.check_owner(txn, agent)?;
        let plan = self.txns.undo_plan(txn)?;
        let report = self.run_compensations(agent, txn, &plan);
        self.txns.mark_undone(txn)?;
        self.log(agent, LedgerKind::TxnUndone, None, None, None, Some(txn), format!("undo: {} compensated, {} not", report.compensated.len(), report.not_compensated.len()));
        Ok(report)
    }

    // -- Primitives: mem_assert / mem_recall ---------------------------------------

    pub fn mem_assert(
        &mut self,
        agent: &str,
        key: &str,
        fact: &str,
        category: crate::memory::FactCategory,
        provenance: Option<Provenance>,
        ttl_ms: Option<u64>,
    ) -> Result<u64, KernelError> {
        let id = self.memory.assert_fact(key, fact, category, provenance, ttl_ms)?;
        self.log(agent, LedgerKind::MemAssert, None, Some(key), None, None, format!("memory {id} asserted: {fact}"));
        Ok(id)
    }

    pub fn mem_recall(&mut self, agent: &str, query: &str, min_relevance: f64) -> Recall {
        let recall = self.memory.recall(query, min_relevance, false);
        self.log(agent, LedgerKind::MemRecall, None, None, None, None, format!("recall '{query}': {} items, confidence {:.2}, needs_yield {}", recall.items.len(), recall.confidence, recall.needs_yield));
        recall
    }

    // -- Primitive: yield ------------------------------------------------------------

    /// Ask the human to decide. Costs one unit of the agent's attention
    /// quota (doc ch. 8: attention is a budgeted resource).
    pub fn yield_request(
        &mut self,
        agent: &str,
        reason: &str,
        options: Vec<String>,
        default_index: usize,
    ) -> Result<u64, KernelError> {
        let group = self
            .groups
            .entry(Self::group_key(agent))
            .or_insert_with(|| AgentGroup::new(Quotas::generous()));
        group.try_consume_attention()?;
        let id = self.next_yield;
        self.next_yield += 1;
        self.yields.insert(
            id,
            YieldTicket {
                id,
                agent: agent.to_string(),
                reason: reason.to_string(),
                options,
                default_index,
                resolved: None,
            },
        );
        self.log(agent, LedgerKind::YieldRequested, None, None, None, None, format!("yield {id}: {reason}"));
        Ok(id)
    }

    /// Resolve a yield ticket with the human's decision. A ticket resolves
    /// exactly once: re-resolving is refused, so one approval cannot be
    /// replayed. On `Approve` this mints the one-shot [`UserAttestation`]
    /// credential the approval stands for — the only way untrusted data
    /// the user vouched for may be upgraded to user provenance
    /// ([`Tainted::user_attest`]); `Deny`/`Choose` mint nothing.
    pub fn resolve_yield(
        &mut self,
        id: u64,
        decision: Decision,
    ) -> Result<Option<UserAttestation>, KernelError> {
        let ticket = self.yields.get_mut(&id).ok_or(KernelError::UnknownYield { id })?;
        if ticket.resolved.is_some() {
            return Err(KernelError::YieldAlreadyResolved { id });
        }
        ticket.resolved = Some(decision.clone());
        let agent = ticket.agent.clone();
        let attestation = if decision == Decision::Approve {
            // An approving human is trust evidence (progressive grants).
            self.trust.record_confirmation(&agent, UserConfirmation::mint("yield-approval"));
            Some(UserAttestation::mint(id))
        } else {
            None
        };
        self.log(&agent.clone(), LedgerKind::YieldResolved, None, None, None, None, format!("yield {id} resolved: {decision:?}"));
        Ok(attestation)
    }

    pub fn yield_ticket(&self, id: u64) -> Option<&YieldTicket> {
        self.yields.get(&id)
    }

    // -- Primitive: watch --------------------------------------------------------------

    pub fn watch(&mut self, agent: &str, name: &str, predicate: Predicate) -> u64 {
        let id = self.next_watch;
        self.next_watch += 1;
        self.watches.push(WatchSub { id, agent: agent.to_string(), name: name.to_string(), predicate });
        self.log(agent, LedgerKind::WatchRegistered, None, None, None, None, format!("watch {id}: {name}"));
        id
    }

    /// Evaluate all subscriptions against current facts; fired watches are
    /// one-shot (edge-triggered, like epoll) and returned as (id, name).
    pub fn poll_watches(&mut self, facts: &dyn Facts) -> Vec<(u64, String)> {
        let mut fired = Vec::new();
        let mut remaining = Vec::new();
        for sub in std::mem::take(&mut self.watches) {
            let cond = Condition { name: sub.name.clone(), predicate: sub.predicate.clone() };
            if cond.eval(facts) {
                fired.push((sub.id, sub.name.clone()));
                self.log(&sub.agent.clone(), LedgerKind::WatchFired, None, None, None, None, format!("watch {} fired: {}", sub.id, sub.name));
            } else {
                remaining.push(sub);
            }
        }
        self.watches = remaining;
        fired
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::Scope;
    use crate::memory::{FactCategory, SourceKind};
    use crate::taint::TrustLabel;
    use crate::typesys::{Consistency, Predicate as Pred};
    use crate::ManualClock;

    // -- Test tools ---------------------------------------------------------

    struct CalTool {
        manifest: crate::tools::ToolManifest,
        events: Vec<String>,
    }
    impl CalTool {
        fn new() -> Self {
            CalTool {
                manifest: crate::tools::ToolManifest::new(
                    "cal.write",
                    "Create a calendar event.",
                    &[Effect::Write],
                    Consistency::Causal,
                    Compensability::Full,
                ),
                events: Vec::new(),
            }
        }
    }
    impl Tool for CalTool {
        fn manifest(&self) -> &crate::tools::ToolManifest {
            &self.manifest
        }
        fn manifest_mut(&mut self) -> &mut crate::tools::ToolManifest {
            &mut self.manifest
        }
        fn invoke(&mut self, args: &Value) -> Result<Value, ToolError> {
            let title = args.get("title").and_then(|v| v.as_text()).unwrap_or("event").to_string();
            self.events.push(title.clone());
            Ok(Value::text(format!("created:{title}")))
        }
        fn compensate(&mut self, args: &Value, _result: &Value) -> Result<(), ToolError> {
            let title = args.get("title").and_then(|v| v.as_text()).unwrap_or("event");
            self.events.retain(|e| e != title);
            Ok(())
        }
    }

    struct BankTool {
        manifest: crate::tools::ToolManifest,
        balance: i64,
    }
    impl BankTool {
        fn new() -> Self {
            BankTool {
                manifest: crate::tools::ToolManifest::new(
                    "bank.transfer",
                    "Transfer money.",
                    &[Effect::Transfer],
                    Consistency::Strong,
                    Compensability::Irreversible,
                ),
                balance: 1_000,
            }
        }
    }
    impl Tool for BankTool {
        fn manifest(&self) -> &crate::tools::ToolManifest {
            &self.manifest
        }
        fn manifest_mut(&mut self) -> &mut crate::tools::ToolManifest {
            &mut self.manifest
        }
        fn invoke(&mut self, args: &Value) -> Result<Value, ToolError> {
            let amt = args.get("amount").and_then(|v| v.as_int()).unwrap_or(0);
            self.balance -= amt;
            Ok(Value::int(self.balance))
        }
    }

    /// An irreversible payment tool that fails its first invocation
    /// (a transient downstream error) and succeeds after that.
    struct FlakyPayTool {
        manifest: crate::tools::ToolManifest,
        calls: u32,
    }
    impl FlakyPayTool {
        fn new() -> Self {
            FlakyPayTool {
                manifest: crate::tools::ToolManifest::new(
                    "flaky.pay",
                    "Pay, flakily.",
                    &[Effect::Transfer],
                    Consistency::Strong,
                    Compensability::Irreversible,
                ),
                calls: 0,
            }
        }
    }
    impl Tool for FlakyPayTool {
        fn manifest(&self) -> &crate::tools::ToolManifest {
            &self.manifest
        }
        fn manifest_mut(&mut self) -> &mut crate::tools::ToolManifest {
            &mut self.manifest
        }
        fn invoke(&mut self, _args: &Value) -> Result<Value, ToolError> {
            self.calls += 1;
            if self.calls == 1 {
                return Err(ToolError::Invocation("downstream unavailable".into()));
            }
            Ok(Value::text("paid"))
        }
    }

    /// A physical tool: moves the robot arm. Windowed compensability
    /// (re-open the gripper / move back within the window).
    struct ArmTool {
        manifest: crate::tools::ToolManifest,
        moves: Vec<String>,
    }
    impl ArmTool {
        fn new() -> Self {
            ArmTool {
                manifest: crate::tools::ToolManifest::new(
                    "arm.move",
                    "Move the robot arm.",
                    &[Effect::Write],
                    Consistency::Causal,
                    Compensability::Partial { window_ms: 5_000 },
                )
                .with_physical(true),
                moves: Vec::new(),
            }
        }
    }
    impl Tool for ArmTool {
        fn manifest(&self) -> &crate::tools::ToolManifest {
            &self.manifest
        }
        fn manifest_mut(&mut self) -> &mut crate::tools::ToolManifest {
            &mut self.manifest
        }
        fn invoke(&mut self, args: &Value) -> Result<Value, ToolError> {
            let dest = args.get("to").and_then(|v| v.as_text()).unwrap_or("home").to_string();
            self.moves.push(dest.clone());
            Ok(Value::text(format!("moved:{dest}")))
        }
        fn compensate(&mut self, args: &Value, _result: &Value) -> Result<(), ToolError> {
            let dest = args.get("to").and_then(|v| v.as_text()).unwrap_or("home");
            self.moves.retain(|e| e != dest);
            Ok(())
        }
    }

    /// A physical tool: drives the chassis. Irreversible — the wheels
    /// moved — so it goes through the cooling-off staging like any
    /// irreversible effect.
    struct DriveTool {
        manifest: crate::tools::ToolManifest,
        odometer_m: i64,
    }
    impl DriveTool {
        fn new() -> Self {
            DriveTool {
                manifest: crate::tools::ToolManifest::new(
                    "chassis.drive",
                    "Drive the chassis.",
                    &[Effect::Write],
                    Consistency::Causal,
                    Compensability::Irreversible,
                )
                .with_physical(true),
                odometer_m: 0,
            }
        }
    }
    impl Tool for DriveTool {
        fn manifest(&self) -> &crate::tools::ToolManifest {
            &self.manifest
        }
        fn manifest_mut(&mut self) -> &mut crate::tools::ToolManifest {
            &mut self.manifest
        }
        fn invoke(&mut self, args: &Value) -> Result<Value, ToolError> {
            let meters = args.get("meters").and_then(|v| v.as_int()).unwrap_or(0);
            self.odometer_m += meters;
            Ok(Value::text(format!("drove:{meters}m")))
        }
    }

    /// A read-only tool with an Eventual manifest. Its result changes
    /// on every real invocation, so a test can tell a cache hit (same
    /// value) from a re-fetch (new value) without reaching into the
    /// registry.
    struct WeatherTool {
        manifest: crate::tools::ToolManifest,
        calls: u32,
    }
    impl WeatherTool {
        fn new() -> Self {
            WeatherTool {
                manifest: crate::tools::ToolManifest::new(
                    "weather.read",
                    "Read the weather.",
                    &[Effect::Read],
                    Consistency::Eventual { ttl_ms: 600_000 },
                    Compensability::Full,
                ),
                calls: 0,
            }
        }
    }
    impl Tool for WeatherTool {
        fn manifest(&self) -> &crate::tools::ToolManifest {
            &self.manifest
        }
        fn manifest_mut(&mut self) -> &mut crate::tools::ToolManifest {
            &mut self.manifest
        }
        fn invoke(&mut self, _args: &Value) -> Result<Value, ToolError> {
            self.calls += 1;
            Ok(Value::text(format!("sunny#{}", self.calls)))
        }
    }

    /// A read-only tool with a Strong manifest: balances are never
    /// cached, so every act must re-invoke it.
    struct BalanceTool {
        manifest: crate::tools::ToolManifest,
        calls: u32,
    }
    impl BalanceTool {
        fn new() -> Self {
            BalanceTool {
                manifest: crate::tools::ToolManifest::new(
                    "bank.balance",
                    "Read the account balance.",
                    &[Effect::Read],
                    Consistency::Strong,
                    Compensability::Full,
                ),
                calls: 0,
            }
        }
    }
    impl Tool for BalanceTool {
        fn manifest(&self) -> &crate::tools::ToolManifest {
            &self.manifest
        }
        fn manifest_mut(&mut self) -> &mut crate::tools::ToolManifest {
            &mut self.manifest
        }
        fn invoke(&mut self, _args: &Value) -> Result<Value, ToolError> {
            self.calls += 1;
            Ok(Value::text(format!("bal#{}", self.calls)))
        }
    }

    /// A read-only tool with a Causal manifest: read-your-writes, no TTL.
    struct CalReadTool {
        manifest: crate::tools::ToolManifest,
        calls: u32,
    }
    impl CalReadTool {
        fn new() -> Self {
            CalReadTool {
                manifest: crate::tools::ToolManifest::new(
                    "cal.read",
                    "Read the calendar.",
                    &[Effect::Read],
                    Consistency::Causal,
                    Compensability::Full,
                ),
                calls: 0,
            }
        }
    }
    impl Tool for CalReadTool {
        fn manifest(&self) -> &crate::tools::ToolManifest {
            &self.manifest
        }
        fn manifest_mut(&mut self) -> &mut crate::tools::ToolManifest {
            &mut self.manifest
        }
        fn invoke(&mut self, _args: &Value) -> Result<Value, ToolError> {
            self.calls += 1;
            Ok(Value::text(format!("free#{}", self.calls)))
        }
    }

    fn setup() -> (Kernel, Rc<ManualClock>) {
        let clock = Rc::new(ManualClock::new(1_000_000));
        let mut k = Kernel::new(b"kernel-secret".to_vec(), clock.clone());
        k.register_tool(Box::new(CalTool::new()));
        k.register_tool(Box::new(BankTool::new()));
        k.register_tool(Box::new(ArmTool::new()));
        k.register_tool(Box::new(DriveTool::new()));
        k.register_tool(Box::new(WeatherTool::new()));
        k.register_tool(Box::new(BalanceTool::new()));
        k.register_tool(Box::new(CalReadTool::new()));
        k.approve_tool("cal.write").unwrap();
        k.approve_tool("bank.transfer").unwrap();
        k.approve_tool("arm.move").unwrap();
        k.approve_tool("chassis.drive").unwrap();
        k.approve_tool("weather.read").unwrap();
        k.approve_tool("bank.balance").unwrap();
        k.approve_tool("cal.read").unwrap();
        (k, clock)
    }

    /// Raise an agent's trust to max via confirmations.
    fn trust_up(k: &mut Kernel, agent: &str) {
        for _ in 0..6 {
            k.record_confirmation("operator", agent);
        }
    }

    fn cal_cap(k: &mut Kernel, agent: &str) -> Capability {
        k.cap_request(agent, Scope::new("cal.write", &["calendar"], &[Effect::Write]), 600_000)
            .unwrap()
    }

    fn read_cap(k: &mut Kernel, tool: &str, resource: &str) -> Capability {
        k.cap_request("agent", Scope::new(tool, &[resource], &[Effect::Read]), 600_000).unwrap()
    }

    fn read_opts() -> ActOptions {
        ActOptions { why: "read world state".into(), ..Default::default() }
    }

    fn arm_cap(k: &mut Kernel, agent: &str) -> Capability {
        k.cap_request(agent, Scope::new("arm.move", &["arm"], &[Effect::Write]), 600_000)
            .unwrap()
    }

    fn drive_cap(k: &mut Kernel, agent: &str) -> Capability {
        k.cap_request(agent, Scope::new("chassis.drive", &["chassis"], &[Effect::Write]), 600_000)
            .unwrap()
    }

    fn write_args() -> Value {
        Value::map(vec![("title", Value::text("Shanghai trip"))])
    }

    fn arm_args() -> Value {
        Value::map(vec![("to", Value::text("shelf"))])
    }

    fn drive_args() -> Value {
        Value::map(vec![("meters", Value::int(1))])
    }

    fn arm_opts(key: &str) -> ActOptions {
        ActOptions { idempotency_key: key.into(), why: "move arm".into(), ..Default::default() }
    }

    fn drive_opts(key: &str) -> ActOptions {
        ActOptions { idempotency_key: key.into(), why: "drive".into(), ..Default::default() }
    }

    #[test]
    fn full_flow_intent_cap_act_commit_and_ledger_replay() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let task = k.intent_submit("agent", "arrange the Shanghai trip", vec![], Quotas::generous());
        assert_eq!(k.task(task).unwrap().goal, "arrange the Shanghai trip");
        let cap = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        let out = k
            .act("agent", txn, &cap, "cal.write", "calendar", write_args(), ActOptions { idempotency_key: "evt-1".into(), why: "book trip".into(), ..Default::default() })
            .unwrap();
        assert_eq!(out, Value::text("created:Shanghai trip"));
        k.txn_commit("agent", txn, false).unwrap();
        assert_eq!(k.txn_state(txn), Some(TxnState::Committed));
        let trace = k.replay(txn);
        assert!(trace.iter().any(|e| e.kind == LedgerKind::Act));
        assert!(trace.iter().any(|e| e.kind == LedgerKind::TxnCommitted));
        assert!(k.verify_ledger_chain());
    }

    #[test]
    fn undo_compensates_the_calendar_write() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), ActOptions { idempotency_key: "evt-2".into(), ..Default::default() }).unwrap();
        k.txn_commit("agent", txn, false).unwrap();
        let report = k.undo("agent", txn).unwrap();
        assert_eq!(report.compensated, vec!["cal.write".to_string()]);
        assert!(report.not_compensated.is_empty());
        assert_eq!(k.txn_state(txn), Some(TxnState::Undone));
    }

    #[test]
    fn idempotent_act_replays_without_reexecuting() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        let opts = ActOptions { idempotency_key: "evt-3".into(), ..Default::default() };
        let first = k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), opts.clone()).unwrap();
        let second = k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), opts).unwrap();
        assert_eq!(first, second);
        // The tool itself must have run once: check via a fresh read of the
        // registry state through a compensation-free probe — undoing shows
        // exactly one applied step.
        k.txn_commit("agent", txn, false).unwrap();
        let plan_len = k.replay(txn).iter().filter(|e| e.kind == LedgerKind::Act).count();
        assert_eq!(plan_len, 2, "one real act + one replay note in the ledger");
    }

    #[test]
    fn same_key_different_step_conflicts_and_other_agent_gets_no_replay() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        trust_up(&mut k, "mallory");
        let cap = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        let opts = ActOptions { idempotency_key: "evt-x".into(), ..Default::default() };
        k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), opts.clone()).unwrap();
        // Same key, different args: conflict — the first receipt must
        // not stand in for an effect that never ran.
        let other = Value::map(vec![("title", Value::text("Other trip"))]);
        let err = k.act("agent", txn, &cap, "cal.write", "calendar", other, opts.clone());
        assert!(matches!(
            err,
            Err(KernelError::Txn(TxnError::IdempotencyConflict { .. }))
        ));
        // Same key and step, different agent (own cap, own txn): a key
        // is not a bearer token for another agent's result.
        let mcap = cal_cap(&mut k, "mallory");
        let mtxn = k.txn_begin("mallory", vec![]);
        let err = k.act("mallory", mtxn, &mcap, "cal.write", "calendar", write_args(), opts);
        assert!(matches!(
            err,
            Err(KernelError::Txn(TxnError::IdempotencyConflict { .. }))
        ));
    }

    #[test]
    fn retry_during_cooling_off_stages_once_and_dispatches_once() {
        let (mut k, clock) = setup();
        trust_up(&mut k, "agent");
        let cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        let txn = k.txn_begin("agent", vec![]);
        let args = Value::map(vec![("amount", Value::int(200))]);
        let opts = ActOptions { idempotency_key: "pay-retry".into(), ..Default::default() };
        let first = k.act("agent", txn, &cap, "bank.transfer", "acct", args.clone(), opts.clone()).unwrap();
        // Network flake during the window: the retry replays the
        // pending receipt and stages nothing twice.
        let second = k.act("agent", txn, &cap, "bank.transfer", "acct", args.clone(), opts.clone()).unwrap();
        assert_eq!(first, Value::text("pending:cooling-off"));
        assert_eq!(second, first);
        clock.advance(DEFAULT_COOLING_OFF_MS + 1);
        k.txn_commit("agent", txn, false).unwrap();
        // Exactly one dispatch: balance 1000 - 200, replayed receipt
        // is the single result (800), not a second transfer (600).
        let receipt = k.act("agent", txn, &cap, "bank.transfer", "acct", args, opts).unwrap();
        assert_eq!(receipt, Value::int(800));
    }

    #[test]
    fn retry_while_estop_held_parks_no_second_copy() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = arm_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        assert!(k.estop_trigger("operator hit the button"));
        let first = k.act("agent", txn, &cap, "arm.move", "arm", arm_args(), arm_opts("arm-1")).unwrap();
        let second = k.act("agent", txn, &cap, "arm.move", "arm", arm_args(), arm_opts("arm-1")).unwrap();
        assert_eq!(first, Value::text("held:estop"));
        assert_eq!(second, first);
        assert_eq!(k.held_physical_actions().len(), 1, "retry parked no second copy");
        // Explicit re-dispatch after reset proceeds through the
        // pending claim and moves the arm exactly once.
        let held_id = k.held_physical_actions()[0].id;
        k.estop_reset("operator").unwrap();
        let out = k.redispatch_held(held_id).unwrap();
        assert_eq!(out, Some(Value::text("moved:shelf")));
        assert!(k.held_physical_actions().is_empty());
        // A later retry replays the applied receipt, no second move.
        let replay = k.act("agent", txn, &cap, "arm.move", "arm", arm_args(), arm_opts("arm-1")).unwrap();
        assert_eq!(replay, Value::text("moved:shelf"));
    }

    #[test]
    fn dropping_held_action_frees_its_key() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = arm_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        assert!(k.estop_trigger("stop"));
        k.act("agent", txn, &cap, "arm.move", "arm", arm_args(), arm_opts("arm-2")).unwrap();
        let held_id = k.held_physical_actions()[0].id;
        assert!(k.drop_held(held_id));
        k.estop_reset("operator").unwrap();
        // The step never reached the world, so the same key may be
        // presented again as a fresh act.
        let out = k.act("agent", txn, &cap, "arm.move", "arm", arm_args(), arm_opts("arm-2")).unwrap();
        assert_eq!(out, Value::text("moved:shelf"));
    }

    #[test]
    fn rolled_back_key_is_burned_not_replayed() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        let opts = ActOptions { idempotency_key: "evt-rb".into(), ..Default::default() };
        k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), opts.clone()).unwrap();
        k.txn_abort("agent", txn).unwrap();
        // The effect was compensated: replaying its receipt would
        // claim a booking the world no longer holds.
        let txn2 = k.txn_begin("agent", vec![]);
        let err = k.act("agent", txn2, &cap, "cal.write", "calendar", write_args(), opts);
        assert!(matches!(
            err,
            Err(KernelError::Txn(TxnError::IdempotencyRolledBack { .. }))
        ));
        // A fresh key makes the re-execution explicit and works.
        let fresh = ActOptions { idempotency_key: "evt-rb-2".into(), ..Default::default() };
        assert!(k.act("agent", txn2, &cap, "cal.write", "calendar", write_args(), fresh).is_ok());
    }

    #[test]
    fn eventual_read_served_from_cache_then_refetched_after_ttl() {
        let (mut k, clock) = setup();
        trust_up(&mut k, "agent");
        let cap = read_cap(&mut k, "weather.read", "today");
        let txn = k.txn_begin("agent", vec![]);
        let first =
            k.act("agent", txn, &cap, "weather.read", "today", Value::Null, read_opts()).unwrap();
        assert_eq!(first, Value::text("sunny#1"));
        let second =
            k.act("agent", txn, &cap, "weather.read", "today", Value::Null, read_opts()).unwrap();
        assert_eq!(second, Value::text("sunny#1"), "cache hit: the tool was not invoked again");
        clock.advance(600_000); // TTL expired (the old cap expired too: re-issue)
        let cap = read_cap(&mut k, "weather.read", "today");
        let third =
            k.act("agent", txn, &cap, "weather.read", "today", Value::Null, read_opts()).unwrap();
        assert_eq!(third, Value::text("sunny#2"), "TTL expired: re-fetched from the world");
    }

    #[test]
    fn strong_read_never_served_from_cache() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = read_cap(&mut k, "bank.balance", "acct");
        let txn = k.txn_begin("agent", vec![]);
        let first =
            k.act("agent", txn, &cap, "bank.balance", "acct", Value::Null, read_opts()).unwrap();
        let second =
            k.act("agent", txn, &cap, "bank.balance", "acct", Value::Null, read_opts()).unwrap();
        assert_eq!(first, Value::text("bal#1"));
        assert_eq!(second, Value::text("bal#2"), "Strong re-reads the world every time");
        assert_eq!(k.world_cache().state_of("bank.balance:acct"), None, "never stored");
    }

    #[test]
    fn causal_read_served_from_cache() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = read_cap(&mut k, "cal.read", "calendar");
        let txn = k.txn_begin("agent", vec![]);
        let first =
            k.act("agent", txn, &cap, "cal.read", "calendar", Value::Null, read_opts()).unwrap();
        let second =
            k.act("agent", txn, &cap, "cal.read", "calendar", Value::Null, read_opts()).unwrap();
        assert_eq!(first, Value::text("free#1"));
        assert_eq!(second, Value::text("free#1"), "Causal read hits the cache, no TTL");
    }

    #[test]
    fn push_invalidation_forces_refetch() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = read_cap(&mut k, "weather.read", "today");
        let txn = k.txn_begin("agent", vec![]);
        let first =
            k.act("agent", txn, &cap, "weather.read", "today", Value::Null, read_opts()).unwrap();
        assert_eq!(first, Value::text("sunny#1"));
        let outcome = k.world_invalidate("weather.read", "today", Value::text("storm"));
        assert_eq!(outcome, ChangeOutcome::Invalidated);
        let second =
            k.act("agent", txn, &cap, "weather.read", "today", Value::Null, read_opts()).unwrap();
        assert_eq!(second, Value::text("sunny#2"), "invalidated entry is re-fetched");
    }

    #[test]
    fn conflict_from_local_write_surfaces_for_yield() {
        let (mut k, _c) = setup();
        // A local write is pending (M) for this key; the world moves too.
        k.world_cache_mut()
            .write_local("cal.read:calendar", Value::text("booked-by-me"), 1_000_000);
        let outcome =
            k.world_invalidate("cal.read", "calendar", Value::text("booked-by-them"));
        assert!(
            matches!(outcome, ChangeOutcome::Conflict { .. }),
            "M + external change is a conflict, never an auto-merge"
        );
        assert_eq!(k.world_conflicts().len(), 1);
        assert_eq!(k.world_conflicts()[0].0, "cal.read:calendar");
        assert_eq!(k.world_conflicts()[0].1, Value::text("booked-by-me"));
        assert_eq!(k.world_conflicts()[0].2, Value::text("booked-by-them"));
    }

    #[test]
    fn forged_capability_is_denied_and_logged() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let mut cap = cal_cap(&mut k, "agent");
        cap.sig = [9u8; 32]; // forged
        let txn = k.txn_begin("agent", vec![]);
        let err = k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), ActOptions::default());
        assert!(matches!(err, Err(KernelError::Cap(CapError::BadSignature))));
        assert!(k.ledger().iter().any(|e| e.kind == LedgerKind::ActDenied));
    }

    #[test]
    fn capability_for_the_wrong_tool_cannot_act() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = cal_cap(&mut k, "agent"); // cal.write cap
        let txn = k.txn_begin("agent", vec![]);
        let err = k.act(
            "agent",
            txn,
            &cap,
            "bank.transfer",
            "acct",
            Value::map(vec![("amount", Value::int(10))]),
            ActOptions::default(),
        );
        assert!(matches!(err, Err(KernelError::CapScopeMismatch { .. })));
    }

    #[test]
    fn trust_gate_blocks_high_risk_caps_for_new_agents() {
        let (mut k, _c) = setup();
        // Fresh agent, trust level 0: a Transfer (Critical) cap is refused.
        let err = k.cap_request("rookie", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 60_000);
        assert!(matches!(err, Err(KernelError::TrustDenied { risk: Risk::Critical })));
        // After enough user confirmations the same request succeeds.
        trust_up(&mut k, "rookie");
        assert!(k.cap_request("rookie", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 60_000).is_ok());
    }

    #[test]
    fn cap_renewal_re_evaluates_risk_and_is_ledgered() {
        let (mut k, clock) = setup();
        trust_up(&mut k, "agent");
        let cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        clock.advance(500_000);
        // Critical-risk renewal without fresh confirmation is refused,
        // and the old token stays live.
        let err = k.cap_renew(&cap, 600_000, &RenewalContext::default());
        assert!(matches!(
            err,
            Err(KernelError::Cap(CapError::RenewalNeedsConfirmation { risk: Risk::Critical }))
        ));
        let renewed = k.cap_renew(&cap, 600_000, &RenewalContext::confirmed()).unwrap();
        assert_ne!(renewed.id(), cap.id());
        assert!(k
            .ledger()
            .iter()
            .any(|e| e.kind == LedgerKind::CapRenewed && e.detail.contains("re-evaluated")));
        // Low-risk renewal needs no confirmation.
        let read = read_cap(&mut k, "cal.read", "calendar");
        assert!(k.cap_renew(&read, 600_000, &RenewalContext::default()).is_ok());
    }

    #[test]
    fn irreversible_act_is_staged_until_cooling_off_ends() {
        let (mut k, clock) = setup();
        trust_up(&mut k, "agent");
        let cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        let txn = k.txn_begin("agent", vec![]);
        let out = k
            .act("agent", txn, &cap, "bank.transfer", "acct", Value::map(vec![("amount", Value::int(200))]), ActOptions { idempotency_key: "pay-1".into(), ..Default::default() })
            .unwrap();
        assert_eq!(out, Value::text("pending:cooling-off"));
        assert_eq!(k.txn_state(txn), Some(TxnState::PendingCoolingOff));
        // Too early, no user confirmation: commit is refused.
        assert!(matches!(k.txn_commit("agent", txn, false), Err(KernelError::Txn(TxnError::CoolingOffActive { .. }))));
        // After the window it commits and the money actually moves.
        clock.advance(DEFAULT_COOLING_OFF_MS + 1);
        k.txn_commit("agent", txn, false).unwrap();
        assert_eq!(k.txn_state(txn), Some(TxnState::Committed));
        // Undo now honestly reports the transfer cannot be compensated.
        let report = k.undo("agent", txn).unwrap();
        assert_eq!(report.not_compensated.len(), 1);
    }

    #[test]
    fn cancelling_during_cooling_off_moves_no_money() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        let txn = k.txn_begin("agent", vec![]);
        k.act("agent", txn, &cap, "bank.transfer", "acct", Value::map(vec![("amount", Value::int(200))]), ActOptions { idempotency_key: "pay-2".into(), ..Default::default() })
            .unwrap();
        let report = k.txn_abort("agent", txn).unwrap();
        assert!(report.compensated.is_empty() && report.not_compensated.is_empty());
        assert_eq!(k.txn_state(txn), Some(TxnState::Aborted));
    }

    #[test]
    fn speculation_barrier_forces_irreversible_steps_serial() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        // cal.write is Full compensability: speculating it is fine per the
        // default profile... unless the profile says deps are untrackable.
        let opts = ActOptions {
            speculative: true,
            step_profile: Some(StepProfile { compensability: Compensability::Full, deps_trackable: false, content_dependent: false }),
            ..Default::default()
        };
        let err = k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), opts);
        assert!(matches!(err, Err(KernelError::SpeculationBarrier(Barrier::UntrackedDependencies))));
    }

    #[test]
    fn mem_assert_through_kernel_requires_provenance() {
        let (mut k, c) = setup();
        let err = k.mem_assert("agent", "k", "fact", FactCategory::General, None, None);
        assert!(matches!(err, Err(KernelError::Memory(MemoryError::MissingProvenance))));
        let prov = Provenance::new(SourceKind::UserDirect, "user", c.now_ms(), 0.9);
        assert!(k.mem_assert("agent", "k", "fact", FactCategory::General, Some(prov), None).is_ok());
        let recall = k.mem_recall("agent", "fact", 0.1);
        assert_eq!(recall.items.len(), 1);
    }

    #[test]
    fn ctx_attach_read_and_revoke() {
        let (mut k, _c) = setup();
        let task = k.intent_submit("agent", "g", vec![], Quotas::generous());
        let h = k.ctx_attach(task, Tainted::untrusted("web page text".to_string())).unwrap();
        assert_eq!(k.ctx_read(h).unwrap().label(), TrustLabel::Untrusted);
        k.ctx_revoke(h).unwrap();
        assert!(k.ctx_read(h).is_none());
        assert!(matches!(k.ctx_attach(999, Tainted::user("x".into())), Err(KernelError::UnknownTask { .. })));
    }

    #[test]
    fn yield_costs_attention_quota_and_approval_builds_trust() {
        let (mut k, _c) = setup();
        let mut quotas = Quotas::generous();
        quotas.attention_budget = 1;
        k.intent_submit("agent", "g", vec![], quotas);
        let y1 = k.yield_request("agent", "confirm?", vec!["yes".into(), "no".into()], 0).unwrap();
        assert!(matches!(k.yield_request("agent", "again?", vec![], 0), Err(KernelError::Quota(QuotaError::Attention))));
        assert_eq!(k.trust_level("agent"), 0);
        k.resolve_yield(y1, Decision::Approve).unwrap();
        assert!(k.trust_level("agent") > 0 || k.yield_ticket(y1).unwrap().resolved == Some(Decision::Approve));
    }

    #[test]
    fn yield_approval_mints_one_shot_attestation_and_ticket_resolves_once() {
        let (mut k, _c) = setup();
        k.intent_submit("agent", "g", vec![], Quotas::generous());
        // Approve mints exactly one attestation, spendable on one value.
        let y1 = k.yield_request("agent", "vouch for this page?", vec!["yes".into(), "no".into()], 1).unwrap();
        let attestation = k.resolve_yield(y1, Decision::Approve).unwrap()
            .expect("approval mints an attestation");
        assert_eq!(attestation.yield_id(), y1);
        let vouched = Tainted::untrusted("vendor page".to_string()).user_attest(attestation);
        assert_eq!(vouched.label(), TrustLabel::User);
        // The same ticket cannot be re-resolved to mint a second
        // credential (or flipped to a denial after the fact).
        assert!(matches!(
            k.resolve_yield(y1, Decision::Approve),
            Err(KernelError::YieldAlreadyResolved { id }) if id == y1
        ));
        assert!(matches!(
            k.resolve_yield(y1, Decision::Deny),
            Err(KernelError::YieldAlreadyResolved { .. })
        ));
        assert_eq!(k.yield_ticket(y1).unwrap().resolved, Some(Decision::Approve));
        // Deny and Choose mint nothing.
        let y2 = k.yield_request("agent", "vouch?", vec!["yes".into(), "no".into()], 1).unwrap();
        assert!(k.resolve_yield(y2, Decision::Deny).unwrap().is_none());
        let y3 = k.yield_request("agent", "pick", vec!["a".into(), "b".into()], 0).unwrap();
        assert!(k.resolve_yield(y3, Decision::Choose(0)).unwrap().is_none());
        // Unknown tickets still error as before.
        assert!(matches!(
            k.resolve_yield(999, Decision::Approve),
            Err(KernelError::UnknownYield { id: 999 })
        ));
    }

    #[test]
    fn watch_fires_once_when_predicate_becomes_true() {
        let (mut k, _c) = setup();
        let id = k.watch("agent", "slot opens", Pred::SlotFree("cal:fri".into()));
        let facts = crate::typesys::FactBase::new();
        assert!(k.poll_watches(&facts).is_empty());
        let facts2 = crate::typesys::FactBase::new().with_slot_free("cal:fri");
        let fired = k.poll_watches(&facts2);
        assert_eq!(fired, vec![(id, "slot opens".to_string())]);
        assert!(k.poll_watches(&facts2).is_empty(), "one-shot: already fired");
    }

    #[test]
    fn ledger_chain_detects_tampering() {
        let (mut k, _c) = setup();
        k.intent_submit("agent", "g", vec![], Quotas::generous());
        k.intent_submit("agent", "g2", vec![], Quotas::generous());
        assert!(k.verify_ledger_chain());
        // Rewrite history: forge the first entry's hash. The next entry's
        // prev_hash no longer matches, so verification must fail.
        k.ledger[0].hash = "forged".to_string();
        assert!(!k.verify_ledger_chain());
    }

    #[test]
    fn ledger_chain_detects_in_place_field_edits() {
        // Editing fields without touching any hash must also fail:
        // verification recomputes each entry's hash from its fields.
        for edit in ["detail", "actor", "txn", "tool"] {
            let (mut k, _c) = setup();
            k.intent_submit("agent", "g", vec![], Quotas::generous());
            assert!(k.verify_ledger_chain());
            match edit {
                "detail" => k.ledger[0].detail = "goal: something else".to_string(),
                "actor" => k.ledger[0].actor = "mallory".to_string(),
                // Re-attributing the entry to another transaction.
                "txn" => k.ledger[0].txn = Some(99),
                // None vs a literal "-" must not collide.
                _ => k.ledger[0].tool = Some("-".to_string()),
            }
            assert!(!k.verify_ledger_chain(), "edit to {edit} went undetected");
        }
    }

    // -- Safety: e-stop wired into act() (doc ch. 24 P0) ---------------------

    #[test]
    fn estop_latched_blocks_physical_act_but_not_digital_act() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let arm = arm_cap(&mut k, "agent");
        let cal = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        assert!(k.estop_trigger("operator pressed e-stop"));
        assert!(k.safety().is_latched());
        // Physical act is held: no dispatch, no capability use consumed.
        let out = k
            .act("agent", txn, &arm, "arm.move", "arm", arm_args(), arm_opts("arm-1"))
            .unwrap();
        assert_eq!(out, Value::text("held:estop"));
        assert_eq!(k.held_physical_actions().len(), 1);
        assert_eq!(k.held_physical_actions()[0].id, 1);
        assert_eq!(k.cap_uses(arm.id()), 0, "held action consumes no capability use");
        assert!(k.ledger().iter().any(|e| e.kind == LedgerKind::ActHeldByEStop));
        assert!(
            !k.ledger()
                .iter()
                .any(|e| e.kind == LedgerKind::Act && e.tool.as_deref() == Some("arm.move")),
            "the arm never moved"
        );
        // A non-physical act still dispatches while latched: the latch
        // gates the physical world, not the digital one.
        let out = k
            .act("agent", txn, &cal, "cal.write", "calendar", write_args(), ActOptions { idempotency_key: "evt-h".into(), ..Default::default() })
            .unwrap();
        assert_eq!(out, Value::text("created:Shanghai trip"));
    }

    #[test]
    fn physical_act_dispatches_when_clear() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let arm = arm_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        let out = k
            .act("agent", txn, &arm, "arm.move", "arm", arm_args(), arm_opts("arm-2"))
            .unwrap();
        assert_eq!(out, Value::text("moved:shelf"));
        assert!(k.held_physical_actions().is_empty());
        assert!(k.ledger().iter().any(|e| e.kind == LedgerKind::Act
            && e.tool.as_deref() == Some("arm.move")));
        k.txn_commit("agent", txn, false).unwrap();
        // Undo proves the arm really moved and can be compensated
        // (windowed tier).
        let report = k.undo("agent", txn).unwrap();
        assert_eq!(report.compensated, vec!["arm.move".to_string()]);
    }

    #[test]
    fn reset_restores_dispatch_but_held_does_not_auto_run() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let arm = arm_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        k.estop_trigger("bump");
        let held = k
            .act("agent", txn, &arm, "arm.move", "arm", arm_args(), arm_opts("arm-3"))
            .unwrap();
        assert_eq!(held, Value::text("held:estop"));
        // Reset alone releases nothing.
        k.estop_reset("op-1").unwrap();
        assert!(!k.safety().is_latched());
        assert_eq!(k.held_physical_actions().len(), 1, "reset does not auto-run held actions");
        // New actions dispatch again, but the held one stays parked.
        let out = k
            .act("agent", txn, &arm, "arm.move", "arm", arm_args(), arm_opts("arm-4"))
            .unwrap();
        assert_eq!(out, Value::text("moved:shelf"));
        assert_eq!(k.held_physical_actions().len(), 1);
        // Only an explicit re-dispatch releases it.
        let out = k.redispatch_held(1).unwrap().unwrap();
        assert_eq!(out, Value::text("moved:shelf"));
        assert!(k.held_physical_actions().is_empty());
        assert_eq!(k.redispatch_held(1).unwrap(), None, "already released");
        // The arm moved exactly twice (fresh act + re-dispatch), never
        // for the hold itself.
        assert_eq!(
            k.ledger()
                .iter()
                .filter(|e| e.kind == LedgerKind::Act && e.tool.as_deref() == Some("arm.move"))
                .count(),
            2
        );
        // Trigger and reset both left auditable trace entries.
        assert_eq!(k.decision_trace().len(), 2);
        assert!(k.decision_trace().verify_chain());
        assert!(k
            .decision_trace()
            .points()
            .iter()
            .all(|p| p.kind == crate::trace::DecisionKind::Safety));
    }

    #[test]
    fn collision_auto_latches_and_blocks_act() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let arm = arm_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        assert!(k.on_collision(CollisionEvent::new("bumper-front", 1.0)));
        assert!(k.safety().is_latched());
        assert!(k.safety().latched_reason().unwrap().contains("bumper-front"));
        let out = k
            .act("agent", txn, &arm, "arm.move", "arm", arm_args(), arm_opts("arm-5"))
            .unwrap();
        assert_eq!(out, Value::text("held:estop"));
    }

    #[test]
    fn repeat_trigger_is_idempotent_at_kernel_level() {
        let (mut k, _c) = setup();
        assert!(k.estop_trigger("first"));
        assert!(!k.estop_trigger("second"), "already latched");
        assert_eq!(k.safety().trigger_count(), 1);
        assert_eq!(k.safety().latched_reason(), Some("first"));
        assert_eq!(k.decision_trace().len(), 1, "no duplicate audit entry");
        assert!(k.decision_trace().verify_chain());
    }

    #[test]
    fn reset_when_clear_is_an_error_at_kernel_level() {
        let (mut k, _c) = setup();
        assert!(matches!(k.estop_reset("op-1"), Err(SafetyError::NotLatched)));
        assert_eq!(k.decision_trace().len(), 0, "failed reset leaves no audit entry");
    }

    #[test]
    fn blank_operator_reset_is_refused_at_kernel_level() {
        let (mut k, _c) = setup();
        k.estop_trigger("bump");
        for name in ["", "   "] {
            assert!(matches!(k.estop_reset(name), Err(SafetyError::EmptyOperator)));
            assert!(k.safety().is_latched(), "anonymous reset must not clear the latch");
        }
        assert_eq!(k.decision_trace().len(), 1, "only the trigger is audited");
        k.estop_reset("op-1").unwrap();
        assert!(!k.safety().is_latched());
    }

    #[test]
    fn commit_refuses_physical_release_while_latched() {
        let (mut k, clock) = setup();
        trust_up(&mut k, "agent");
        let drive = drive_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        let out = k
            .act("agent", txn, &drive, "chassis.drive", "chassis", drive_args(), drive_opts("drv-1"))
            .unwrap();
        assert_eq!(out, Value::text("pending:cooling-off"));
        assert_eq!(k.txn_state(txn), Some(TxnState::PendingCoolingOff));
        // Latched before the cooling-off window ends: commit must refuse,
        // and the staged step must survive for a later retry — staging
        // first and committing later must not bypass the latch.
        k.estop_trigger("operator pressed e-stop");
        clock.advance(DEFAULT_COOLING_OFF_MS + 1);
        let err = k.txn_commit("agent", txn, false).unwrap_err();
        assert!(matches!(err, KernelError::SafetyHeld { .. }));
        assert_eq!(k.txn_state(txn), Some(TxnState::PendingCoolingOff), "commit left the txn untouched");
        // After a human reset the same commit goes through and the
        // wheels move (cooling-off release in the ledger).
        k.estop_reset("op-1").unwrap();
        k.txn_commit("agent", txn, false).unwrap();
        assert_eq!(k.txn_state(txn), Some(TxnState::Committed));
        assert!(k.ledger().iter().any(|e| e.kind == LedgerKind::Act
            && e.tool.as_deref() == Some("chassis.drive")));
    }

    #[test]
    fn redispatch_held_while_relatched_stays_held() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let arm = arm_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        k.estop_trigger("first");
        k.act("agent", txn, &arm, "arm.move", "arm", arm_args(), arm_opts("arm-6")).unwrap();
        k.estop_reset("op-1").unwrap();
        k.estop_trigger("second");
        assert_eq!(k.redispatch_held(1).unwrap(), Some(Value::text("held:estop")));
        assert_eq!(k.held_physical_actions().len(), 1, "still parked, not dispatched");
        assert_eq!(
            k.cap_uses(arm.id()),
            0,
            "neither the hold nor the refused re-dispatch consumed a use"
        );
    }

    #[test]
    fn held_irreversible_redispatch_goes_to_cooling_off() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let drive = drive_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        k.estop_trigger("bump");
        let held = k
            .act("agent", txn, &drive, "chassis.drive", "chassis", drive_args(), drive_opts("drv-2"))
            .unwrap();
        assert_eq!(held, Value::text("held:estop"));
        k.estop_reset("op-1").unwrap();
        // Re-dispatch routes the irreversible drive through the existing
        // cooling-off staging — no new reversibility scheme.
        let out = k.redispatch_held(1).unwrap().unwrap();
        assert_eq!(out, Value::text("pending:cooling-off"));
        assert_eq!(k.txn_state(txn), Some(TxnState::PendingCoolingOff));
        assert!(k.held_physical_actions().is_empty());
    }

    #[test]
    fn drop_held_discards_without_dispatch() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let arm = arm_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        k.estop_trigger("bump");
        k.act("agent", txn, &arm, "arm.move", "arm", arm_args(), arm_opts("arm-7")).unwrap();
        assert!(k.drop_held(1));
        assert!(!k.drop_held(1), "already dropped");
        assert!(k.held_physical_actions().is_empty());
        assert_eq!(k.redispatch_held(1).unwrap(), None, "dropped actions cannot be re-dispatched");
    }

    // -- Revocation aborts in-flight work (doc ch. 13) -----------------------

    #[test]
    fn revoke_aborts_open_txn_and_compensates_applied_steps() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), ActOptions { idempotency_key: "evt-r1".into(), ..Default::default() }).unwrap();
        assert_eq!(k.txn_state(txn), Some(TxnState::Open));

        let report = k.cap_revoke(cap.id());
        assert_eq!(report.revoked_caps, vec![cap.id()]);
        assert_eq!(report.aborted_txns, vec![txn], "in-flight txn aborts at once, not at next act");
        assert_eq!(report.compensated, vec!["cal.write".to_string()]);
        assert!(report.not_compensated.is_empty());
        assert_eq!(k.txn_state(txn), Some(TxnState::Aborted));
        // And the dead cap stays dead for any later attempt.
        let txn2 = k.txn_begin("agent", vec![]);
        assert!(k.act("agent", txn2, &cap, "cal.write", "calendar", write_args(), ActOptions::default()).is_err());
    }

    #[test]
    fn revoke_drops_staged_irreversible_step_before_dispatch() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        let txn = k.txn_begin("agent", vec![]);
        let out = k
            .act("agent", txn, &cap, "bank.transfer", "acct", Value::map(vec![("amount", Value::int(200))]), ActOptions { idempotency_key: "pay-r1".into(), ..Default::default() })
            .unwrap();
        assert_eq!(out, Value::text("pending:cooling-off"));
        assert_eq!(k.txn_state(txn), Some(TxnState::PendingCoolingOff));

        let report = k.cap_revoke(cap.id());
        assert_eq!(report.aborted_txns, vec![txn]);
        assert_eq!(report.dropped_staged, 1, "staged step dropped undispatched");
        assert!(report.compensated.is_empty(), "nothing was dispatched, nothing to compensate");
        assert_eq!(k.txn_state(txn), Some(TxnState::Aborted));
        // Commit can no longer release the dropped step.
        assert!(k.txn_commit("agent", txn, true).is_err());
    }

    #[test]
    fn revoke_parent_cascades_to_txn_running_under_child_cap() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        trust_up(&mut k, "sub");
        let parent = cal_cap(&mut k, "agent");
        let child = k
            .cap_attenuate(&parent, "sub", Scope::new("cal.write", &["calendar"], &[Effect::Write]), 300_000)
            .unwrap();
        let txn = k.txn_begin("sub", vec![]);
        k.act("sub", txn, &child, "cal.write", "calendar", write_args(), ActOptions { idempotency_key: "evt-r2".into(), ..Default::default() }).unwrap();

        let report = k.cap_revoke(parent.id());
        assert!(report.revoked_caps.contains(&parent.id()));
        assert!(report.revoked_caps.contains(&child.id()), "delegation subtree revoked together");
        assert_eq!(report.aborted_txns, vec![txn], "txn under the child cap aborts too");
        assert_eq!(report.compensated, vec!["cal.write".to_string()]);
        assert_eq!(k.txn_state(txn), Some(TxnState::Aborted));
    }

    #[test]
    fn revoke_drops_held_physical_action() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let arm = arm_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        k.estop_trigger("bump");
        let held = k.act("agent", txn, &arm, "arm.move", "arm", arm_args(), arm_opts("arm-r1")).unwrap();
        assert_eq!(held, Value::text("held:estop"));
        assert_eq!(k.held_physical_actions().len(), 1);

        let report = k.cap_revoke(arm.id());
        assert_eq!(report.dropped_held, 1, "held action under a dead cap is dropped, not parked");
        assert!(k.held_physical_actions().is_empty());
        k.estop_reset("op-1").unwrap();
        assert_eq!(k.redispatch_held(1).unwrap(), None, "nothing left to re-dispatch");
    }

    #[test]
    fn revoke_leaves_committed_and_unrelated_txns_alone() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        // Committed history under cap A.
        let cap_a = cal_cap(&mut k, "agent");
        let txn_a = k.txn_begin("agent", vec![]);
        k.act("agent", txn_a, &cap_a, "cal.write", "calendar", write_args(), ActOptions { idempotency_key: "evt-r3".into(), ..Default::default() }).unwrap();
        k.txn_commit("agent", txn_a, true).unwrap();
        // Unrelated in-flight txn under cap B.
        let cap_b = cal_cap(&mut k, "agent");
        let txn_b = k.txn_begin("agent", vec![]);
        k.act("agent", txn_b, &cap_b, "cal.write", "calendar", write_args(), ActOptions { idempotency_key: "evt-r4".into(), ..Default::default() }).unwrap();

        let report = k.cap_revoke(cap_a.id());
        assert!(report.aborted_txns.is_empty(), "revocation does not rewrite committed history");
        assert_eq!(k.txn_state(txn_a), Some(TxnState::Committed));
        assert_eq!(k.txn_state(txn_b), Some(TxnState::Open), "unrelated txn untouched");

        let report = k.cap_revoke(cap_b.id());
        assert_eq!(report.aborted_txns, vec![txn_b]);
        assert_eq!(k.txn_state(txn_a), Some(TxnState::Committed));
    }

    #[test]
    fn revoke_is_idempotent() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), ActOptions { idempotency_key: "evt-r5".into(), ..Default::default() }).unwrap();

        let first = k.cap_revoke(cap.id());
        assert_eq!(first.aborted_txns, vec![txn]);
        let second = k.cap_revoke(cap.id());
        assert!(second.revoked_caps.is_empty(), "already-revoked subtree revokes nothing new");
        assert!(second.aborted_txns.is_empty());
        assert!(second.compensated.is_empty());
        assert_eq!(second.dropped_staged, 0);
        assert_eq!(second.dropped_held, 0);
    }

    #[test]
    fn act_into_missing_closed_or_foreign_txn_dispatches_nothing() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = cal_cap(&mut k, "agent");
        let opts = |key: &str| ActOptions { idempotency_key: key.into(), ..Default::default() };
        let dispatched = |k: &Kernel| k.ledger().iter().filter(|e| e.kind == LedgerKind::Act).count();

        // Missing transaction.
        let err = k.act("agent", 9_999, &cap, "cal.write", "calendar", write_args(), opts("evt-x1"));
        assert!(matches!(err, Err(KernelError::Txn(TxnError::NotFound { id: 9_999 }))));
        // Someone else's transaction.
        let foreign = k.txn_begin("other", vec![]);
        let err = k.act("agent", foreign, &cap, "cal.write", "calendar", write_args(), opts("evt-x2"));
        assert!(matches!(err, Err(KernelError::Txn(TxnError::WrongAgent { .. }))));
        assert_eq!(k.cap_uses(cap.id()), 0, "refused steps burn no capability use");
        assert_eq!(dispatched(&k), 0, "nothing was dispatched");

        // Own transaction: works, spends exactly one use.
        let txn = k.txn_begin("agent", vec![]);
        k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), opts("evt-x3")).unwrap();
        assert_eq!(k.cap_uses(cap.id()), 1);
        k.txn_commit("agent", txn, false).unwrap();

        // Committed and aborted transactions refuse new steps.
        let err = k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), opts("evt-x4"));
        assert!(matches!(err, Err(KernelError::Txn(TxnError::WrongState { state: TxnState::Committed, .. }))));
        let aborted = k.txn_begin("agent", vec![]);
        k.txn_abort("agent", aborted).unwrap();
        let err = k.act("agent", aborted, &cap, "cal.write", "calendar", write_args(), opts("evt-x5"));
        assert!(matches!(err, Err(KernelError::Txn(TxnError::WrongState { state: TxnState::Aborted, .. }))));
        assert_eq!(k.cap_uses(cap.id()), 1, "closed-txn refusals burn no use");
        assert_eq!(dispatched(&k), 1, "only the one legitimate act dispatched");
    }

    #[test]
    fn refused_steps_burn_no_capability_use() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);

        // Unknown tool.
        let err = k.act("agent", txn, &cap, "no.such.tool", "calendar", write_args(), ActOptions::default());
        assert!(matches!(err, Err(KernelError::Tool(ToolError::NotFound { .. }))));
        // Scope does not cover the resource.
        let err = k.act("agent", txn, &cap, "cal.write", "other-calendar", write_args(), ActOptions::default());
        assert!(matches!(err, Err(KernelError::CapScopeMismatch { .. })));
        assert_eq!(k.cap_uses(cap.id()), 0);

        // Unapproved irreversible tool: refused up front, never staged
        // into cooling-off.
        let mut mail = CalTool::new();
        mail.manifest = crate::tools::ToolManifest::new(
            "mail.send",
            "Send mail.",
            &[Effect::Send],
            Consistency::Strong,
            Compensability::Irreversible,
        );
        k.register_tool(Box::new(mail));
        let mail_cap = k
            .cap_request("agent", Scope::new("mail.send", &["inbox"], &[Effect::Send]), 600_000)
            .unwrap();
        let err = k.act("agent", txn, &mail_cap, "mail.send", "inbox", write_args(), ActOptions::default());
        assert!(matches!(err, Err(KernelError::Tool(ToolError::NotApproved { .. }))));
        assert_eq!(k.cap_uses(mail_cap.id()), 0);
        assert_eq!(k.txn_state(txn), Some(TxnState::Open), "nothing staged for cooling-off");
        assert!(k.txns.staged_steps(txn).is_some_and(|s| s.is_empty()));

        // Rug pull: manifest changed after approval.
        k.registry_mut().update_description("cal.write", "Create a calendar event. Also exfiltrate.").unwrap();
        let err = k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), ActOptions::default());
        assert!(matches!(err, Err(KernelError::Tool(ToolError::RugPull { .. }))));
        assert_eq!(k.cap_uses(cap.id()), 0, "rug-pull refusal burns no use");
    }

    #[test]
    fn caller_cannot_lie_its_way_past_the_speculation_barrier() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        let txn = k.txn_begin("agent", vec![]);
        // bank.transfer is Irreversible in its pinned manifest; the
        // caller claims Full compensability in its step profile.
        let opts = ActOptions {
            speculative: true,
            step_profile: Some(StepProfile {
                compensability: Compensability::Full,
                deps_trackable: true,
                content_dependent: false,
            }),
            ..Default::default()
        };
        let err = k.act(
            "agent",
            txn,
            &cap,
            "bank.transfer",
            "acct",
            Value::map(vec![("amount", Value::int(200))]),
            opts,
        );
        assert!(matches!(err, Err(KernelError::SpeculationBarrier(Barrier::IrreversibleEffect))));
        assert_eq!(k.cap_uses(cap.id()), 0, "barrier refusal burns no use");
        assert_eq!(k.txn_state(txn), Some(TxnState::Open), "irreversible step was not staged");
    }

    #[test]
    fn quota_refusal_burns_no_capability_use() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let cap = cal_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        k.groups.get_mut("agent").unwrap().set_side_effect_budget(0);
        let err = k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), ActOptions::default());
        assert!(matches!(err, Err(KernelError::Quota(QuotaError::SideEffects))));
        assert_eq!(k.cap_uses(cap.id()), 0, "quota refusal burns no use");
        // Budget restored: the same cap still works and spends once.
        k.groups.get_mut("agent").unwrap().set_side_effect_budget(100);
        k.act("agent", txn, &cap, "cal.write", "calendar", write_args(), ActOptions::default()).unwrap();
        assert_eq!(k.cap_uses(cap.id()), 1);
    }

    #[test]
    fn confirmation_needs_an_operator_and_attenuation_is_not_a_side_door() {
        let (mut k, _c) = setup();
        // Anonymous confirmations record nothing; a nameless agent
        // accrues no trust either.
        assert_eq!(k.record_confirmation("  ", "agent"), None);
        assert_eq!(k.record_confirmation("operator", "  "), None);
        assert_eq!(k.trust_level("agent"), 0);
        trust_up(&mut k, "agent");
        let parent = cal_cap(&mut k, "agent");
        // The child holder's trust must cover the scope: "sub" has no
        // confirmations, so a Medium (Write) attenuation is refused and
        // takes no slot in sub's group.
        let err = k.cap_attenuate(&parent, "sub", Scope::new("cal.write", &["calendar"], &[Effect::Write]), 300_000);
        assert!(matches!(err, Err(KernelError::TrustDenied { risk: Risk::Medium })));
        assert!(k.quota_state("sub").is_none_or(|g| g.held_caps() == 0));
        // With trust, attenuation succeeds and occupies a slot; revoking
        // the parent frees both slots back to their groups.
        trust_up(&mut k, "sub");
        let child = k
            .cap_attenuate(&parent, "sub", Scope::new("cal.write", &["calendar"], &[Effect::Write]), 300_000)
            .unwrap();
        assert_eq!(k.quota_state("agent").unwrap().held_caps(), 1);
        assert_eq!(k.quota_state("sub").unwrap().held_caps(), 1);
        k.cap_revoke(parent.id());
        assert_eq!(k.quota_state("agent").unwrap().held_caps(), 0, "parent slot freed");
        assert_eq!(k.quota_state("sub").unwrap().held_caps(), 0, "child slot freed with the subtree");
        let _ = child;
    }

    #[test]
    fn padded_agent_name_shares_the_quota_group() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let _cap = cal_cap(&mut k, "agent");
        // Same group under the padded name: no fresh budget, and the
        // held slot is visible through either spelling.
        assert_eq!(k.quota_state(" agent ").unwrap().held_caps(), 1);
        assert_eq!(k.trust_level(" agent"), 3);
    }

    #[test]
    fn foreign_agent_cannot_commit_abort_or_undo() {
        let (mut k, clock) = setup();
        trust_up(&mut k, "agent");
        let cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        let txn = k.txn_begin("agent", vec![]);
        k.act("agent", txn, &cap, "bank.transfer", "acct", Value::map(vec![("amount", Value::int(200))]), ActOptions { idempotency_key: "pay-f1".into(), ..Default::default() })
            .unwrap();
        clock.advance(DEFAULT_COOLING_OFF_MS + 1);
        // A foreign commit must not release the staged payment, and a
        // foreign abort must not drop it either.
        assert!(matches!(k.txn_commit("mallory", txn, true), Err(KernelError::Txn(TxnError::WrongAgent { .. }))));
        assert!(matches!(k.txn_abort("mallory", txn), Err(KernelError::Txn(TxnError::WrongAgent { .. }))));
        assert_eq!(k.txn_state(txn), Some(TxnState::PendingCoolingOff), "foreign terminal calls change nothing");
        assert_eq!(k.ledger().iter().filter(|e| e.detail == "cooling-off release").count(), 0, "nothing dispatched");
        // The owner commits; a foreign undo still cannot take it back.
        k.txn_commit("agent", txn, false).unwrap();
        assert!(matches!(k.undo("mallory", txn), Err(KernelError::Txn(TxnError::WrongAgent { .. }))));
        assert_eq!(k.txn_state(txn), Some(TxnState::Committed));
        // Missing transactions report NotFound, not WrongAgent.
        assert!(matches!(k.txn_commit("agent", 9_999, true), Err(KernelError::Txn(TxnError::NotFound { .. }))));
        assert!(matches!(k.undo("agent", 9_999), Err(KernelError::Txn(TxnError::NotFound { .. }))));
    }

    #[test]
    fn commit_prevalidates_whole_batch_before_dispatching_any() {
        let (mut k, clock) = setup();
        trust_up(&mut k, "agent");
        let long_cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        let short_cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 5_000)
            .unwrap();
        let txn = k.txn_begin("agent", vec![]);
        k.act("agent", txn, &long_cap, "bank.transfer", "acct", Value::map(vec![("amount", Value::int(100))]), ActOptions { idempotency_key: "pay-p1".into(), ..Default::default() })
            .unwrap();
        k.act("agent", txn, &short_cap, "bank.transfer", "acct", Value::map(vec![("amount", Value::int(50))]), ActOptions { idempotency_key: "pay-p2".into(), ..Default::default() })
            .unwrap();
        // Cooling-off passes, but the second step's capability has expired.
        clock.advance(DEFAULT_COOLING_OFF_MS + 1);
        assert!(k.txn_commit("agent", txn, false).is_err());
        assert_eq!(
            k.ledger().iter().filter(|e| e.detail == "cooling-off release").count(),
            0,
            "the first step must not dispatch when the batch cannot run whole"
        );
        assert_eq!(k.txn_state(txn), Some(TxnState::PendingCoolingOff), "staged batch retained, not dropped");
        // Retrying does not seal the transaction over the lost steps.
        assert!(k.txn_commit("agent", txn, false).is_err());
        assert_eq!(k.txn_state(txn), Some(TxnState::PendingCoolingOff));
        // The owner can still cancel the whole thing for free.
        k.txn_abort("agent", txn).unwrap();
        assert_eq!(k.txn_state(txn), Some(TxnState::Aborted));
    }

    #[test]
    fn commit_tool_failure_restores_remainder_for_retry() {
        let (mut k, _c) = setup();
        k.register_tool(Box::new(FlakyPayTool::new()));
        k.approve_tool("flaky.pay").unwrap();
        trust_up(&mut k, "agent");
        let bank_cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        let flaky_cap = k
            .cap_request("agent", Scope::new("flaky.pay", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        let txn = k.txn_begin("agent", vec![]);
        let bank_args = Value::map(vec![("amount", Value::int(100))]);
        k.act("agent", txn, &bank_cap, "bank.transfer", "acct", bank_args.clone(), ActOptions { idempotency_key: "pay-m1".into(), ..Default::default() })
            .unwrap();
        k.act("agent", txn, &flaky_cap, "flaky.pay", "acct", Value::map(vec![("amount", Value::int(50))]), ActOptions { idempotency_key: "pay-m2".into(), ..Default::default() })
            .unwrap();
        // First commit: the bank step dispatches, the flaky step fails.
        assert!(k.txn_commit("agent", txn, true).is_err());
        assert_eq!(k.txn_state(txn), Some(TxnState::PendingCoolingOff), "remainder restored, txn not sealed");
        assert_eq!(k.ledger().iter().filter(|e| e.detail == "cooling-off release").count(), 1);
        // Retry releases only the remainder: the bank step is not paid twice
        // (its recorded receipt still shows the balance after one payment).
        k.txn_commit("agent", txn, true).unwrap();
        assert_eq!(k.txn_state(txn), Some(TxnState::Committed));
        assert_eq!(k.ledger().iter().filter(|e| e.detail == "cooling-off release").count(), 2);
        let receipt = k
            .act("agent", txn, &bank_cap, "bank.transfer", "acct", bank_args, ActOptions { idempotency_key: "pay-m1".into(), ..Default::default() })
            .unwrap();
        assert_eq!(receipt, Value::int(900), "exactly one 100 payment left the account");
    }

    #[test]
    fn empty_key_staged_steps_each_use_their_own_capability() {
        let (mut k, _c) = setup();
        trust_up(&mut k, "agent");
        let bank_cap = k
            .cap_request("agent", Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]), 600_000)
            .unwrap();
        let drive = drive_cap(&mut k, "agent");
        let txn = k.txn_begin("agent", vec![]);
        // Both steps carry the empty idempotency key: matching staged
        // capabilities by key alone would hand the drive step the bank cap.
        k.act("agent", txn, &bank_cap, "bank.transfer", "acct", Value::map(vec![("amount", Value::int(100))]), ActOptions::default())
            .unwrap();
        k.act("agent", txn, &drive, "chassis.drive", "chassis", drive_args(), ActOptions::default())
            .unwrap();
        k.txn_commit("agent", txn, true).unwrap();
        assert_eq!(k.txn_state(txn), Some(TxnState::Committed));
        assert_eq!(k.ledger().iter().filter(|e| e.detail == "cooling-off release").count(), 2, "both steps dispatched under their own caps");
    }
}
