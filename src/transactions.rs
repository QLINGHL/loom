//! Effect transactions (doc ch. 15): every `act()` runs inside a
//! transaction carrying three pieces of metadata — an idempotency key, a
//! compensation, and preconditions.
//!
//! The manager is a pure state machine: it tracks what was applied, what is
//! staged, and what may be compensated; the *kernel* performs the actual
//! dispatch and compensation through the tool registry. Key semantics:
//!
//! * **Idempotency.** A retried step with an already-seen key returns the
//!   recorded result without re-executing (agent retry loops cannot
//!   double-order). The key is *bound* to the step it first named —
//!   (agent, tool, resource, args) fingerprint — so the same key carrying
//!   a different step is a conflict, never a replay of someone else's
//!   result; a key whose effect was rolled back (abort/undo) is burned
//!   rather than replaying a success the world no longer holds; and a
//!   step still pending (cooling-off staging, e-stop hold) already owns
//!   its key, so a retry during the window cannot stage or hold it twice.
//! * **Saga compensation.** Aborting runs compensations in exact reverse
//!   order of application.
//! * **Cooling-off.** Irreversible effects are never dispatched at `act()`
//!   time; they are *staged*. Commit before the cooling deadline requires
//!   an explicit user confirmation; cancelling during the window drops the
//!   staged effect — nothing ever reached the world.
//! * **`undo` is a primitive.** A committed transaction can be undone
//!   later; the manager yields its compensation plan, marking each step's
//!   compensability status (full / window-expired / never).

use crate::typesys::{Compensability, Condition, Facts};
use crate::Value;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxnState {
    Open,
    /// At least one irreversible effect is staged, awaiting the cooling-off
    /// deadline or an explicit confirmation.
    PendingCoolingOff,
    Committed,
    Aborted,
    Undone,
}

/// A step whose effect has been dispatched to the world.
#[derive(Debug, Clone)]
pub struct AppliedStep {
    pub tool: String,
    pub resource: String,
    pub args: Value,
    pub result: Value,
    pub tier: Compensability,
    pub applied_ms: u64,
    pub idempotency_key: String,
    /// The capability the step was dispatched under (0 = unknown /
    /// placeholder, e.g. synthetic steps in tests). Revoking that cap
    /// aborts any in-flight transaction containing the step and fires
    /// compensation (doc ch. 13); cap 0 never matches a revocation.
    pub cap_id: u64,
}

/// An irreversible step withheld until commit (the cooling-off staging).
#[derive(Debug, Clone)]
pub struct StagedStep {
    pub tool: String,
    pub resource: String,
    pub args: Value,
    pub idempotency_key: String,
}

#[derive(Debug, Clone)]
pub struct Txn {
    pub id: u64,
    pub agent: String,
    pub state: TxnState,
    pub applied: Vec<AppliedStep>,
    pub staged: Vec<StagedStep>,
    pub preconditions: Vec<Condition>,
    pub created_ms: u64,
    pub cooling_deadline_ms: Option<u64>,
}

/// Whether a step can still be compensated *now*.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompStatus {
    Yes,
    WindowExpired,
    Never,
}

pub fn compensation_status(step: &AppliedStep, now_ms: u64) -> CompStatus {
    match step.tier {
        Compensability::Full => CompStatus::Yes,
        Compensability::Partial { window_ms } => {
            if now_ms.saturating_sub(step.applied_ms) <= window_ms {
                CompStatus::Yes
            } else {
                CompStatus::WindowExpired
            }
        }
        Compensability::Irreversible => CompStatus::Never,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TxnError {
    NotFound { id: u64 },
    WrongState { id: u64, state: TxnState },
    /// The transaction belongs to a different agent: acting inside
    /// someone else's transaction would put the effect under their
    /// compensation/undo umbrella (and out of the caller's).
    WrongAgent { id: u64, owner: String, agent: String },
    PreconditionFailed { name: String },
    CoolingOffActive { remaining_ms: u64 },
    /// The idempotency key was already used for a *different* step
    /// (different agent/tool/resource/args fingerprint). Replaying the
    /// first result would report success for an effect that never ran —
    /// and leak that result to whoever guessed the key — so the reuse
    /// is refused outright; the caller must pick a fresh key.
    IdempotencyConflict { key: String },
    /// The step this key named was rolled back (its transaction aborted
    /// or was undone). The recorded result no longer describes the
    /// world, so it is never replayed; the key is burned and a retry
    /// must use a fresh key (which makes the re-execution explicit).
    IdempotencyRolledBack { key: String },
}

impl std::fmt::Display for TxnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TxnError::NotFound { id } => write!(f, "transaction {id} not found"),
            TxnError::WrongState { id, state } => write!(f, "transaction {id} is in state {state:?}"),
            TxnError::WrongAgent { id, owner, agent } => {
                write!(f, "transaction {id} belongs to agent {owner}, not {agent}")
            }
            TxnError::PreconditionFailed { name } => {
                write!(f, "precondition failed: {name} (transaction never started)")
            }
            TxnError::CoolingOffActive { remaining_ms } => {
                write!(f, "irreversible effect is in its cooling-off window ({remaining_ms} ms left)")
            }
            TxnError::IdempotencyConflict { key } => {
                write!(f, "idempotency key {key} was already used for a different step")
            }
            TxnError::IdempotencyRolledBack { key } => {
                write!(f, "idempotency key {key} named an effect that was rolled back; use a fresh key")
            }
        }
    }
}
impl std::error::Error for TxnError {}

/// Lifecycle of an idempotency key. `Pending` covers steps accepted but
/// not yet dispatched (cooling-off staging, e-stop hold): the key is
/// already owned, so a retry replays the pending receipt instead of
/// staging/holding a second copy that would dispatch twice.
/// `RolledBack` keys are burned: their receipt no longer describes the
/// world and must never replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdemState {
    Pending,
    Applied,
    RolledBack,
}

struct IdemRecord {
    /// Fingerprint of the step the key first named (see
    /// [`idempotency_fingerprint`]).
    fingerprint: String,
    /// Transaction the step was booked (or staged/held) under.
    txn: u64,
    state: IdemState,
    /// What a faithful retry gets back: the pending receipt while
    /// pending, the recorded result once applied.
    receipt: Value,
}

/// Verdict of [`TxnManager::check_idempotent`] for a presented key.
#[derive(Debug, Clone, PartialEq)]
pub enum IdemCheck {
    /// Key never seen (or empty): proceed as a fresh step.
    Fresh,
    /// Same key, same step, still pending (staged/held): return the
    /// pending receipt; do not stage/hold/dispatch again. The one
    /// legitimate exception is the kernel's explicit re-dispatch of a
    /// held action, which proceeds *through* this state.
    Pending(Value),
    /// Same key, same step, already applied: return the recorded
    /// result; never re-execute.
    Replay(Value),
}

/// Fingerprint binding an idempotency key to the exact step it names:
/// agent, tool, resource and args, length-prefixed so field boundaries
/// cannot be smuggled (`("ab","c")` vs `("a","bc")`). Args use
/// [`Value::canonical`], which is order-independent for maps.
pub fn idempotency_fingerprint(agent: &str, tool: &str, resource: &str, args: &Value) -> String {
    format!(
        "{}:{}|{}:{}|{}:{}|{}",
        agent.len(),
        agent,
        tool.len(),
        tool,
        resource.len(),
        resource,
        args.canonical()
    )
}

pub struct TxnManager {
    txns: HashMap<u64, Txn>,
    next_id: u64,
    idem: HashMap<String, IdemRecord>,
}

impl TxnManager {
    pub fn new() -> Self {
        TxnManager { txns: HashMap::new(), next_id: 1, idem: HashMap::new() }
    }

    pub fn begin(&mut self, agent: &str, preconditions: Vec<Condition>, now_ms: u64) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.txns.insert(
            id,
            Txn {
                id,
                agent: agent.to_string(),
                state: TxnState::Open,
                applied: Vec::new(),
                staged: Vec::new(),
                preconditions,
                created_ms: now_ms,
                cooling_deadline_ms: None,
            },
        );
        id
    }

    pub fn get(&self, id: u64) -> Option<&Txn> {
        self.txns.get(&id)
    }

    pub fn state(&self, id: u64) -> Option<TxnState> {
        self.txns.get(&id).map(|t| t.state)
    }

    /// Ids of transactions still in flight (Open or cooling off), in
    /// ascending order. The kernel scans these when a capability is
    /// revoked: in-flight work under a revoked cap aborts at once
    /// (doc ch. 13), while committed history is never auto-rewritten.
    pub fn in_flight_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self
            .txns
            .values()
            .filter(|t| matches!(t.state, TxnState::Open | TxnState::PendingCoolingOff))
            .map(|t| t.id)
            .collect();
        ids.sort_unstable();
        ids
    }

    /// The irreversible steps currently staged for this transaction, if
    /// it exists. Read-only: the kernel uses it to check, before
    /// releasing staged steps at commit time, whether any of them is a
    /// physical action that the e-stop latch must still block.
    pub fn staged_steps(&self, id: u64) -> Option<&[StagedStep]> {
        self.txns.get(&id).map(|t| t.staged.as_slice())
    }

    /// Preconditions are checked *before* anything executes: if the world
    /// is not in the required state, the transaction never starts (doc
    /// ch. 15) — it does not fail halfway.
    pub fn check_preconditions(&self, id: u64, facts: &dyn Facts) -> Result<(), TxnError> {
        let txn = self.txns.get(&id).ok_or(TxnError::NotFound { id })?;
        for c in &txn.preconditions {
            if !c.eval(facts) {
                return Err(TxnError::PreconditionFailed { name: c.name.clone() });
            }
        }
        Ok(())
    }

    /// May `agent` still act inside transaction `id`? The kernel checks
    /// this *before* dispatching anything (doc ch. 15): a step dispatched
    /// into a missing, closed, or foreign transaction has already changed
    /// the world by the time recording it fails, leaving an effect with
    /// no compensation record. Only Open / PendingCoolingOff transactions
    /// owned by the calling agent accept new steps.
    pub fn check_actable(&self, id: u64, agent: &str) -> Result<(), TxnError> {
        let txn = self.txns.get(&id).ok_or(TxnError::NotFound { id })?;
        if txn.agent != agent {
            return Err(TxnError::WrongAgent {
                id,
                owner: txn.agent.clone(),
                agent: agent.to_string(),
            });
        }
        match txn.state {
            TxnState::Open | TxnState::PendingCoolingOff => Ok(()),
            state => Err(TxnError::WrongState { id, state }),
        }
    }

    /// May `agent` terminate transaction `id` (commit / abort / undo)?
    /// The terminal primitives are as sensitive as `act()` itself —
    /// committing releases another agent's staged irreversible steps,
    /// aborting compensates their in-flight work away, undoing rewrites
    /// their committed history — so ownership is checked before any of
    /// them dispatches or compensates anything (doc ch. 15).
    pub fn check_owner(&self, id: u64, agent: &str) -> Result<(), TxnError> {
        let txn = self.txns.get(&id).ok_or(TxnError::NotFound { id })?;
        if txn.agent != agent {
            return Err(TxnError::WrongAgent {
                id,
                owner: txn.agent.clone(),
                agent: agent.to_string(),
            });
        }
        Ok(())
    }

    /// Consult a presented idempotency key before dispatching, staging
    /// or holding a step. The key only replays for the *same* step
    /// (fingerprint match, which includes the agent — a key is not a
    /// bearer token for another agent's result); a different step under
    /// a seen key is [`TxnError::IdempotencyConflict`], and a key whose
    /// effect was rolled back is [`TxnError::IdempotencyRolledBack`].
    /// The empty key means "no idempotency requested" and is always
    /// fresh.
    pub fn check_idempotent(&self, key: &str, fingerprint: &str) -> Result<IdemCheck, TxnError> {
        if key.is_empty() {
            return Ok(IdemCheck::Fresh);
        }
        match self.idem.get(key) {
            None => Ok(IdemCheck::Fresh),
            Some(rec) if rec.fingerprint != fingerprint => {
                Err(TxnError::IdempotencyConflict { key: key.to_string() })
            }
            Some(rec) => match rec.state {
                IdemState::Pending => Ok(IdemCheck::Pending(rec.receipt.clone())),
                IdemState::Applied => Ok(IdemCheck::Replay(rec.receipt.clone())),
                IdemState::RolledBack => {
                    Err(TxnError::IdempotencyRolledBack { key: key.to_string() })
                }
            },
        }
    }

    /// Claim `key` for a step accepted but not yet dispatched (e-stop
    /// hold; cooling-off staging claims via `stage_irreversible`), so a
    /// retry during the window replays `receipt` instead of queueing a
    /// second copy. Re-claiming the same pending step is a no-op; a
    /// different step, an already-applied step, or a burned key is
    /// refused. The empty key claims nothing.
    pub fn register_pending(
        &mut self,
        key: &str,
        fingerprint: &str,
        txn: u64,
        receipt: Value,
    ) -> Result<(), TxnError> {
        if key.is_empty() {
            return Ok(());
        }
        match self.idem.get(key) {
            None => {
                self.idem.insert(
                    key.to_string(),
                    IdemRecord {
                        fingerprint: fingerprint.to_string(),
                        txn,
                        state: IdemState::Pending,
                        receipt,
                    },
                );
                Ok(())
            }
            Some(rec) if rec.fingerprint != fingerprint => {
                Err(TxnError::IdempotencyConflict { key: key.to_string() })
            }
            Some(rec) => match rec.state {
                IdemState::Pending => Ok(()),
                IdemState::Applied => {
                    Err(TxnError::IdempotencyConflict { key: key.to_string() })
                }
                IdemState::RolledBack => {
                    Err(TxnError::IdempotencyRolledBack { key: key.to_string() })
                }
            },
        }
    }

    /// Record the receipt of an applied step that books no transaction
    /// step of its own (a reality-cache hit: no effect to compensate,
    /// but the key still names this exact read, so reuse for a
    /// different step must conflict). Same refusal rules as
    /// [`TxnManager::register_pending`]; a pending claim for the same
    /// step upgrades to applied.
    pub fn register_applied_receipt(
        &mut self,
        key: &str,
        fingerprint: &str,
        txn: u64,
        receipt: Value,
    ) -> Result<(), TxnError> {
        if key.is_empty() {
            return Ok(());
        }
        match self.idem.get_mut(key) {
            None => {
                self.idem.insert(
                    key.to_string(),
                    IdemRecord {
                        fingerprint: fingerprint.to_string(),
                        txn,
                        state: IdemState::Applied,
                        receipt,
                    },
                );
                Ok(())
            }
            Some(rec) if rec.fingerprint != fingerprint => {
                Err(TxnError::IdempotencyConflict { key: key.to_string() })
            }
            Some(rec) => match rec.state {
                IdemState::Pending => {
                    rec.state = IdemState::Applied;
                    rec.receipt = receipt;
                    Ok(())
                }
                IdemState::Applied => {
                    Err(TxnError::IdempotencyConflict { key: key.to_string() })
                }
                IdemState::RolledBack => {
                    Err(TxnError::IdempotencyRolledBack { key: key.to_string() })
                }
            },
        }
    }

    /// Release a *pending* claim without dispatching it (a held action
    /// the operator dropped, or one dropped by cap revocation): the
    /// step never reached the world, so its key is free again. Applied
    /// and rolled-back records are untouched.
    pub fn release_pending(&mut self, key: &str) {
        if matches!(self.idem.get(key), Some(rec) if rec.state == IdemState::Pending) {
            self.idem.remove(key);
        }
    }

    /// Burn a key whose effect was compensated outside the transaction
    /// state machine (the kernel-object layer's per-effect undo): the
    /// receipt must never replay again.
    pub fn mark_idempotent_rolled_back(&mut self, key: &str) {
        if let Some(rec) = self.idem.get_mut(key) {
            rec.state = IdemState::RolledBack;
        }
    }

    /// Record a freshly dispatched step (and its idempotency key). The
    /// transaction is validated first: recording into a missing or
    /// closed transaction is refused *without* leaving an idempotency
    /// record behind — a phantom record would make a later retry replay
    /// a result whose effect was never booked into any transaction.
    /// The empty key is not recorded.
    pub fn record_step(&mut self, id: u64, step: AppliedStep) -> Result<(), TxnError> {
        let txn = self.txns.get(&id).ok_or(TxnError::NotFound { id })?;
        match txn.state {
            TxnState::Open | TxnState::PendingCoolingOff => {}
            state => return Err(TxnError::WrongState { id, state }),
        }
        if !step.idempotency_key.is_empty() {
            // Bind the key to this exact step. A pending claim for the
            // same step (staged/held, now dispatched) upgrades to
            // applied; anything else under a seen key — a different
            // step, a second booking of an applied step, a burned
            // key — is refused *before* the step is booked, so the
            // transaction never carries an effect its key disowns.
            let fingerprint =
                idempotency_fingerprint(&txn.agent, &step.tool, &step.resource, &step.args);
            match self.idem.get_mut(&step.idempotency_key) {
                None => {
                    self.idem.insert(
                        step.idempotency_key.clone(),
                        IdemRecord {
                            fingerprint,
                            txn: id,
                            state: IdemState::Applied,
                            receipt: step.result.clone(),
                        },
                    );
                }
                Some(rec) if rec.fingerprint != fingerprint => {
                    return Err(TxnError::IdempotencyConflict {
                        key: step.idempotency_key.clone(),
                    });
                }
                Some(rec) => match rec.state {
                    IdemState::Pending => {
                        rec.state = IdemState::Applied;
                        rec.txn = id;
                        rec.receipt = step.result.clone();
                    }
                    IdemState::Applied => {
                        return Err(TxnError::IdempotencyConflict {
                            key: step.idempotency_key.clone(),
                        });
                    }
                    IdemState::RolledBack => {
                        return Err(TxnError::IdempotencyRolledBack {
                            key: step.idempotency_key.clone(),
                        });
                    }
                },
            }
        }
        self.txns.get_mut(&id).expect("checked above").applied.push(step);
        Ok(())
    }

    /// Stage an irreversible step instead of dispatching it, and put the
    /// transaction into its cooling-off window.
    pub fn stage_irreversible(
        &mut self,
        id: u64,
        step: StagedStep,
        cooling_ms: u64,
        now_ms: u64,
    ) -> Result<(), TxnError> {
        let txn = self.txns.get(&id).ok_or(TxnError::NotFound { id })?;
        if txn.state != TxnState::Open && txn.state != TxnState::PendingCoolingOff {
            return Err(TxnError::WrongState { id, state: txn.state });
        }
        // Claim the key at stage time, not at commit: a retry during
        // the cooling-off window must replay the pending receipt, not
        // stage a second copy that commit would dispatch twice.
        // Staging the same key+step into the same transaction again is
        // that retry reaching here anyway — a no-op, not a duplicate.
        // (A pending claim from an e-stop hold has no staged entry yet,
        // so it falls through and stages normally.)
        if !step.idempotency_key.is_empty()
            && txn.staged.iter().any(|s| s.idempotency_key == step.idempotency_key)
        {
            let fingerprint =
                idempotency_fingerprint(&txn.agent, &step.tool, &step.resource, &step.args);
            return match self.check_idempotent(&step.idempotency_key, &fingerprint)? {
                IdemCheck::Pending(_) => Ok(()),
                _ => Err(TxnError::IdempotencyConflict { key: step.idempotency_key.clone() }),
            };
        }
        let fingerprint =
            idempotency_fingerprint(&txn.agent, &step.tool, &step.resource, &step.args);
        self.register_pending(
            &step.idempotency_key,
            &fingerprint,
            id,
            Value::text("pending:cooling-off"),
        )?;
        let txn = self.txns.get_mut(&id).expect("checked above");
        txn.staged.push(step);
        txn.state = TxnState::PendingCoolingOff;
        let deadline = now_ms + cooling_ms;
        txn.cooling_deadline_ms = Some(match txn.cooling_deadline_ms {
            Some(d) => d.max(deadline),
            None => deadline,
        });
        Ok(())
    }

    pub fn cooling_remaining_ms(&self, id: u64, now_ms: u64) -> Option<u64> {
        self.txns.get(&id).and_then(|t| {
            t.cooling_deadline_ms.map(|d| d.saturating_sub(now_ms))
        })
    }

    /// First half of commit: release staged irreversible steps for dispatch.
    /// Without `user_confirmed`, the cooling-off deadline must have passed.
    pub fn begin_commit(
        &mut self,
        id: u64,
        now_ms: u64,
        user_confirmed: bool,
    ) -> Result<Vec<StagedStep>, TxnError> {
        let txn = self.txns.get_mut(&id).ok_or(TxnError::NotFound { id })?;
        match txn.state {
            TxnState::Open | TxnState::PendingCoolingOff => {}
            s => return Err(TxnError::WrongState { id, state: s }),
        }
        if !txn.staged.is_empty() && !user_confirmed {
            let remaining = txn.cooling_deadline_ms.map(|d| d.saturating_sub(now_ms)).unwrap_or(0);
            if remaining > 0 {
                return Err(TxnError::CoolingOffActive { remaining_ms: remaining });
            }
        }
        Ok(std::mem::take(&mut txn.staged))
    }

    /// Put staged steps back after a commit attempt that did not dispatch
    /// them (pre-dispatch validation refused the batch, or a tool failed
    /// partway through): they return to the front of the staged queue in
    /// their original order and the transaction stays in its cooling-off
    /// state, so a retry releases exactly the steps that never reached
    /// the world — never a silent drop, never a re-dispatch of the ones
    /// already applied. The cooling deadline is untouched: a retry still
    /// needs the window to have passed or a fresh user confirmation.
    pub fn restore_staged(&mut self, id: u64, steps: Vec<StagedStep>) {
        if steps.is_empty() {
            return;
        }
        if let Some(txn) = self.txns.get_mut(&id) {
            if matches!(txn.state, TxnState::Open | TxnState::PendingCoolingOff) {
                let mut restored = steps;
                restored.append(&mut txn.staged);
                txn.staged = restored;
                txn.state = TxnState::PendingCoolingOff;
            }
        }
    }

    /// Second half of commit: record the dispatched staged steps and seal
    /// the transaction.
    pub fn finish_commit(&mut self, id: u64, dispatched: Vec<AppliedStep>) -> Result<(), TxnError> {
        for step in dispatched {
            self.record_step(id, step)?;
        }
        let txn = self.txns.get_mut(&id).ok_or(TxnError::NotFound { id })?;
        txn.state = TxnState::Committed;
        txn.cooling_deadline_ms = None;
        Ok(())
    }

    /// Abort: returns the applied steps so the caller can compensate them
    /// in reverse order. Staged (never dispatched) steps are dropped —
    /// cancelling inside the cooling-off window is free.
    pub fn abort(&mut self, id: u64) -> Result<Vec<AppliedStep>, TxnError> {
        let txn = self.txns.get_mut(&id).ok_or(TxnError::NotFound { id })?;
        match txn.state {
            TxnState::Open | TxnState::PendingCoolingOff => {}
            s => return Err(TxnError::WrongState { id, state: s }),
        }
        txn.state = TxnState::Aborted;
        txn.staged.clear();
        txn.cooling_deadline_ms = None;
        let applied = txn.applied.clone();
        // Key lifecycle on rollback: applied steps are about to be
        // compensated, so their keys burn (replaying their receipts
        // would claim an effect the world no longer holds); pending
        // claims under this transaction (staged/held, never
        // dispatched) are freed, so an explicit retry under a fresh
        // transaction may reuse the key.
        for step in &applied {
            self.mark_idempotent_rolled_back(&step.idempotency_key);
        }
        self.idem.retain(|_, rec| !(rec.txn == id && rec.state == IdemState::Pending));
        Ok(applied)
    }

    /// The compensation plan for undoing a committed transaction: applied
    /// steps in exact reverse order of application.
    pub fn undo_plan(&self, id: u64) -> Result<Vec<AppliedStep>, TxnError> {
        let txn = self.txns.get(&id).ok_or(TxnError::NotFound { id })?;
        if txn.state != TxnState::Committed {
            return Err(TxnError::WrongState { id, state: txn.state });
        }
        let mut steps = txn.applied.clone();
        steps.reverse();
        Ok(steps)
    }

    pub fn mark_undone(&mut self, id: u64) -> Result<(), TxnError> {
        let txn = self.txns.get_mut(&id).ok_or(TxnError::NotFound { id })?;
        txn.state = TxnState::Undone;
        let keys: Vec<String> =
            txn.applied.iter().map(|s| s.idempotency_key.clone()).collect();
        // Undo compensated these effects: their keys burn rather than
        // replaying receipts for a world that was rolled back.
        for key in &keys {
            self.mark_idempotent_rolled_back(key);
        }
        Ok(())
    }
}

impl Default for TxnManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::typesys::{FactBase, Predicate};

    /// A tiny fake world the tests execute against, standing in for the
    /// kernel+registry dispatch: applying a step appends to `log` and
    /// mutates `balances`; compensating reverses it.
    #[derive(Default)]
    struct FakeWorld {
        balances: HashMap<String, i64>,
        log: Vec<String>,
        apply_count: u32,
    }

    impl FakeWorld {
        fn apply(&mut self, step: &AppliedStep) {
            self.apply_count += 1;
            self.log.push(format!("apply:{}", step.tool));
            if step.tool == "bank.transfer" {
                let amt = step.args.get("amount").and_then(|v| v.as_int()).unwrap_or(0);
                *self.balances.entry(step.resource.clone()).or_insert(1_000) -= amt;
            }
        }
        fn compensate(&mut self, step: &AppliedStep) -> Result<(), String> {
            self.log.push(format!("undo:{}", step.tool));
            if step.tool == "bank.transfer" {
                let amt = step.args.get("amount").and_then(|v| v.as_int()).unwrap_or(0);
                *self.balances.entry(step.resource.clone()).or_insert(1_000) += amt;
            }
            Ok(())
        }
    }

    fn step(tool: &str, tier: Compensability, key: &str, now: u64) -> AppliedStep {
        AppliedStep {
            tool: tool.to_string(),
            resource: "acct".to_string(),
            args: Value::map(vec![("amount", Value::int(50))]),
            result: Value::text("ok"),
            tier,
            applied_ms: now,
            idempotency_key: key.to_string(),
            cap_id: 0,
        }
    }

    #[test]
    fn idempotent_retry_returns_recorded_result_without_reapplying() {
        let mut mgr = TxnManager::new();
        let mut world = FakeWorld::default();
        let txn = mgr.begin("agent", vec![], 0);
        let s = step("bank.transfer", Compensability::Irreversible, "order-42", 0);
        let fp = idempotency_fingerprint("agent", &s.tool, &s.resource, &s.args);
        // First execution.
        if mgr.check_idempotent("order-42", &fp).unwrap() == IdemCheck::Fresh {
            world.apply(&s);
            mgr.record_step(txn, s.clone()).unwrap();
        }
        // Retry with the same key (network flaked, agent retries): no re-apply.
        let cached = mgr.check_idempotent("order-42", &fp).unwrap();
        assert_eq!(cached, IdemCheck::Replay(Value::text("ok")));
        if cached == IdemCheck::Fresh {
            world.apply(&s);
        }
        assert_eq!(world.apply_count, 1, "the transfer must happen exactly once");
        assert_eq!(world.balances["acct"], 950);
    }

    #[test]
    fn abort_compensates_in_exact_reverse_order() {
        let mut mgr = TxnManager::new();
        let mut world = FakeWorld::default();
        let txn = mgr.begin("agent", vec![], 0);
        for (i, tool) in ["file.write", "cal.create", "note.append"].iter().enumerate() {
            let s = step(tool, Compensability::Full, &format!("k{i}"), 0);
            world.apply(&s);
            mgr.record_step(txn, s).unwrap();
        }
        let applied = mgr.abort(txn).unwrap();
        for s in applied.iter().rev() {
            world.compensate(s).unwrap();
        }
        let undos: Vec<&str> = world
            .log
            .iter()
            .filter(|l| l.starts_with("undo:"))
            .map(|l| l.as_str())
            .collect();
        assert_eq!(undos, vec!["undo:note.append", "undo:cal.create", "undo:file.write"]);
        assert_eq!(mgr.state(txn), Some(TxnState::Aborted));
    }

    #[test]
    fn failed_precondition_means_the_transaction_never_starts() {
        let mut mgr = TxnManager::new();
        let pre = vec![Condition::new("slot free", Predicate::SlotFree("cal:mon-9am".into()))];
        let txn = mgr.begin("agent", pre, 0);
        let facts = FactBase::new(); // slot is NOT free
        let err = mgr.check_preconditions(txn, &facts).unwrap_err();
        assert_eq!(err, TxnError::PreconditionFailed { name: "slot free".into() });
        let ok_facts = FactBase::new().with_slot_free("cal:mon-9am");
        assert!(mgr.check_preconditions(txn, &ok_facts).is_ok());
    }

    #[test]
    fn irreversible_step_is_staged_not_dispatched_during_cooling_off() {
        let mut mgr = TxnManager::new();
        let mut world = FakeWorld::default();
        let txn = mgr.begin("agent", vec![], 1_000);
        let staged = StagedStep {
            tool: "bank.transfer".into(),
            resource: "acct".into(),
            args: Value::map(vec![("amount", Value::int(50))]),
            idempotency_key: "pay-1".into(),
        };
        mgr.stage_irreversible(txn, staged, 10_000, 1_000).unwrap();
        assert_eq!(mgr.state(txn), Some(TxnState::PendingCoolingOff));
        assert_eq!(world.apply_count, 0, "nothing reached the world yet");
        // Commit too early without user confirmation: refused.
        let err = mgr.begin_commit(txn, 5_000, false).unwrap_err();
        assert_eq!(err, TxnError::CoolingOffActive { remaining_ms: 6_000 });
        // After the deadline it releases for dispatch.
        let released = mgr.begin_commit(txn, 11_000, false).unwrap();
        assert_eq!(released.len(), 1);
        let applied = step("bank.transfer", Compensability::Irreversible, "pay-1", 11_000);
        world.apply(&applied);
        mgr.finish_commit(txn, vec![applied]).unwrap();
        assert_eq!(mgr.state(txn), Some(TxnState::Committed));
        assert_eq!(world.balances["acct"], 950);
    }

    #[test]
    fn cancelling_during_cooling_off_costs_nothing() {
        let mut mgr = TxnManager::new();
        let world = FakeWorld::default();
        let txn = mgr.begin("agent", vec![], 0);
        mgr.stage_irreversible(
            txn,
            StagedStep {
                tool: "bank.transfer".into(),
                resource: "acct".into(),
                args: Value::Null,
                idempotency_key: "pay-2".into(),
            },
            10_000,
            0,
        )
        .unwrap();
        let applied = mgr.abort(txn).unwrap();
        assert!(applied.is_empty());
        assert_eq!(world.apply_count, 0);
        assert_eq!(mgr.state(txn), Some(TxnState::Aborted));
    }

    #[test]
    fn explicit_user_confirmation_ends_cooling_off_early() {
        let mut mgr = TxnManager::new();
        let txn = mgr.begin("agent", vec![], 0);
        mgr.stage_irreversible(
            txn,
            StagedStep {
                tool: "mail.send".into(),
                resource: "draft-1".into(),
                args: Value::Null,
                idempotency_key: "send-1".into(),
            },
            60_000,
            0,
        )
        .unwrap();
        let released = mgr.begin_commit(txn, 1_000, true).unwrap();
        assert_eq!(released.len(), 1);
    }

    #[test]
    fn undo_plan_reverses_and_marks_undone() {
        let mut mgr = TxnManager::new();
        let mut world = FakeWorld::default();
        let txn = mgr.begin("agent", vec![], 0);
        let s = step("bank.transfer", Compensability::Irreversible, "t-1", 0);
        world.apply(&s);
        mgr.record_step(txn, s).unwrap();
        mgr.begin_commit(txn, 0, false).unwrap();
        mgr.finish_commit(txn, vec![]).unwrap();
        let plan = mgr.undo_plan(txn).unwrap();
        assert_eq!(plan.len(), 1);
        // compensation_status tells the kernel this one can never be undone.
        assert_eq!(compensation_status(&plan[0], 0), CompStatus::Never);
        mgr.mark_undone(txn).unwrap();
        assert_eq!(mgr.state(txn), Some(TxnState::Undone));
    }

    #[test]
    fn partial_compensation_window_expires() {
        let s = step("mail.send", Compensability::Partial { window_ms: 30_000 }, "s-1", 1_000);
        assert_eq!(compensation_status(&s, 20_000), CompStatus::Yes);
        assert_eq!(compensation_status(&s, 31_001), CompStatus::WindowExpired);
        let f = step("file.write", Compensability::Full, "f-1", 0);
        assert_eq!(compensation_status(&f, u64::MAX - 1), CompStatus::Yes);
    }

    #[test]
    fn wrong_state_operations_are_rejected() {
        let mut mgr = TxnManager::new();
        let txn = mgr.begin("agent", vec![], 0);
        assert!(matches!(mgr.undo_plan(txn), Err(TxnError::WrongState { .. })));
        mgr.abort(txn).unwrap();
        assert!(matches!(mgr.abort(txn), Err(TxnError::WrongState { .. })));
        assert!(matches!(mgr.begin_commit(999, 0, false), Err(TxnError::NotFound { .. })));
    }

    #[test]
    fn record_step_into_missing_or_closed_txn_leaves_no_idem_record() {
        let mut mgr = TxnManager::new();
        // Missing transaction.
        let err = mgr.record_step(9_999, step("cal.create", Compensability::Full, "k-missing", 0));
        assert_eq!(err, Err(TxnError::NotFound { id: 9_999 }));
        assert_eq!(
            mgr.check_idempotent("k-missing", "any").unwrap(),
            IdemCheck::Fresh,
            "no phantom idempotency record"
        );

        // Closed (aborted) transaction.
        let txn = mgr.begin("agent", vec![], 0);
        mgr.abort(txn).unwrap();
        let err = mgr.record_step(txn, step("cal.create", Compensability::Full, "k-closed", 0));
        assert_eq!(err, Err(TxnError::WrongState { id: txn, state: TxnState::Aborted }));
        assert_eq!(mgr.check_idempotent("k-closed", "any").unwrap(), IdemCheck::Fresh);
        assert!(mgr.get(txn).unwrap().applied.is_empty(), "step was not booked");
    }

    #[test]
    fn empty_idempotency_key_is_never_recorded_or_matched() {
        let mut mgr = TxnManager::new();
        let txn = mgr.begin("agent", vec![], 0);
        mgr.record_step(txn, step("cal.create", Compensability::Full, "", 0)).unwrap();
        assert_eq!(
            mgr.check_idempotent("", "any").unwrap(),
            IdemCheck::Fresh,
            "empty key means no idempotency requested"
        );
        assert_eq!(mgr.get(txn).unwrap().applied.len(), 1, "the step itself is still booked");
    }

    #[test]
    fn check_actable_requires_own_in_flight_txn() {
        let mut mgr = TxnManager::new();
        let txn = mgr.begin("agent", vec![], 0);
        assert!(mgr.check_actable(txn, "agent").is_ok());
        assert!(matches!(mgr.check_actable(txn, "other"), Err(TxnError::WrongAgent { .. })));
        assert_eq!(mgr.check_actable(9_999, "agent"), Err(TxnError::NotFound { id: 9_999 }));
        mgr.abort(txn).unwrap();
        assert_eq!(
            mgr.check_actable(txn, "agent"),
            Err(TxnError::WrongState { id: txn, state: TxnState::Aborted })
        );
    }

    #[test]
    fn same_key_different_step_is_conflict_not_replay() {
        let mut mgr = TxnManager::new();
        let txn = mgr.begin("agent", vec![], 0);
        mgr.record_step(txn, step("bank.transfer", Compensability::Full, "pay-9", 0)).unwrap();
        // Same key, different amount: must not replay the first receipt.
        let other_args = Value::map(vec![("amount", Value::int(5_000))]);
        let fp = idempotency_fingerprint("agent", "bank.transfer", "acct", &other_args);
        assert_eq!(
            mgr.check_idempotent("pay-9", &fp),
            Err(TxnError::IdempotencyConflict { key: "pay-9".into() })
        );
        // Same key and step, different agent: a key is not a bearer token.
        let s = step("bank.transfer", Compensability::Full, "pay-9", 0);
        let fp_other = idempotency_fingerprint("mallory", &s.tool, &s.resource, &s.args);
        assert!(matches!(
            mgr.check_idempotent("pay-9", &fp_other),
            Err(TxnError::IdempotencyConflict { .. })
        ));
        // Booking a second, different step under the seen key is refused
        // and leaves the transaction untouched.
        let mut dup = step("bank.transfer", Compensability::Full, "pay-9", 0);
        dup.args = other_args;
        assert!(matches!(mgr.record_step(txn, dup), Err(TxnError::IdempotencyConflict { .. })));
        assert_eq!(mgr.get(txn).unwrap().applied.len(), 1);
    }

    #[test]
    fn staged_step_owns_its_key_during_cooling_off() {
        let mut mgr = TxnManager::new();
        let txn = mgr.begin("agent", vec![], 0);
        let staged = StagedStep {
            tool: "bank.transfer".into(),
            resource: "acct".into(),
            args: Value::map(vec![("amount", Value::int(50))]),
            idempotency_key: "pay-10".into(),
        };
        mgr.stage_irreversible(txn, staged.clone(), 10_000, 0).unwrap();
        // A retry during the window sees Pending, and re-staging the
        // same step is a no-op — commit will dispatch exactly once.
        let fp = idempotency_fingerprint("agent", &staged.tool, &staged.resource, &staged.args);
        assert_eq!(
            mgr.check_idempotent("pay-10", &fp).unwrap(),
            IdemCheck::Pending(Value::text("pending:cooling-off"))
        );
        mgr.stage_irreversible(txn, staged, 10_000, 1_000).unwrap();
        assert_eq!(mgr.get(txn).unwrap().staged.len(), 1, "no duplicate staged copy");
        // Dispatch at commit upgrades the claim to a replayable receipt.
        let released = mgr.begin_commit(txn, 11_000, false).unwrap();
        assert_eq!(released.len(), 1);
        mgr.finish_commit(
            txn,
            vec![step("bank.transfer", Compensability::Irreversible, "pay-10", 11_000)],
        )
        .unwrap();
        assert_eq!(
            mgr.check_idempotent("pay-10", &fp).unwrap(),
            IdemCheck::Replay(Value::text("ok"))
        );
    }

    #[test]
    fn abort_burns_applied_keys_and_frees_pending_ones() {
        let mut mgr = TxnManager::new();
        let txn = mgr.begin("agent", vec![], 0);
        let applied = step("cal.create", Compensability::Full, "evt-9", 0);
        mgr.record_step(txn, applied.clone()).unwrap();
        mgr.stage_irreversible(
            txn,
            StagedStep {
                tool: "bank.transfer".into(),
                resource: "acct".into(),
                args: Value::Null,
                idempotency_key: "pay-11".into(),
            },
            10_000,
            0,
        )
        .unwrap();
        mgr.abort(txn).unwrap();
        // Applied-then-compensated: the receipt must never replay.
        let fp = idempotency_fingerprint("agent", &applied.tool, &applied.resource, &applied.args);
        assert_eq!(
            mgr.check_idempotent("evt-9", &fp),
            Err(TxnError::IdempotencyRolledBack { key: "evt-9".into() })
        );
        // Staged-but-never-dispatched: the key is free for an explicit
        // retry under a fresh transaction.
        let fp2 = idempotency_fingerprint("agent", "bank.transfer", "acct", &Value::Null);
        assert_eq!(mgr.check_idempotent("pay-11", &fp2).unwrap(), IdemCheck::Fresh);
    }

    #[test]
    fn undo_burns_the_keys_it_compensated() {
        let mut mgr = TxnManager::new();
        let txn = mgr.begin("agent", vec![], 0);
        let s = step("cal.create", Compensability::Full, "evt-10", 0);
        mgr.record_step(txn, s.clone()).unwrap();
        mgr.begin_commit(txn, 0, false).unwrap();
        mgr.finish_commit(txn, vec![]).unwrap();
        let fp = idempotency_fingerprint("agent", &s.tool, &s.resource, &s.args);
        assert!(matches!(mgr.check_idempotent("evt-10", &fp).unwrap(), IdemCheck::Replay(_)));
        mgr.undo_plan(txn).unwrap();
        mgr.mark_undone(txn).unwrap();
        assert_eq!(
            mgr.check_idempotent("evt-10", &fp),
            Err(TxnError::IdempotencyRolledBack { key: "evt-10".into() })
        );
    }
}
