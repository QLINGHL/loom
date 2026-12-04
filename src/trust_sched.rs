//! Trust scheduling (doc ch. 9, scheduler ⑤): treat security as a quota.
//!
//! Permissions are not a static gate but a resource handed out gradually
//! over the life of a task and revocable at any moment:
//!
//! * An agent **starts with the minimum** — e.g. read these three files —
//!   and earns wider scopes only as the task advances and the user confirms.
//! * Each stage of a [`TrustPlan`] declares its scope, the gate that unlocks
//!   it, and a short lease. Escalation is strictly sequential: no skipping
//!   stages, no widening beyond the declared next stage, and the current
//!   grant must still be live when escalating (a lapsed lease means the
//!   task restarts from stage 0 instead of silently continuing).
//! * **Task end is immediate expiry** — [`TrustScheduler::end_task`]
//!   revokes every token the task was ever issued, so a compromised agent
//!   holds at most a soon-to-expire, narrowly-scoped ticket.
//! * Negative capabilities (doc ch. 13) still bind every stage: a stage
//!   whose scope intersects a deny rule refuses to escalate, and a deny
//!   added later invalidates already-issued grants at verification time.
//! * The chapter's two metrics are exposed directly: the privilege
//!   escalation rate ([`TrustScheduler::escalation_rate`], refused upgrade
//!   attempts over all upgrade attempts) and the blast radius
//!   ([`TrustScheduler::blast_radius`], what an attacker would hold if
//!   this task were compromised right now).
//!
//! The scheduler issues fresh root tokens per stage through
//! [`CapabilityAuthority`]; it never attenuates one stage into the next,
//! because stages may legitimately span different tools (read, then write,
//! then send) and attenuation can only narrow within one tool.

use crate::capabilities::{CapError, Capability, CapabilityAuthority, Scope};
use std::collections::{BTreeSet, HashMap, HashSet};

/// What unlocks the next stage of a trust plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gate {
    /// Stage 0 only: no gate, the task starts here.
    Start,
    /// The user explicitly confirmed the escalation.
    UserConfirmed,
    /// A named task milestone was recorded (see
    /// [`TrustScheduler::record_milestone`]).
    Milestone(&'static str),
}

/// One step of a trust plan: the scope the agent earns at this stage, the
/// gate that unlocks it, and how long the issued token lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage {
    pub name: &'static str,
    pub scope: Scope,
    pub gate: Gate,
    pub ttl_ms: u64,
}

impl Stage {
    pub fn new(name: &'static str, scope: Scope, gate: Gate, ttl_ms: u64) -> Self {
        Stage { name, scope, gate, ttl_ms }
    }
}

/// The ordered escalation ladder for one task. Stage 0 must be gated by
/// [`Gate::Start`]; every later stage needs a real gate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustPlan {
    pub stages: Vec<Stage>,
}

impl TrustPlan {
    pub fn new(stages: Vec<Stage>) -> Self {
        TrustPlan { stages }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrustError {
    /// No task with this id is known to the scheduler.
    UnknownTask { task: String },
    /// A task with this id is already active.
    TaskAlreadyActive { task: String },
    /// The plan has no stages at all.
    PlanEmpty,
    /// Stage 0 is not gated by `Gate::Start`, or a later stage is.
    PlanInvalid { reason: &'static str },
    /// The task already ended; its grants are revoked.
    TaskFinished { task: String },
    /// The presented gate does not unlock the next stage (or the required
    /// milestone was never recorded).
    GateNotSatisfied { stage: &'static str },
    /// There is no further stage to escalate to.
    NoFurtherStage,
    /// The next stage's scope intersects a negative-capability deny rule.
    StageDenied { stage: &'static str },
    /// The grant the task currently holds no longer verifies (expired,
    /// revoked, or denied since issue) — escalating a dead grant is
    /// refused; restart the task instead.
    GrantInvalid(CapError),
}

impl std::fmt::Display for TrustError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrustError::UnknownTask { task } => write!(f, "unknown task {task}"),
            TrustError::TaskAlreadyActive { task } => write!(f, "task {task} is already active"),
            TrustError::PlanEmpty => write!(f, "trust plan has no stages"),
            TrustError::PlanInvalid { reason } => write!(f, "invalid trust plan: {reason}"),
            TrustError::TaskFinished { task } => write!(f, "task {task} already ended"),
            TrustError::GateNotSatisfied { stage } => {
                write!(f, "gate not satisfied for stage {stage}")
            }
            TrustError::NoFurtherStage => write!(f, "already at the last stage"),
            TrustError::StageDenied { stage } => {
                write!(f, "stage {stage} is denied by a negative-capability rule")
            }
            TrustError::GrantInvalid(e) => write!(f, "current grant no longer valid: {e}"),
        }
    }
}
impl std::error::Error for TrustError {}

/// What an attacker would hold if this task were compromised right now
/// (doc ch. 9, metric "爆炸半径"): only grants that still verify count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlastRadius {
    /// Live (unexpired, unrevoked, undenied) tokens held for this task.
    pub live_tokens: usize,
    /// Distinct resources covered by those live tokens.
    pub resources: usize,
    /// Distinct effects covered by those live tokens.
    pub effects: usize,
}

struct TaskState {
    agent: String,
    plan: TrustPlan,
    /// Index of the most recently issued stage.
    current: usize,
    /// Every token ever issued for this task, in issue order.
    issued: Vec<Capability>,
    milestones: HashSet<&'static str>,
    finished: bool,
    advance_attempts: u64,
    denied_attempts: u64,
}

/// The trust scheduler (doc ch. 9, scheduler ⑤). Owns the
/// [`CapabilityAuthority`] it issues through, so every grant it hands out
/// is a signed, short-lived, revocable token — never a bare permission.
pub struct TrustScheduler {
    authority: CapabilityAuthority,
    tasks: HashMap<String, TaskState>,
}

impl TrustScheduler {
    pub fn new(authority: CapabilityAuthority) -> Self {
        TrustScheduler { authority, tasks: HashMap::new() }
    }

    /// Verify a token through the scheduler's authority (convenience for
    /// callers that hold a grant but not the authority).
    pub fn verify(&self, cap: &Capability) -> Result<(), CapError> {
        self.authority.verify(cap)
    }

    fn validate_plan(plan: &TrustPlan) -> Result<(), TrustError> {
        if plan.stages.is_empty() {
            return Err(TrustError::PlanEmpty);
        }
        if plan.stages[0].gate != Gate::Start {
            return Err(TrustError::PlanInvalid { reason: "stage 0 must be gated by Start" });
        }
        if plan.stages[1..].iter().any(|s| s.gate == Gate::Start) {
            return Err(TrustError::PlanInvalid {
                reason: "only stage 0 may be gated by Start",
            });
        }
        Ok(())
    }

    /// Start a task: issue the stage-0 (minimum) grant. A finished task id
    /// may be reused for a fresh run; an active one may not.
    pub fn start_task(
        &mut self,
        agent: &str,
        task_id: &str,
        plan: TrustPlan,
    ) -> Result<Capability, TrustError> {
        Self::validate_plan(&plan)?;
        if let Some(t) = self.tasks.get(task_id) {
            if !t.finished {
                return Err(TrustError::TaskAlreadyActive { task: task_id.to_string() });
            }
        }
        let stage = &plan.stages[0];
        if self.authority.is_denied(&stage.scope) {
            return Err(TrustError::StageDenied { stage: stage.name });
        }
        let cap = self.authority.issue(agent, stage.scope.clone(), stage.ttl_ms);
        self.tasks.insert(
            task_id.to_string(),
            TaskState {
                agent: agent.to_string(),
                plan,
                current: 0,
                issued: vec![cap.clone()],
                milestones: HashSet::new(),
                finished: false,
                advance_attempts: 0,
                denied_attempts: 0,
            },
        );
        Ok(cap)
    }

    /// Record that the task reached a named milestone. Milestones are the
    /// evidence [`Gate::Milestone`] stages check against.
    pub fn record_milestone(
        &mut self,
        task_id: &str,
        milestone: &'static str,
    ) -> Result<(), TrustError> {
        let task = self
            .tasks
            .get_mut(task_id)
            .ok_or_else(|| TrustError::UnknownTask { task: task_id.to_string() })?;
        if task.finished {
            return Err(TrustError::TaskFinished { task: task_id.to_string() });
        }
        task.milestones.insert(milestone);
        Ok(())
    }

    /// Escalate the task to its next stage. `gate` is the evidence the
    /// caller presents for this step: `Gate::UserConfirmed` when the user
    /// just confirmed, `Gate::Milestone(name)` when the task reached that
    /// milestone. The evidence must match the next stage's declared gate,
    /// and the milestone must have been recorded first. Every refusal is
    /// counted toward the escalation rate.
    pub fn advance(
        &mut self,
        task_id: &str,
        gate: &Gate,
    ) -> Result<Capability, TrustError> {
        let task = self
            .tasks
            .get_mut(task_id)
            .ok_or_else(|| TrustError::UnknownTask { task: task_id.to_string() })?;
        task.advance_attempts += 1;
        let deny = |task: &mut TaskState| {
            task.denied_attempts += 1;
        };
        if task.finished {
            deny(task);
            return Err(TrustError::TaskFinished { task: task_id.to_string() });
        }
        let next_idx = task.current + 1;
        if next_idx >= task.plan.stages.len() {
            deny(task);
            return Err(TrustError::NoFurtherStage);
        }
        let next = task.plan.stages[next_idx].clone();
        let gate_ok = match (&next.gate, gate) {
            (Gate::UserConfirmed, Gate::UserConfirmed) => true,
            (Gate::Milestone(want), Gate::Milestone(got)) => {
                want == got && task.milestones.contains(want)
            }
            _ => false,
        };
        if !gate_ok {
            deny(task);
            return Err(TrustError::GateNotSatisfied { stage: next.name });
        }
        // The grant being escalated from must still be live: a lapsed lease
        // means the task restarts, it does not silently continue upward.
        if let Some(current_cap) = task.issued.last() {
            if let Err(e) = self.authority.verify(current_cap) {
                deny(task);
                return Err(TrustError::GrantInvalid(e));
            }
        }
        if self.authority.is_denied(&next.scope) {
            deny(task);
            return Err(TrustError::StageDenied { stage: next.name });
        }
        let cap = self.authority.issue(&task.agent, next.scope.clone(), next.ttl_ms);
        task.issued.push(cap.clone());
        task.current = next_idx;
        Ok(cap)
    }

    /// End a task: revoke every token it was ever issued, immediately.
    /// A finished task holds nothing an attacker could use.
    pub fn end_task(&mut self, task_id: &str) -> Result<(), TrustError> {
        let task = self
            .tasks
            .get_mut(task_id)
            .ok_or_else(|| TrustError::UnknownTask { task: task_id.to_string() })?;
        if task.finished {
            return Err(TrustError::TaskFinished { task: task_id.to_string() });
        }
        for cap in &task.issued {
            self.authority.revoke(cap.id());
        }
        task.finished = true;
        Ok(())
    }

    /// Name of the stage the task currently holds, if any.
    pub fn current_stage(&self, task_id: &str) -> Result<&'static str, TrustError> {
        let task = self
            .tasks
            .get(task_id)
            .ok_or_else(|| TrustError::UnknownTask { task: task_id.to_string() })?;
        Ok(task.plan.stages[task.current].name)
    }

    /// The blast radius of this task right now (doc ch. 9): what a
    /// compromise of the task would hand over. Zero after `end_task`.
    pub fn blast_radius(&self, task_id: &str) -> Result<BlastRadius, TrustError> {
        let task = self
            .tasks
            .get(task_id)
            .ok_or_else(|| TrustError::UnknownTask { task: task_id.to_string() })?;
        let mut resources: BTreeSet<&str> = BTreeSet::new();
        let mut effects = BTreeSet::new();
        let mut live_tokens = 0;
        for cap in &task.issued {
            if self.authority.verify(cap).is_ok() {
                live_tokens += 1;
                resources.extend(cap.scope().resources.iter().map(|r| r.as_str()));
                effects.extend(cap.scope().effects.iter().copied());
            }
        }
        Ok(BlastRadius { live_tokens, resources: resources.len(), effects: effects.len() })
    }

    /// Privilege-escalation rate (doc ch. 9, metric "越权率"): refused
    /// upgrade attempts over all upgrade attempts for this task. `0.0`
    /// when no escalation has been attempted.
    pub fn escalation_rate(&self, task_id: &str) -> Result<f64, TrustError> {
        let task = self
            .tasks
            .get(task_id)
            .ok_or_else(|| TrustError::UnknownTask { task: task_id.to_string() })?;
        if task.advance_attempts == 0 {
            return Ok(0.0);
        }
        Ok(task.denied_attempts as f64 / task.advance_attempts as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::{DenyRule, Scope};
    use crate::typesys::Effect;
    use crate::ManualClock;
    use std::rc::Rc;

    fn scheduler() -> (TrustScheduler, Rc<ManualClock>) {
        let clock = Rc::new(ManualClock::new(1_000_000));
        let auth = CapabilityAuthority::new(b"kernel-secret".to_vec(), clock.clone());
        (TrustScheduler::new(auth), clock)
    }

    fn plan() -> TrustPlan {
        TrustPlan::new(vec![
            Stage::new(
                "read-only",
                Scope::new("file.read", &["/docs/a.txt"], &[Effect::Read]),
                Gate::Start,
                600_000,
            ),
            Stage::new(
                "write-draft",
                Scope::new("file.write", &["/docs/a.txt"], &[Effect::Write]),
                Gate::UserConfirmed,
                600_000,
            ),
            Stage::new(
                "send",
                Scope::new("mail.send", &["/docs/a.txt"], &[Effect::Send]),
                Gate::Milestone("plan-approved"),
                300_000,
            ),
        ])
    }

    #[test]
    fn starts_with_minimum_scope_only() {
        let (mut sched, _) = scheduler();
        let cap = sched.start_task("agent-1", "task-1", plan()).unwrap();
        assert_eq!(cap.scope().tool, "file.read");
        assert_eq!(cap.scope().resources.len(), 1);
        assert_eq!(sched.current_stage("task-1").unwrap(), "read-only");
        assert!(sched.verify(&cap).is_ok());
    }

    #[test]
    fn advance_without_user_confirmation_is_refused() {
        let (mut sched, _) = scheduler();
        sched.start_task("agent-1", "task-1", plan()).unwrap();
        // Wrong evidence: a milestone claim does not unlock a confirmation gate.
        assert_eq!(
            sched.advance("task-1", &Gate::Milestone("plan-approved")),
            Err(TrustError::GateNotSatisfied { stage: "write-draft" })
        );
        assert_eq!(sched.current_stage("task-1").unwrap(), "read-only");
        // Still at stage 0: no wider token was issued.
        assert_eq!(sched.blast_radius("task-1").unwrap().live_tokens, 1);
        assert_eq!(sched.escalation_rate("task-1").unwrap(), 1.0);
    }

    #[test]
    fn milestone_must_be_recorded_before_it_unlocks() {
        let (mut sched, _) = scheduler();
        sched.start_task("agent-1", "task-1", plan()).unwrap();
        sched.advance("task-1", &Gate::UserConfirmed).unwrap();
        // "plan-approved" was never recorded, so presenting it is refused.
        assert_eq!(
            sched.advance("task-1", &Gate::Milestone("plan-approved")),
            Err(TrustError::GateNotSatisfied { stage: "send" })
        );
        sched.record_milestone("task-1", "plan-approved").unwrap();
        let cap = sched.advance("task-1", &Gate::Milestone("plan-approved")).unwrap();
        assert_eq!(cap.scope().tool, "mail.send");
        assert_eq!(sched.current_stage("task-1").unwrap(), "send");
    }

    #[test]
    fn cannot_skip_a_stage() {
        let (mut sched, _) = scheduler();
        sched.start_task("agent-1", "task-1", plan()).unwrap();
        // The next stage is "write-draft" (confirmation gate); presenting
        // the "send" stage's milestone evidence does not jump over it.
        sched.record_milestone("task-1", "plan-approved").unwrap();
        assert_eq!(
            sched.advance("task-1", &Gate::Milestone("plan-approved")),
            Err(TrustError::GateNotSatisfied { stage: "write-draft" })
        );
        assert_eq!(sched.current_stage("task-1").unwrap(), "read-only");
    }

    #[test]
    fn end_task_revokes_everything_immediately() {
        let (mut sched, _) = scheduler();
        let first = sched.start_task("agent-1", "task-1", plan()).unwrap();
        let second = sched.advance("task-1", &Gate::UserConfirmed).unwrap();
        assert_eq!(sched.blast_radius("task-1").unwrap().live_tokens, 2);
        sched.end_task("task-1").unwrap();
        assert!(matches!(sched.verify(&first), Err(CapError::Revoked { .. })));
        assert!(matches!(sched.verify(&second), Err(CapError::Revoked { .. })));
        assert_eq!(sched.blast_radius("task-1").unwrap(), BlastRadius::default());
        // Nothing further can be done with a finished task.
        assert_eq!(
            sched.advance("task-1", &Gate::UserConfirmed),
            Err(TrustError::TaskFinished { task: "task-1".to_string() })
        );
    }

    #[test]
    fn deny_rule_blocks_the_stage_it_covers() {
        let clock = Rc::new(ManualClock::new(1_000_000));
        let mut auth = CapabilityAuthority::new(b"kernel-secret".to_vec(), clock);
        // Enterprise policy lands before the task starts: no agent sends mail.
        auth.add_deny(DenyRule::for_tool("mail.send", ""));
        let mut sched = TrustScheduler::new(auth);
        sched.start_task("agent-1", "task-1", plan()).unwrap();
        sched.advance("task-1", &Gate::UserConfirmed).unwrap();
        sched.record_milestone("task-1", "plan-approved").unwrap();
        assert_eq!(
            sched.advance("task-1", &Gate::Milestone("plan-approved")),
            Err(TrustError::StageDenied { stage: "send" })
        );
        assert_eq!(sched.current_stage("task-1").unwrap(), "write-draft");
    }

    #[test]
    fn deny_rule_added_mid_task_binds_issued_grants() {
        let clock = Rc::new(ManualClock::new(1_000_000));
        let auth = CapabilityAuthority::new(b"kernel-secret".to_vec(), clock);
        let mut sched = TrustScheduler::new(auth);
        let first = sched.start_task("agent-1", "task-1", plan()).unwrap();
        assert!(sched.verify(&first).is_ok());
        // Policy lands mid-task: the read grant stops verifying, and the
        // blast radius drops even before the task ends.
        sched.authority.add_deny(DenyRule::for_tool("file.read", "/docs"));
        assert_eq!(sched.verify(&first), Err(CapError::Denied));
        assert_eq!(sched.blast_radius("task-1").unwrap().live_tokens, 0);
    }

    #[test]
    fn expired_current_grant_blocks_escalation() {
        let (mut sched, clock) = scheduler();
        sched.start_task("agent-1", "task-1", plan()).unwrap();
        clock.advance(600_000); // stage-0 lease lapses.
        assert!(matches!(
            sched.advance("task-1", &Gate::UserConfirmed),
            Err(TrustError::GrantInvalid(CapError::Expired { .. }))
        ));
        assert_eq!(sched.current_stage("task-1").unwrap(), "read-only");
    }

    #[test]
    fn blast_radius_grows_with_escalation() {
        let (mut sched, _) = scheduler();
        sched.start_task("agent-1", "task-1", plan()).unwrap();
        let r0 = sched.blast_radius("task-1").unwrap();
        assert_eq!((r0.live_tokens, r0.resources, r0.effects), (1, 1, 1));
        sched.advance("task-1", &Gate::UserConfirmed).unwrap();
        let r1 = sched.blast_radius("task-1").unwrap();
        assert_eq!((r1.live_tokens, r1.resources, r1.effects), (2, 1, 2));
        sched.record_milestone("task-1", "plan-approved").unwrap();
        sched.advance("task-1", &Gate::Milestone("plan-approved")).unwrap();
        let r2 = sched.blast_radius("task-1").unwrap();
        assert_eq!((r2.live_tokens, r2.resources, r2.effects), (3, 1, 3));
    }

    #[test]
    fn invalid_plans_are_rejected() {
        let (mut sched, _) = scheduler();
        assert_eq!(sched.start_task("a", "t", TrustPlan::new(vec![])), Err(TrustError::PlanEmpty));
        let no_start = TrustPlan::new(vec![Stage::new(
            "x",
            Scope::new("file.read", &["/docs"], &[Effect::Read]),
            Gate::UserConfirmed,
            60_000,
        )]);
        assert!(matches!(
            sched.start_task("a", "t", no_start),
            Err(TrustError::PlanInvalid { .. })
        ));
        // A later stage gated by Start is also invalid.
        let late_start = TrustPlan::new(vec![
            Stage::new(
                "x",
                Scope::new("file.read", &["/docs"], &[Effect::Read]),
                Gate::Start,
                60_000,
            ),
            Stage::new(
                "y",
                Scope::new("file.read", &["/docs"], &[Effect::Read]),
                Gate::Start,
                60_000,
            ),
        ]);
        assert!(matches!(
            sched.start_task("a", "t", late_start),
            Err(TrustError::PlanInvalid { .. })
        ));
    }

    #[test]
    fn unknown_task_and_double_start() {
        let (mut sched, _) = scheduler();
        assert!(matches!(
            sched.advance("nope", &Gate::UserConfirmed),
            Err(TrustError::UnknownTask { .. })
        ));
        sched.start_task("agent-1", "task-1", plan()).unwrap();
        assert!(matches!(
            sched.start_task("agent-1", "task-1", plan()),
            Err(TrustError::TaskAlreadyActive { .. })
        ));
        // After the task ends the id may be reused for a fresh run.
        sched.end_task("task-1").unwrap();
        assert!(sched.start_task("agent-1", "task-1", plan()).is_ok());
    }
}
