//! The watchdog ladder (doc ch. 21 open problem 3): a long task that
//! looks stuck must not be killed by one model judgement.
//!
//! Doc ch. 16 gives the detection — state fingerprint plus semantic
//! distance to the postcondition — and [`crate::watchdog::GuardedWatchdog`]
//! already turns it into a two-way verdict: reprieve on a grace window,
//! confirm only after repeated non-shrinking rechecks. But the verdict is
//! still binary, and the distance itself is a model judgement that can be
//! wrong. A single misjudgement at the end of that chain kills a task
//! that was progressing normally. That is open problem 3.
//!
//! The ladder replaces the binary kill with graduated escalation. A
//! confirmed stall climbs one rung at a time, and every rung below the
//! terminal one is reversible — real progress steps the ladder back
//! down:
//!
//! 1. [`LadderAction::Nudge`] — grant a longer observation window and
//!    demand a progress heartbeat. The cheapest probe: no strategy
//!    change, no pause, no human involved.
//! 2. [`LadderAction::SwitchStrategy`] — change strategy, or fall back
//!    to the deterministic path (a macro, ch. 4). The task keeps
//!    running under a different strategy.
//! 3. [`LadderAction::CheckpointAndEscalate`] — checkpoint, pause, and
//!    hand the decision to a human, with the stall evidence attached.
//!    The ladder never kills from this rung.
//! 4. [`LadderAction::Abort`] — terminal, and reachable only through
//!    the kill gate below.
//!
//! The kill gate is the answer to "the model may judge wrong": the
//! ladder auto-aborts only when the stall has been confirmed by
//! **independent evidence** — either the frozen-fingerprint signal
//! confirmed twice (two separate trips, each after a fresh window), or
//! the frozen-fingerprint signal and the semantic-churn signal both
//! confirmed at least once. A stall seen by only one signal — in
//! particular a semantic-only stall, where the agent is visibly still
//! doing something — parks the ladder at human escalation instead of
//! killing: [`LadderVerdict::ParkedAtEscalation`]. Parked is sticky
//! until real progress is observed or the ladder is explicitly reset;
//! only a human resumes or aborts a parked task.
//!
//! Long tasks get a wider ladder: [`WatchdogLadder::for_long_task`]
//! doubles the fingerprint window and prepends an extra Nudge rung, so
//! a task that declares itself long is given more time and one more
//! free probe before any strategy change.
//!
//! An episode is the stretch of rounds since the task first looked
//! suspicious (the first trip). It ends only when a round shows the
//! distance to the postcondition actually shrinking — genuine progress.
//! A `Progressing` verdict with a flat distance does not end it: the
//! inner guard emits those artefactually while its window resets after
//! a reprieve, and treating one as "healthy again" would erase the
//! episode mid-stall.
//!
//! The ladder owns only deterministic verdict logic. Like the
//! [`crate::watchdog`] guard it consumes distance estimates — from a
//! model judge or [`crate::watchdog::DeterministicJudge`] — and never
//! asks the model what to do about a stall.

use crate::watchdog::{Distance, GuardVerdict, GuardedWatchdog, SemanticJudge, TaskSnapshot};

/// One rung of the escalation ladder. The order is fixed: each rung is
/// strictly more disruptive than the previous one, and the terminal
/// rung is [`LadderAction::Abort`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LadderAction {
    /// Grant `extended_rounds` more rounds of observation and demand a
    /// progress heartbeat from the task. No strategy change, no pause.
    Nudge { extended_rounds: usize },
    /// Change strategy, or fall back to the deterministic path. The task
    /// keeps running; only how it proceeds changes.
    SwitchStrategy,
    /// Checkpoint the task, pause it, and escalate to a human with the
    /// stall evidence. The ladder never kills from this rung.
    CheckpointAndEscalate,
    /// Abort the task. Only ever issued when the kill gate passes.
    Abort,
}

/// What the ladder knows about the current stall episode, attached to
/// every escalation so the human (or the log) can judge it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StallEvidence {
    /// Confirmed stalls from the frozen-fingerprint signal.
    pub fingerprint_confirmations: usize,
    /// Confirmed stalls from the semantic-churn signal.
    pub semantic_confirmations: usize,
    /// Rounds observed since the current episode began (since the first
    /// trip after the task last showed genuine progress).
    pub rounds_in_episode: usize,
    /// Most recent distance to the postcondition, if any was observed.
    pub last_distance_remaining: Option<usize>,
}

/// The verdict of one guarded round through the ladder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LadderVerdict {
    /// The task showed genuine progress (distance shrank): the ladder
    /// resets to rung 0. Also returned for clean rounds before any
    /// episode began.
    Progressing,
    /// The inner guard tripped but reprieved the task. The current
    /// rung's action stays in effect; the ladder neither climbs nor
    /// resets.
    UnderObservation { rung: usize },
    /// The ladder climbed to a new rung; the caller must carry out the
    /// action. `rung` is 1-based: 1 is the first Nudge.
    Escalated { rung: usize, action: LadderAction, evidence: StallEvidence },
    /// The terminal rung was reached but the kill gate failed, so the
    /// ladder parked at human escalation instead of aborting. The task
    /// is paused; only a human (or an explicit [`WatchdogLadder::reset`]
    /// after real progress) moves it again. Repeated trips while parked
    /// return this same verdict with updated evidence.
    ParkedAtEscalation { evidence: StallEvidence },
}

/// A fingerprint watchdog with semantic recheck ([`GuardedWatchdog`])
/// wrapped in a graduated escalation ladder.
///
/// The ladder is driven one round at a time: each round the caller
/// supplies the task snapshot and the current distance estimate, and
/// the returned verdict says what the OS should do — nothing, keep
/// watching, carry out the rung's action, or (only via the kill gate)
/// abort.
#[derive(Debug)]
pub struct WatchdogLadder {
    guard: GuardedWatchdog,
    /// Rungs in climbing order; the last rung is always [`LadderAction::Abort`].
    rungs: Vec<LadderAction>,
    /// Rungs climbed: 0 means no action in effect.
    rung: usize,
    /// Stall verdicts in the current episode, split by which independent
    /// signal produced them — the kill gate reads these two counters.
    fingerprint_confirmations: usize,
    semantic_confirmations: usize,
    /// Whether the task is inside a stall episode (since the first trip
    /// after genuine progress).
    episode_active: bool,
    /// Rounds observed since the current episode began.
    rounds_in_episode: usize,
    last_distance: Option<usize>,
    /// True once the ladder parked at human escalation; sticky until
    /// real progress is observed or [`WatchdogLadder::reset`] is called.
    parked: bool,
    /// True once [`LadderAction::Abort`] has been issued; terminal.
    aborted: bool,
}

impl WatchdogLadder {
    /// Standard ladder for a task of unknown length: Nudge →
    /// SwitchStrategy → CheckpointAndEscalate → Abort. `window`,
    /// `grace` and `semantic_window` are the inner guard's parameters
    /// (see [`GuardedWatchdog::new`]).
    pub fn new(window: usize, grace: usize, semantic_window: usize) -> Self {
        WatchdogLadder {
            guard: GuardedWatchdog::new(window, grace, semantic_window),
            rungs: vec![
                LadderAction::Nudge { extended_rounds: window.max(1) },
                LadderAction::SwitchStrategy,
                LadderAction::CheckpointAndEscalate,
                LadderAction::Abort,
            ],
            rung: 0,
            fingerprint_confirmations: 0,
            semantic_confirmations: 0,
            episode_active: false,
            rounds_in_episode: 0,
            last_distance: None,
            parked: false,
            aborted: false,
        }
    }

    /// Ladder for a task that declares itself long: the fingerprint
    /// window is doubled and an extra Nudge rung is prepended, so the
    /// task gets more time and one more free probe before any strategy
    /// change. A long task is still killed by the same gate — it is
    /// given more rope, not immunity.
    pub fn for_long_task(window: usize, grace: usize, semantic_window: usize) -> Self {
        let wide = window.saturating_mul(2).max(1);
        WatchdogLadder {
            guard: GuardedWatchdog::new(wide, grace, semantic_window),
            rungs: vec![
                LadderAction::Nudge { extended_rounds: wide },
                LadderAction::Nudge { extended_rounds: wide },
                LadderAction::SwitchStrategy,
                LadderAction::CheckpointAndEscalate,
                LadderAction::Abort,
            ],
            rung: 0,
            fingerprint_confirmations: 0,
            semantic_confirmations: 0,
            episode_active: false,
            rounds_in_episode: 0,
            last_distance: None,
            parked: false,
            aborted: false,
        }
    }

    /// Rungs climbed so far (0 = no action in effect).
    pub fn rung(&self) -> usize {
        self.rung
    }

    /// Whether the ladder is parked at human escalation.
    pub fn is_parked(&self) -> bool {
        self.parked
    }

    /// Whether [`LadderAction::Abort`] has been issued.
    pub fn is_aborted(&self) -> bool {
        self.aborted
    }

    /// The kill gate (doc ch. 21 open problem 3): auto-abort needs
    /// independent confirmation — the frozen-fingerprint signal twice,
    /// or both signals at least once. A stall seen by only one signal
    /// never kills on its own; it parks at human escalation.
    fn kill_gate_passes(&self) -> bool {
        self.fingerprint_confirmations >= 2
            || (self.fingerprint_confirmations >= 1 && self.semantic_confirmations >= 1)
    }

    fn evidence(&self) -> StallEvidence {
        StallEvidence {
            fingerprint_confirmations: self.fingerprint_confirmations,
            semantic_confirmations: self.semantic_confirmations,
            rounds_in_episode: self.rounds_in_episode,
            last_distance_remaining: self.last_distance,
        }
    }

    /// Observe one round. See the module docs for what each verdict
    /// obliges the caller to do.
    pub fn observe(&mut self, snapshot: &TaskSnapshot, distance: &Distance) -> LadderVerdict {
        if self.aborted {
            return LadderVerdict::Escalated {
                rung: self.rung,
                action: LadderAction::Abort,
                evidence: self.evidence(),
            };
        }
        // Genuine progress is a shrinking distance (or a satisfied
        // postcondition), judged against the last distance seen — not
        // the verdict alone, which the inner guard also emits
        // artefactually while its window resets after a reprieve.
        let genuine_progress = self
            .last_distance
            .is_some_and(|prev| distance.remaining < prev)
            || distance.is_satisfied();
        match self.guard.observe(snapshot, distance) {
            GuardVerdict::Progressing => {
                if self.episode_active && genuine_progress {
                    self.reset();
                } else if self.episode_active {
                    self.rounds_in_episode += 1;
                }
                LadderVerdict::Progressing
            }
            GuardVerdict::Reprieved => {
                self.begin_episode_if_new();
                self.rounds_in_episode += 1;
                self.last_distance = Some(distance.remaining);
                if self.parked {
                    LadderVerdict::ParkedAtEscalation { evidence: self.evidence() }
                } else {
                    LadderVerdict::UnderObservation { rung: self.rung }
                }
            }
            GuardVerdict::ConfirmedStall => {
                self.begin_episode_if_new();
                self.fingerprint_confirmations += 1;
                self.rounds_in_episode += 1;
                self.last_distance = Some(distance.remaining);
                self.climb()
            }
            GuardVerdict::SemanticStall => {
                self.begin_episode_if_new();
                self.semantic_confirmations += 1;
                self.rounds_in_episode += 1;
                self.last_distance = Some(distance.remaining);
                self.climb()
            }
        }
    }

    /// Convenience: estimate the distance with a judge, then observe.
    pub fn observe_judged<J: SemanticJudge>(
        &mut self,
        snapshot: &TaskSnapshot,
        judge: &J,
        postcondition: &crate::watchdog::Postcondition,
    ) -> LadderVerdict {
        let distance = judge.estimate(snapshot, postcondition);
        self.observe(snapshot, &distance)
    }

    fn begin_episode_if_new(&mut self) {
        if !self.episode_active {
            self.episode_active = true;
            self.rounds_in_episode = 0;
        }
    }

    /// Climb one rung, applying the kill gate at the terminal rung.
    fn climb(&mut self) -> LadderVerdict {
        if self.parked {
            return LadderVerdict::ParkedAtEscalation { evidence: self.evidence() };
        }
        let next = self.rung + 1;
        if next < self.rungs.len() {
            self.rung = next;
            LadderVerdict::Escalated {
                rung: self.rung,
                action: self.rungs[self.rung - 1].clone(),
                evidence: self.evidence(),
            }
        } else if self.kill_gate_passes() {
            // Terminal rung: Abort.
            self.rung = next;
            self.aborted = true;
            LadderVerdict::Escalated {
                rung: self.rung,
                action: LadderAction::Abort,
                evidence: self.evidence(),
            }
        } else {
            // Terminal rung reached on a single signal's say-so: park
            // at human escalation instead of killing.
            self.parked = true;
            LadderVerdict::ParkedAtEscalation { evidence: self.evidence() }
        }
    }

    /// Reset the ladder to rung 0: the human resumed a parked task, or
    /// the task showed genuine progress. Clears the episode counters
    /// and the parked/aborted flags.
    pub fn reset(&mut self) {
        self.guard.reset();
        self.rung = 0;
        self.fingerprint_confirmations = 0;
        self.semantic_confirmations = 0;
        self.episode_active = false;
        self.rounds_in_episode = 0;
        self.last_distance = None;
        self.parked = false;
        self.aborted = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watchdog::{DeterministicJudge, Postcondition};

    fn snap(progress: u64) -> TaskSnapshot {
        TaskSnapshot { progress, confirmed_facts: vec!["f1".into()], completed_effects: vec![] }
    }

    fn dist(remaining: usize) -> Distance {
        Distance { remaining, total: 4 }
    }

    /// Feed `n` identical observations of a frozen task and return the
    /// last verdict. With window 1 / grace 2 the first climb needs four
    /// rounds (trip, reprieve, trip, confirm); later climbs need one
    /// round each, because a confirmed stall does not reset the inner
    /// watchdog.
    fn drive_frozen(ladder: &mut WatchdogLadder, n: usize) -> LadderVerdict {
        let s = snap(1);
        let mut last = LadderVerdict::Progressing;
        for _ in 0..n {
            last = ladder.observe(&s, &dist(5));
        }
        last
    }

    #[test]
    fn healthy_long_task_never_escalates() {
        // Fingerprint frozen the whole time, but the distance shrinks at
        // every trip: the old binary watchdog would kill this task; the
        // ladder never climbs past rung 0.
        let mut ladder = WatchdogLadder::new(2, 2, 3);
        let s = snap(1);
        for remaining in [5, 4, 3, 2, 1] {
            for _ in 0..3 {
                let v = ladder.observe(&s, &dist(remaining));
                assert!(
                    matches!(v, LadderVerdict::Progressing | LadderVerdict::UnderObservation { .. }),
                    "distance {remaining}: must never escalate, got {v:?}"
                );
            }
        }
        assert_eq!(ladder.rung(), 0);
        assert!(!ladder.is_parked());
        assert!(!ladder.is_aborted());
    }

    #[test]
    fn true_loop_climbs_rung_by_rung_to_abort() {
        // Frozen fingerprint, flat distance: each confirmed stall climbs
        // one rung. The kill gate passes on fingerprint confirmations
        // alone once it has confirmed twice.
        let mut ladder = WatchdogLadder::new(1, 2, 2);
        let v = drive_frozen(&mut ladder, 4);
        assert_eq!(
            v,
            LadderVerdict::Escalated {
                rung: 1,
                action: LadderAction::Nudge { extended_rounds: 1 },
                evidence: StallEvidence {
                    fingerprint_confirmations: 1,
                    semantic_confirmations: 0,
                    rounds_in_episode: 3,
                    last_distance_remaining: Some(5),
                },
            }
        );
        let v = drive_frozen(&mut ladder, 1);
        assert_eq!(
            v,
            LadderVerdict::Escalated {
                rung: 2,
                action: LadderAction::SwitchStrategy,
                evidence: StallEvidence {
                    fingerprint_confirmations: 2,
                    semantic_confirmations: 0,
                    rounds_in_episode: 4,
                    last_distance_remaining: Some(5),
                },
            }
        );
        let v = drive_frozen(&mut ladder, 1);
        assert_eq!(
            v,
            LadderVerdict::Escalated {
                rung: 3,
                action: LadderAction::CheckpointAndEscalate,
                evidence: StallEvidence {
                    fingerprint_confirmations: 3,
                    semantic_confirmations: 0,
                    rounds_in_episode: 5,
                    last_distance_remaining: Some(5),
                },
            }
        );
        let v = drive_frozen(&mut ladder, 1);
        assert_eq!(
            v,
            LadderVerdict::Escalated {
                rung: 4,
                action: LadderAction::Abort,
                evidence: StallEvidence {
                    fingerprint_confirmations: 4,
                    semantic_confirmations: 0,
                    rounds_in_episode: 6,
                    last_distance_remaining: Some(5),
                },
            }
        );
        assert!(ladder.is_aborted());
        // Terminal: further rounds keep returning Abort, idempotently.
        assert_eq!(
            ladder.observe(&snap(1), &dist(5)),
            LadderVerdict::Escalated {
                rung: 4,
                action: LadderAction::Abort,
                evidence: StallEvidence {
                    fingerprint_confirmations: 4,
                    semantic_confirmations: 0,
                    rounds_in_episode: 6,
                    last_distance_remaining: Some(5),
                },
            }
        );
    }

    #[test]
    fn semantic_only_stall_parks_at_human_escalation_never_aborts() {
        // Fingerprints churn (the agent is visibly doing something) but
        // the distance stands still. The model judge alone must never
        // kill such a task: the ladder parks at human escalation.
        let mut ladder = WatchdogLadder::new(10, 1, 2);
        let mut last = LadderVerdict::Progressing;
        for i in 0..6 {
            let s = TaskSnapshot {
                progress: 1,
                confirmed_facts: vec![format!("fragment-{i}")],
                completed_effects: vec![],
            };
            last = ladder.observe(&s, &dist(4));
        }
        assert_eq!(
            last,
            LadderVerdict::ParkedAtEscalation {
                evidence: StallEvidence {
                    fingerprint_confirmations: 0,
                    semantic_confirmations: 4,
                    rounds_in_episode: 4,
                    last_distance_remaining: Some(4),
                },
            }
        );
        assert!(ladder.is_parked());
        assert!(!ladder.is_aborted());
        // Still parked on further trips, with evidence updated.
        let s = TaskSnapshot {
            progress: 1,
            confirmed_facts: vec!["fragment-6".into()],
            completed_effects: vec![],
        };
        let v = ladder.observe(&s, &dist(4));
        assert_eq!(
            v,
            LadderVerdict::ParkedAtEscalation {
                evidence: StallEvidence {
                    fingerprint_confirmations: 0,
                    semantic_confirmations: 5,
                    rounds_in_episode: 5,
                    last_distance_remaining: Some(4),
                },
            }
        );
    }

    #[test]
    fn cross_signal_agreement_reaches_abort() {
        // One fingerprint confirmation plus one semantic confirmation is
        // independent agreement: the gate passes at the terminal rung,
        // with the mixed evidence attached.
        let mut ladder = WatchdogLadder::new(1, 2, 2);
        let v = drive_frozen(&mut ladder, 4);
        assert!(matches!(v, LadderVerdict::Escalated { rung: 1, .. }));

        // Churn with flat distance: the first churned round counts one
        // stagnant observation, the second flags the semantic stall.
        let churn = |fact: &str| TaskSnapshot {
            progress: 1,
            confirmed_facts: vec![fact.into()],
            completed_effects: vec![],
        };
        assert_eq!(ladder.observe(&churn("other-fact"), &dist(5)), LadderVerdict::Progressing);
        let v = ladder.observe(&churn("yet-another"), &dist(5));
        assert_eq!(
            v,
            LadderVerdict::Escalated {
                rung: 2,
                action: LadderAction::SwitchStrategy,
                evidence: StallEvidence {
                    fingerprint_confirmations: 1,
                    semantic_confirmations: 1,
                    rounds_in_episode: 5,
                    last_distance_remaining: Some(5),
                },
            }
        );

        // Frozen again on the last churned snapshot: one more
        // confirmation climbs to Checkpoint (fp=2), the next one
        // aborts on the cross-signal gate.
        let v = ladder.observe(&churn("yet-another"), &dist(5));
        assert_eq!(
            v,
            LadderVerdict::Escalated {
                rung: 3,
                action: LadderAction::CheckpointAndEscalate,
                evidence: StallEvidence {
                    fingerprint_confirmations: 2,
                    semantic_confirmations: 1,
                    rounds_in_episode: 6,
                    last_distance_remaining: Some(5),
                },
            }
        );
        let v = ladder.observe(&churn("yet-another"), &dist(5));
        assert_eq!(
            v,
            LadderVerdict::Escalated {
                rung: 4,
                action: LadderAction::Abort,
                evidence: StallEvidence {
                    fingerprint_confirmations: 3,
                    semantic_confirmations: 1,
                    rounds_in_episode: 7,
                    last_distance_remaining: Some(5),
                },
            }
        );
    }

    #[test]
    fn reprieve_neither_climbs_nor_resets() {
        // After climbing to Nudge, a trip whose distance shrank reprieves
        // the task: the rung stays, the episode continues.
        let mut ladder = WatchdogLadder::new(1, 2, 2);
        let v = drive_frozen(&mut ladder, 4);
        assert!(matches!(v, LadderVerdict::Escalated { rung: 1, .. }));
        let s = snap(1);
        // Next trip (distance 5 -> 4): reprieve, rung stays 1.
        assert_eq!(ladder.observe(&s, &dist(4)), LadderVerdict::UnderObservation { rung: 1 });
        assert_eq!(ladder.observe(&s, &dist(4)), LadderVerdict::Progressing);
        assert_eq!(ladder.observe(&s, &dist(4)), LadderVerdict::UnderObservation { rung: 1 });
        assert_eq!(ladder.rung(), 1);
    }

    #[test]
    fn real_progress_steps_the_ladder_back_down() {
        let mut ladder = WatchdogLadder::new(1, 2, 2);
        let v = drive_frozen(&mut ladder, 4);
        assert!(matches!(v, LadderVerdict::Escalated { rung: 1, .. }));
        let v = drive_frozen(&mut ladder, 1);
        assert!(matches!(v, LadderVerdict::Escalated { rung: 2, .. }));
        // Fingerprint changes and distance shrinks: healthy again.
        let progressing = TaskSnapshot {
            progress: 2,
            confirmed_facts: vec!["f1".into(), "booked".into()],
            completed_effects: vec![],
        };
        assert_eq!(ladder.observe(&progressing, &dist(3)), LadderVerdict::Progressing);
        assert_eq!(ladder.rung(), 0);
        assert_eq!(
            ladder.evidence(),
            StallEvidence {
                fingerprint_confirmations: 0,
                semantic_confirmations: 0,
                rounds_in_episode: 0,
                last_distance_remaining: None,
            }
        );
    }

    #[test]
    fn progress_unparks_a_parked_ladder() {
        let mut ladder = WatchdogLadder::new(10, 1, 2);
        for i in 0..6 {
            let s = TaskSnapshot {
                progress: 1,
                confirmed_facts: vec![format!("fragment-{i}")],
                completed_effects: vec![],
            };
            ladder.observe(&s, &dist(4));
        }
        assert!(ladder.is_parked());
        // The agent finally makes progress: new fact, distance shrinks.
        let progressing = TaskSnapshot {
            progress: 1,
            confirmed_facts: vec!["booked".into()],
            completed_effects: vec![],
        };
        assert_eq!(ladder.observe(&progressing, &dist(2)), LadderVerdict::Progressing);
        assert!(!ladder.is_parked());
        assert_eq!(ladder.rung(), 0);
    }

    #[test]
    fn long_task_profile_gets_a_wider_window_and_an_extra_nudge() {
        // Window 1 doubled to 2: two identical observations do not even
        // trip the inner watchdog, where the standard ladder reprieves.
        let mut standard = WatchdogLadder::new(1, 2, 2);
        let mut long = WatchdogLadder::for_long_task(1, 2, 2);
        let s = snap(1);
        assert_eq!(standard.observe(&s, &dist(5)), LadderVerdict::Progressing);
        assert_eq!(
            standard.observe(&s, &dist(5)),
            LadderVerdict::UnderObservation { rung: 0 },
            "standard ladder trips on the 2nd identical round"
        );
        assert_eq!(long.observe(&s, &dist(5)), LadderVerdict::Progressing);
        assert_eq!(long.observe(&s, &dist(5)), LadderVerdict::Progressing, "long task: still within window");
        assert_eq!(long.observe(&s, &dist(5)), LadderVerdict::UnderObservation { rung: 0 });

        // The extra Nudge: the long ladder's first two climbs are both
        // Nudges, SwitchStrategy only comes third. From the state after
        // the trip above, one more climb needs three identical rounds
        // (fresh window, one within-window round, then trip-and-confirm
        // on grace 2); later climbs need one round each.
        assert_eq!(long.observe(&s, &dist(5)), LadderVerdict::Progressing);
        assert_eq!(long.observe(&s, &dist(5)), LadderVerdict::Progressing);
        let v = long.observe(&s, &dist(5));
        assert_eq!(
            v,
            LadderVerdict::Escalated {
                rung: 1,
                action: LadderAction::Nudge { extended_rounds: 2 },
                evidence: StallEvidence {
                    fingerprint_confirmations: 1,
                    semantic_confirmations: 0,
                    rounds_in_episode: 4,
                    last_distance_remaining: Some(5),
                },
            }
        );
        let v = long.observe(&s, &dist(5));
        assert_eq!(
            v,
            LadderVerdict::Escalated {
                rung: 2,
                action: LadderAction::Nudge { extended_rounds: 2 },
                evidence: StallEvidence {
                    fingerprint_confirmations: 2,
                    semantic_confirmations: 0,
                    rounds_in_episode: 5,
                    last_distance_remaining: Some(5),
                },
            }
        );
    }

    #[test]
    fn satisfied_postcondition_never_escalates() {
        let mut ladder = WatchdogLadder::new(1, 1, 2);
        let s = snap(2);
        for _ in 0..8 {
            let v = ladder.observe(&s, &dist(0));
            assert!(
                matches!(v, LadderVerdict::Progressing | LadderVerdict::UnderObservation { .. }),
                "satisfied task must never escalate, got {v:?}"
            );
        }
        assert_eq!(ladder.rung(), 0);
    }

    #[test]
    fn ladder_works_through_the_deterministic_judge() {
        // End-to-end with the cheap fallback judge: a task rereading
        // different fragments of the same file never meets its
        // postcondition, so it parks at human escalation rather than
        // being killed by the deterministic judge alone.
        let judge = DeterministicJudge;
        let post = Postcondition::new(vec!["booked".into()], vec![], 0);
        let mut ladder = WatchdogLadder::new(10, 1, 2);
        let mut last = LadderVerdict::Progressing;
        for i in 0..6 {
            let s = TaskSnapshot {
                progress: 1,
                confirmed_facts: vec![format!("fragment-{i}")],
                completed_effects: vec![],
            };
            last = ladder.observe_judged(&s, &judge, &post);
        }
        assert!(matches!(last, LadderVerdict::ParkedAtEscalation { .. }));
        assert!(!ladder.is_aborted());
    }
}
