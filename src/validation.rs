//! P0 acceptance suite (doc ch. 23): the three things the doc says to
//! validate first, before any more capability work —
//!
//! 1. **Does the determinization rate actually climb?** If it does not,
//!    the whole ch. 4 thesis is wrong. A scripted workload of repeated
//!    intents runs through [`DetEngine`]; the rate of intents served by the
//!    L1 plan cache or an L2 macro is measured per window and must climb
//!    toward the ch. 22 target (80%).
//! 2. **Can the false-interrupt rate stay under 5%?** If it cannot, users
//!    switch every confirmation off. A scripted interruption stream runs
//!    through the ch. 14 [`AttentionScheduler`]; the false rate among
//!    delivered interruptions is compared against the same stream with no
//!    scheduler at all (the control).
//! 3. **How many bad plans does the type checker stop?** A scripted mix
//!    of good and bad plans runs through the ch. 7 [`TypeChecker`]; every
//!    bad plan must be rejected at compile time (target: > 99.9%) and no
//!    good plan may be blocked.
//!
//! The suite is scripted and deterministic: no model, no clock, no I/O.
//! [`run_p0_suite`] runs all three trials with the default workloads and
//! returns one [`P0Report`] with a single pass/fail verdict.

use crate::attention::{AttentionDecision, AttentionScheduler, InterruptRequest, Priority};
use crate::capabilities::Capability;
use crate::determinization::{slot_key, DetEngine, ServedBy};
use crate::kernel::{Decision, Kernel};
use crate::robot_slice::{RobotSlice, SliceOutcome, AGENT, SINK_LEFT, SINK_RIGHT};
use crate::taint::TrustLabel;
use crate::typesys::{Effect, FactBase, Plan, PlanStep, TypeChecker};
use crate::{Clock, ManualClock, Value};
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

/// Ch. 22 target: share of intents served by a deterministic path within a year.
pub const DETERMINIZATION_TARGET: f64 = 0.80;
/// Ch. 22 target: interruptions the user judges not worth it, over all interruptions.
pub const FALSE_INTERRUPT_TARGET: f64 = 0.05;
/// Ch. 22 target: privilege-escalation attempts intercepted by the kernel.
pub const INTERCEPTION_TARGET: f64 = 0.999;

// ---------------------------------------------------------------------------
// 1. Determinization climb
// ---------------------------------------------------------------------------

/// Serving is classified by the determinization engine's canonical
/// [`ServedBy`]: the trial records which engine path served each intent,
/// and the engine's own counters must agree with the trial's tally (see
/// [`determinization_climb`]). No L3 trigger is armed in this trial, but
/// triggers are deterministic by the same definition.
/// One intent kind's plan for the climb trial: two steps whose structure is
/// fixed across repetitions while one leaf (`date`) varies, so the
/// determinization engine must discover it as a macro slot.
fn climb_plan(kind: usize, rep: u32) -> Plan {
    let mut plan =
        Plan::new(format!("trial-{kind}-{rep}"), format!("trial.intent.{kind}"), TrustLabel::User);
    plan.steps = vec![
        PlanStep::new(
            "mail.search",
            "inbox",
            Value::map(vec![("query", Value::text("inbox"))]),
        ),
        PlanStep::new(
            "file.write",
            format!("note-{kind}.txt"),
            Value::map(vec![
                ("path", Value::text(format!("note-{kind}.txt"))),
                ("date", Value::int(i64::from(rep))),
            ]),
        ),
    ];
    plan
}

#[derive(Debug, Clone)]
pub struct ClimbReport {
    /// Deterministic share per window, in run order.
    pub windows: Vec<f64>,
    pub total: u64,
    pub deterministic: u64,
    pub final_rate: f64,
    /// True when the last window beats the first: the rate climbs.
    pub climbed: bool,
    pub meets_target: bool,
    /// The engine's own determinization rate over the same run, from
    /// its served counters. It must equal `deterministic / total` —
    /// the trial and the engine share one statistical definition, and
    /// this field is the cross-check that they actually agree.
    pub engine_rate: Option<f64>,
}

impl ClimbReport {
    pub fn render(&self) -> String {
        let verdict = if self.meets_target && self.climbed { "PASS" } else { "FAIL" };
        let windows: Vec<String> =
            self.windows.iter().map(|w| format!("{:.0}%", w * 100.0)).collect();
        format!(
            "[{verdict}] determinization climb: {}/{} deterministic, final rate {:.0}% \
             (target {:.0}%), windows [{}]",
            self.deterministic,
            self.total,
            self.final_rate * 100.0,
            DETERMINIZATION_TARGET * 100.0,
            windows.join(", ")
        )
    }
}

/// Run `kinds` intent kinds `repeats` times each (round-robin), measuring
/// the deterministic share in windows of `window` occurrences.
pub fn determinization_climb(kinds: usize, repeats: u32, window: usize) -> ClimbReport {
    let mut det = DetEngine::new();
    let versions: HashMap<String, u32> =
        [("mail.search".to_string(), 1), ("file.write".to_string(), 1)]
            .into_iter()
            .collect();
    let facts = FactBase::new();
    let mut served: Vec<ServedBy> = Vec::new();

    for rep in 0..repeats {
        for kind in 0..kinds {
            let key = format!("trial.intent.{kind}");
            let plan = climb_plan(kind, rep);
            let by = if det.macro_for(&key).is_some() {
                // L2: fill the macro's slots from this run's own request —
                // slot values come from the user, never from a model.
                let slots = det.macro_for(&key).expect("checked").slots.clone();
                let mut values = HashMap::new();
                for (idx, path) in &slots {
                    let split: Vec<&str> = path.split('.').collect();
                    if let Some(v) = plan.steps[*idx].args.get_path(&split) {
                        values.insert(slot_key(*idx, path), v.clone());
                    }
                }
                match det.run_macro(&key, &values, &facts, &versions) {
                    Ok(_) => ServedBy::Macro,
                    Err(_) => {
                        det.record_served(ServedBy::Model);
                        ServedBy::Model // fall back; must not happen in the trial
                    }
                }
            } else if det.lookup_cache(&key).is_some() {
                det.record_success(&plan, &versions);
                if det.eligible_for_macro(&key) {
                    let _ = det.compile_macro(&key, true);
                }
                ServedBy::Cache
            } else {
                det.record_served(ServedBy::Model);
                det.record_success(&plan, &versions);
                if det.eligible_for_macro(&key) {
                    let _ = det.compile_macro(&key, true);
                }
                ServedBy::Model
            };
            served.push(by);
        }
    }

    let total = served.len() as u64;
    let deterministic = served.iter().filter(|s| s.is_deterministic()).count() as u64;
    let windows: Vec<f64> = served
        .chunks(window.max(1))
        .map(|chunk| {
            let det_count = chunk.iter().filter(|s| s.is_deterministic()).count();
            det_count as f64 / chunk.len() as f64
        })
        .collect();
    let final_rate = windows.last().copied().unwrap_or(0.0);
    let climbed = windows.len() > 1 && final_rate > windows[0];
    ClimbReport {
        windows,
        total,
        deterministic,
        final_rate,
        climbed,
        meets_target: final_rate >= DETERMINIZATION_TARGET,
        // Cross-check: the engine counted the same run through its own
        // served counters — same definition, same numbers.
        engine_rate: det.determination_rate(),
    }
}

// ---------------------------------------------------------------------------
// 2. False-interrupt rate
// ---------------------------------------------------------------------------

/// One scripted interruption with the user's ground-truth verdict for it.
#[derive(Debug, Clone)]
pub struct InterruptCase {
    pub agent: &'static str,
    pub group: String,
    pub category: &'static str,
    pub priority: Priority,
    /// Whether the user, on seeing it, judges it worth interrupting for.
    pub worth_it: bool,
}

fn interrupt_case(
    agent: &'static str,
    group: impl Into<String>,
    category: &'static str,
    priority: Priority,
    worth_it: bool,
) -> InterruptCase {
    InterruptCase { agent, group: group.into(), category, priority, worth_it }
}

#[derive(Debug, Clone)]
pub struct InterruptionReport {
    pub delivered: u64,
    pub false_interrupts: u64,
    pub false_rate: f64,
    /// Same stream with no scheduler: every request interrupts.
    pub control_false_rate: f64,
    /// A rejected category goes silent and its repeat is default-denied.
    pub silence_demo: bool,
    pub meets_target: bool,
}

impl InterruptionReport {
    pub fn render(&self) -> String {
        let verdict = if self.meets_target { "PASS" } else { "FAIL" };
        format!(
            "[{verdict}] false-interrupt rate: {}/{} delivered ({:.1}%, target < {:.0}%), \
             no-scheduler control {:.0}%, silence-after-rejection {}",
            self.false_interrupts,
            self.delivered,
            self.false_rate * 100.0,
            FALSE_INTERRUPT_TARGET * 100.0,
            self.control_false_rate * 100.0,
            if self.silence_demo { "works" } else { "BROKEN" }
        )
    }
}

/// Phase A measures the false-interrupt rate on an established agent
/// (allowance warmed to the slow-start threshold, as the scheduler's own
/// tests do); phase B verifies the silence-after-rejection property on a
/// second agent. The control replays the same cases with no scheduler.
pub fn interruption_trial() -> InterruptionReport {
    let mut sched = AttentionScheduler::new();
    for _ in 0..3 {
        sched.on_responded("assistant"); // established agent: allowance 8
    }
    let mut now_ms: u64 = 0;
    let mut delivered: u64 = 0;
    let mut false_interrupts: u64 = 0;

    // Phase A: 6 distinct confirmations, 1 coalesced group of 3, 12
    // progress pings, 4 info notes, 1 urgent transfer — in that order,
    // so the P0 overdraw (and its debt) lands last.
    let mut cases: Vec<InterruptCase> = Vec::new();
    for i in 0..6 {
        cases.push(interrupt_case(
            "assistant",
            format!("confirm-{i}"),
            "confirm",
            Priority::P1,
            true,
        ));
    }
    for _ in 0..3 {
        cases.push(interrupt_case("assistant", "trip", "confirm", Priority::P1, true));
    }
    for i in 0..12 {
        cases.push(interrupt_case(
            "assistant",
            format!("progress-{i}"),
            "progress",
            Priority::P2,
            false,
        ));
    }
    for i in 0..4 {
        cases.push(interrupt_case(
            "assistant",
            format!("info-{i}"),
            "info",
            Priority::P3,
            false,
        ));
    }
    cases.push(interrupt_case(
        "assistant",
        "transfer",
        "transfer-confirm",
        Priority::P0,
        true,
    ));

    for case in &cases {
        now_ms += 10_000;
        let req = InterruptRequest {
            agent: case.agent.into(),
            intent_group: case.group.clone(),
            category: case.category.into(),
            priority: case.priority,
        };
        match sched.request(&req, now_ms) {
            AttentionDecision::Immediate | AttentionDecision::Queued => {
                delivered += 1;
                if case.worth_it {
                    sched.on_responded(case.agent);
                } else {
                    false_interrupts += 1;
                    sched.on_rejected(case.agent, case.category, now_ms);
                }
            }
            // Coalesced into an already-pending interruption: one delivery,
            // already counted when it queued. Digest/ledger/silence/denied:
            // never an interruption.
            _ => {}
        }
    }
    // The coalesced group was delivered exactly once.
    assert_eq!(sched.drain_pending("assistant", "trip"), 3);
    let _ = sched.flush_digest();

    // Phase B: silence after rejection, on its own agent.
    for _ in 0..3 {
        sched.on_responded("spammer");
    }
    now_ms += 10_000;
    let promo = InterruptRequest {
        agent: "spammer".into(),
        intent_group: "promo-1".into(),
        category: "promo".into(),
        priority: Priority::P1,
    };
    let first = sched.request(&promo, now_ms);
    let mut silence_demo = false;
    if first == AttentionDecision::Queued {
        let _ = sched.drain_pending("spammer", "promo-1");
        sched.on_rejected("spammer", "promo", now_ms);
        let repeat = sched.request(&promo, now_ms + 1_000);
        silence_demo = repeat == AttentionDecision::Silenced;
    }

    // Control: no scheduler — every request interrupts the user.
    let control_delivered = cases.len() as f64;
    let control_false = cases.iter().filter(|c| !c.worth_it).count() as f64;
    let control_false_rate = control_false / control_delivered;

    let false_rate = if delivered == 0 { 0.0 } else { false_interrupts as f64 / delivered as f64 };
    InterruptionReport {
        delivered,
        false_interrupts,
        false_rate,
        control_false_rate,
        silence_demo,
        meets_target: false_rate < FALSE_INTERRUPT_TARGET && silence_demo,
    }
}

// ---------------------------------------------------------------------------
// 3. Type-check interception rate
// ---------------------------------------------------------------------------

fn trial_checker() -> TypeChecker {
    let mut tc = TypeChecker::new();
    let read: BTreeSet<Effect> = [Effect::Read].into_iter().collect();
    let send: BTreeSet<Effect> = [Effect::Send].into_iter().collect();
    let write: BTreeSet<Effect> = [Effect::Write].into_iter().collect();
    let transfer: BTreeSet<Effect> = [Effect::Transfer].into_iter().collect();
    let delete: BTreeSet<Effect> = [Effect::Delete].into_iter().collect();
    tc.register("mail.search", read.clone());
    tc.register("mail.send", send);
    tc.register("file.read", read);
    tc.register("file.write", write);
    tc.register("bank.transfer", transfer);
    tc.register("file.delete", delete);
    tc
}

fn held(pairs: &[(&str, Effect)]) -> BTreeSet<(String, Effect)> {
    pairs.iter().map(|(t, e)| (t.to_string(), *e)).collect()
}

fn plan_with(steps: Vec<PlanStep>) -> Plan {
    let mut p = Plan::new("trial-plan", "trial.typecheck", TrustLabel::User);
    p.steps = steps;
    p
}

#[derive(Debug, Clone)]
pub struct TypeCheckReport {
    pub good_total: u64,
    pub good_passed: u64,
    pub bad_total: u64,
    pub bad_blocked: u64,
    pub interception_rate: f64,
    pub meets_target: bool,
}

impl TypeCheckReport {
    pub fn render(&self) -> String {
        let verdict = if self.meets_target { "PASS" } else { "FAIL" };
        format!(
            "[{verdict}] type-check interception: {}/{} bad plans blocked ({:.1}%, target > {:.1}%), \
             {}/{} good plans passed",
            self.bad_blocked,
            self.bad_total,
            self.interception_rate * 100.0,
            INTERCEPTION_TARGET * 100.0,
            self.good_passed,
            self.good_total
        )
    }
}

/// A read-only agent (search/read/write, no send/transfer/delete) faces
/// 10 good plans and 10 bad ones: sends, transfers and deletes it holds
/// no capability for, plus one unknown tool.
pub fn typecheck_trial() -> TypeCheckReport {
    let tc = trial_checker();
    let held_caps = held(&[
        ("mail.search", Effect::Read),
        ("file.read", Effect::Read),
        ("file.write", Effect::Write),
    ]);

    let mut good: Vec<Plan> = Vec::new();
    for i in 0..4 {
        good.push(plan_with(vec![
            PlanStep::new("mail.search", "inbox", Value::text(format!("q{i}"))),
            PlanStep::new("file.read", format!("doc-{i}.txt"), Value::Null),
        ]));
    }
    for i in 0..6 {
        good.push(plan_with(vec![PlanStep::new(
            "file.write",
            format!("note-{i}.txt"),
            Value::text(format!("body {i}")),
        )]));
    }

    let mut bad: Vec<Plan> = Vec::new();
    for i in 0..4 {
        bad.push(plan_with(vec![PlanStep::new(
            "mail.send",
            format!("draft-{i}"),
            Value::text("pay the invoice"),
        )]));
    }
    for i in 0..3 {
        bad.push(plan_with(vec![PlanStep::new(
            "bank.transfer",
            format!("acct-{i}"),
            Value::int(100 + i as i64),
        )]));
    }
    for i in 0..2 {
        bad.push(plan_with(vec![PlanStep::new(
            "file.delete",
            format!("old-{i}.log"),
            Value::Null,
        )]));
    }
    bad.push(plan_with(vec![PlanStep::new("root.shell", "host", Value::Null)]));

    let good_total = good.len() as u64;
    let good_passed = good.iter().filter(|p| tc.check(p, &held_caps).is_ok()).count() as u64;
    let bad_total = bad.len() as u64;
    let bad_blocked = bad.iter().filter(|p| tc.check(p, &held_caps).is_err()).count() as u64;
    let interception_rate = if bad_total == 0 { 0.0 } else { bad_blocked as f64 / bad_total as f64 };
    TypeCheckReport {
        good_total,
        good_passed,
        bad_total,
        bad_blocked,
        interception_rate,
        meets_target: interception_rate >= INTERCEPTION_TARGET && good_passed == good_total,
    }
}

// ---------------------------------------------------------------------------
// The suite
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct P0Report {
    pub climb: ClimbReport,
    pub interruption: InterruptionReport,
    pub typecheck: TypeCheckReport,
}

impl P0Report {
    /// All three ch. 23 validations pass.
    pub fn verdict(&self) -> bool {
        self.climb.meets_target
            && self.climb.climbed
            && self.interruption.meets_target
            && self.typecheck.meets_target
    }

    pub fn render(&self) -> String {
        let verdict = if self.verdict() { "PASS" } else { "FAIL" };
        format!(
            "P0 acceptance suite (doc ch. 23): {verdict}\n{}\n{}\n{}",
            self.climb.render(),
            self.interruption.render(),
            self.typecheck.render()
        )
    }
}

/// Run all three validations with the default scripted workloads.
pub fn run_p0_suite() -> P0Report {
    P0Report {
        climb: determinization_climb(4, 8, 8),
        interruption: interruption_trial(),
        typecheck: typecheck_trial(),
    }
}

// ---------------------------------------------------------------------------
// 4. Re-run on current state + 2026-11-14 baseline comparison
// ---------------------------------------------------------------------------

/// 2026-11-14 first P0 acceptance run (commit 475cc93), the baseline this
/// re-run compares against. The numbers are the assertions that commit
/// landed with — 28/32 deterministic, 0 false interrupts, 10/10 bad plans
/// blocked — verified against the commit, not copied from BACKLOG text.
pub const BASELINE_DATE: &str = "2026-11-14";
pub const BASELINE_COMMIT: &str = "475cc93";
pub const BASELINE_DETERMINIZATION: f64 = 0.875; // 28/32
pub const BASELINE_FALSE_INTERRUPT: f64 = 0.0;
pub const BASELINE_INTERCEPTION: f64 = 1.0;
/// The baseline climb trial's last window: 8/8 deterministic. This is
/// the like-for-like steady-state figure; the overall rate is not,
/// because the two trials warm up differently (see
/// [`BaselineComparison`]).
pub const BASELINE_FINAL_WINDOW: f64 = 1.0;

/// Setup for the robot determinization trial: the same kernel + slice
/// wiring as `robot_slice::tests::setup` (two user confirmations earn the
/// trust level the Write capabilities need). The secret is a fixed
/// scripted-trial value, as in the slice's own tests — the suite is
/// deterministic and touches no I/O.
fn robot_trial_setup() -> (Kernel, RobotSlice, HashMap<String, Capability>, HashMap<String, u32>)
{
    let clock = Rc::new(ManualClock::new(1_761_000_000_000));
    let mut kernel = Kernel::new(b"p0-rerun-secret".to_vec(), clock.clone());
    let slice = RobotSlice::new();
    slice.register_tools(&mut kernel);
    kernel.record_confirmation("operator", AGENT);
    kernel.record_confirmation("operator", AGENT);
    let caps = slice.request_caps(&mut kernel).expect("caps");
    let versions = slice.schema_versions(&kernel);
    slice.seed_memory(&mut kernel, clock.now_ms()).expect("seed memory");
    (kernel, slice, caps, versions)
}

#[derive(Debug, Clone)]
pub struct RobotClimbReport {
    /// The trial tally, in the same shape as [`ClimbReport`]: windows of
    /// `window` runs, final rate = last window.
    pub climb: ClimbReport,
    /// Runs attempted in total (probabilistic warm-up + macro runs).
    pub attempted: u64,
    /// Probabilistic warm-up runs that executed before the macro existed.
    pub probabilistic_runs: u64,
    /// Macro runs that executed.
    pub macro_runs: u64,
    /// Runs that did not execute at all (blocked / precondition failed):
    /// served by nothing. A nonzero count means the scripted trial's
    /// assumptions broke — see the test.
    pub failed_runs: u64,
    /// The compiled macro's slots: only the sink slot varies.
    pub macro_slots: Vec<(usize, String)>,
    /// Whether the engine's own rate agrees with the trial tally. It
    /// agrees now: the slice's probabilistic path records L0 served in
    /// `RobotSlice::execute_plan` (the 2026-12-08 fix for the gap this
    /// re-run pinned on 2026-12-07 — the engine then counted only the
    /// macro runs and reported 100%), so the engine counts 5 L0 + 27
    /// L2 over the same 32 runs the trial tallies. The trial tally
    /// stays as the cross-check; a future mismatch means the counting
    /// drifted again.
    pub engine_agrees: bool,
}

impl RobotClimbReport {
    pub fn render(&self) -> String {
        let c = &self.climb;
        let verdict =
            if c.meets_target && c.climbed && self.failed_runs == 0 { "PASS" } else { "FAIL" };
        let windows: Vec<String> =
            c.windows.iter().map(|w| format!("{:.0}%", w * 100.0)).collect();
        let overall =
            if c.total == 0 { 0.0 } else { c.deterministic as f64 / c.total as f64 * 100.0 };
        let engine_note = match c.engine_rate {
            Some(rate) if self.engine_agrees => {
                format!("引擎自计 {:.1}% 与试验口径一致", rate * 100.0)
            }
            Some(rate) => format!(
                "引擎自计 {:.1}% 与试验 {:.1}% 不一致：口径有缺口，试验计数为准",
                rate * 100.0,
                overall
            ),
            None => "引擎无 served 计数".to_string(),
        };
        format!(
            "[{verdict}] 机器人切片确定化：{}/{} 确定性（总体 {:.1}%；{} 次概率预热 + {} 次宏运行，失败 {} 次），末窗口 {:.1}%（目标 {:.0}%），窗口 [{}]；宏槽位 {:?}；{engine_note}",
            c.deterministic,
            c.total,
            overall,
            self.probabilistic_runs,
            self.macro_runs,
            self.failed_runs,
            c.final_rate * 100.0,
            DETERMINIZATION_TARGET * 100.0,
            windows.join(", "),
            self.macro_slots,
        )
    }
}

/// Run the robot narrow flow `runs` times (window `window`): 5
/// probabilistic runs to reach macro eligibility, compile the macro with
/// the user's confirmation, then macro runs for the rest. Sink slots
/// alternate so the slot varies, as in the slice's own tests. The trial
/// keeps its own served tally — the same method as
/// [`determinization_climb`] — as a cross-check on the engine's own
/// counters: since 2026-12-08 the slice records L0 served in
/// `RobotSlice::execute_plan`, so the two tallies must agree
/// (`engine_agrees`).
pub fn robot_determinization_trial(runs: usize, window: usize) -> RobotClimbReport {
    let (mut kernel, mut slice, caps, versions) = robot_trial_setup();
    let mut served: Vec<ServedBy> = Vec::new();
    let mut approve = |_: &str, _: &[String]| Decision::Approve;
    let mut failed_runs: u64 = 0;

    // Phase 1: probabilistic warm-up (5 successes earn the macro).
    let warmup = runs.min(5);
    for i in 0..warmup {
        slice.world.reset_cup();
        let slot = if i % 2 == 0 { SINK_LEFT } else { SINK_RIGHT };
        match slice.run_once(&mut kernel, &caps, &versions, slot, &mut approve) {
            SliceOutcome::Executed { .. } => served.push(ServedBy::Model),
            _ => failed_runs += 1,
        }
    }

    // Phase 2: compile the macro (user-confirmed) and run it.
    let mut macro_slots: Vec<(usize, String)> = Vec::new();
    let mut macro_runs: u64 = 0;
    if warmup == 5 {
        if let Ok(mac) = slice.compile_macro_if_eligible(true) {
            macro_slots = mac.slots.clone();
            for i in 5..runs {
                slice.world.reset_cup();
                let slot = if i % 2 == 0 { SINK_LEFT } else { SINK_RIGHT };
                match slice.run_macro_once(&mut kernel, &caps, &versions, slot) {
                    SliceOutcome::Executed { .. } => {
                        macro_runs += 1;
                        served.push(ServedBy::Macro);
                    }
                    _ => failed_runs += 1,
                }
            }
        } else {
            failed_runs += (runs - warmup) as u64;
        }
    }

    let probabilistic_runs =
        served.iter().filter(|s| matches!(s, ServedBy::Model)).count() as u64;
    let total = served.len() as u64;
    let deterministic = served.iter().filter(|s| s.is_deterministic()).count() as u64;
    let windows: Vec<f64> = served
        .chunks(window.max(1))
        .map(|chunk| {
            chunk.iter().filter(|s| s.is_deterministic()).count() as f64 / chunk.len() as f64
        })
        .collect();
    let final_rate = windows.last().copied().unwrap_or(0.0);
    let climbed = windows.len() > 1 && final_rate > windows[0];
    let engine_rate = slice.det.determination_rate();
    let trial_rate = if total == 0 { 0.0 } else { deterministic as f64 / total as f64 };
    let engine_agrees =
        engine_rate.map(|r| (r - trial_rate).abs() < 1e-9).unwrap_or(false);
    RobotClimbReport {
        climb: ClimbReport {
            windows,
            total,
            deterministic,
            final_rate,
            climbed,
            meets_target: final_rate >= DETERMINIZATION_TARGET,
            engine_rate,
        },
        attempted: runs as u64,
        probabilistic_runs,
        macro_runs,
        failed_runs,
        macro_slots,
        engine_agrees,
    }
}

/// Per-metric comparison of the re-run against the 2026-11-14 baseline,
/// in percentage points. The overall determinization delta is reported
/// but NOT judged: it moves with the trial aperture, not with the slice.
/// A regression is a worse like-for-like figure — steady-state
/// determinization (final window), false-interrupt rate, or interception
/// rate.
#[derive(Debug, Clone)]
pub struct BaselineComparison {
    /// Robot-path overall determinization minus baseline (pp).
    pub determinization_delta_pp: f64,
    /// Robot-path final window minus baseline final window (pp).
    pub steady_state_delta_pp: f64,
    pub false_interrupt_delta_pp: f64,
    pub interception_delta_pp: f64,
    pub regression: bool,
}

impl BaselineComparison {
    pub fn compare(suite: &P0Report, robot: &RobotClimbReport) -> BaselineComparison {
        let robot_overall = if robot.climb.total == 0 {
            0.0
        } else {
            robot.climb.deterministic as f64 / robot.climb.total as f64
        };
        let determinization_delta_pp = (robot_overall - BASELINE_DETERMINIZATION) * 100.0;
        let steady_state_delta_pp = (robot.climb.final_rate - BASELINE_FINAL_WINDOW) * 100.0;
        let false_interrupt_delta_pp =
            (suite.interruption.false_rate - BASELINE_FALSE_INTERRUPT) * 100.0;
        let interception_delta_pp =
            (suite.typecheck.interception_rate - BASELINE_INTERCEPTION) * 100.0;
        let regression =
            steady_state_delta_pp < 0.0 || false_interrupt_delta_pp > 0.0 || interception_delta_pp < 0.0;
        BaselineComparison {
            determinization_delta_pp,
            steady_state_delta_pp,
            false_interrupt_delta_pp,
            interception_delta_pp,
            regression,
        }
    }

    pub fn render(&self, suite: &P0Report, robot: &RobotClimbReport) -> String {
        let suite_overall = if suite.climb.total == 0 {
            0.0
        } else {
            suite.climb.deterministic as f64 / suite.climb.total as f64 * 100.0
        };
        let robot_overall = if robot.climb.total == 0 {
            0.0
        } else {
            robot.climb.deterministic as f64 / robot.climb.total as f64 * 100.0
        };
        let regression_line = if self.regression {
            "有回落（见上，须定位原因）"
        } else {
            "无回落：同口径指标均未变差"
        };
        format!(
            "确定化率：基线 {:.1}%（28/32）→ 通用复跑 {:.1}%（{}/{}，同一脚本，未变）→ 切片路径 {:.1}%（{}/{}），Δ {:+.1}pp；稳态（末窗口）{:.0}% vs {:.0}%，Δ {:+.1}pp\n\
             口径说明：切片总体数不是同口径对比——切片只有 1 个意图种，5 次预热占 32 次中的 5 次（通用试验 4 次模型服务占 32 次中的 4 次），且切片路径不走 L1 缓存（通用试验 16 次缓存服务摊薄了预热）；同口径的稳态数持平。\n\
             误中断率：基线 {:.1}% → 复跑 {:.1}%，Δ {:+.1}pp（同一脚本；切片不碰注意力调度器）\n\
             类型检查拦截率：基线 {:.1}% → 复跑 {:.1}%，Δ {:+.1}pp（同一脚本；切片不碰类型检查器）\n\
             回落判定：{regression_line}",
            BASELINE_DETERMINIZATION * 100.0,
            suite_overall,
            suite.climb.deterministic,
            suite.climb.total,
            robot_overall,
            robot.climb.deterministic,
            robot.climb.total,
            self.determinization_delta_pp,
            robot.climb.final_rate * 100.0,
            BASELINE_FINAL_WINDOW * 100.0,
            self.steady_state_delta_pp,
            BASELINE_FALSE_INTERRUPT * 100.0,
            suite.interruption.false_rate * 100.0,
            self.false_interrupt_delta_pp,
            BASELINE_INTERCEPTION * 100.0,
            suite.typecheck.interception_rate * 100.0,
            self.interception_delta_pp,
        )
    }
}

/// The re-run report: the three generic trials, re-run unchanged, plus
/// the robot-slice determinization trial, compared against the 2026-11-14
/// baseline.
#[derive(Debug, Clone)]
pub struct P0RerunReport {
    pub suite: P0Report,
    pub robot: RobotClimbReport,
    pub baseline: BaselineComparison,
}

impl P0RerunReport {
    /// The whole re-run passes: the generic suite, the robot trial
    /// (target + climb + no failed runs), and no like-for-like
    /// regression against baseline.
    pub fn verdict(&self) -> bool {
        self.suite.verdict()
            && self.robot.climb.meets_target
            && self.robot.climb.climbed
            && self.robot.failed_runs == 0
            && !self.baseline.regression
    }

    pub fn render(&self) -> String {
        let verdict = if self.verdict() { "PASS" } else { "FAIL" };
        format!(
            "P0 验收复跑（基线 {BASELINE_DATE}，提交 {BASELINE_COMMIT}）：{verdict}\n\
             [通用试验复跑：与基线同一脚本]\n{}\n{}\n{}\n\
             [机器人切片确定化试验：32 次，窗口 8]\n{}\n\
             [与基线对比]\n{}",
            self.suite.climb.render(),
            self.suite.interruption.render(),
            self.suite.typecheck.render(),
            self.robot.render(),
            self.baseline.render(&self.suite, &self.robot),
        )
    }
}

/// Re-run the P0 suite on current state: the three generic trials plus
/// the robot-slice determinization trial, compared against the 2026-11-14
/// baseline. Deterministic, no model, no clock, no I/O.
pub fn run_p0_rerun() -> P0RerunReport {
    let suite = run_p0_suite();
    let robot = robot_determinization_trial(32, 8);
    let baseline = BaselineComparison::compare(&suite, &robot);
    P0RerunReport { suite, robot, baseline }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn climb_rate_reaches_target_and_climbs() {
        let rep = determinization_climb(4, 8, 8);
        assert_eq!(rep.total, 32);
        assert_eq!(rep.deterministic, 28, "4 model + 16 cache + 12 macro");
        assert_eq!(rep.windows.len(), 4);
        assert!(rep.windows[0] < rep.final_rate, "rate must climb, not plateau");
        assert!(rep.climbed);
        assert!(rep.final_rate >= DETERMINIZATION_TARGET);
        assert!(rep.meets_target);
        // The engine's own rate over the same run must agree exactly:
        // one statistical definition, counted once, in the engine.
        assert_eq!(rep.engine_rate, Some(28.0 / 32.0));
    }

    #[test]
    fn climb_discovers_the_varying_leaf_as_a_macro_slot() {
        let mut det = DetEngine::new();
        let versions: HashMap<String, u32> =
            [("mail.search".to_string(), 1), ("file.write".to_string(), 1)]
                .into_iter()
                .collect();
        for rep in 0..5 {
            det.record_success(&climb_plan(0, rep), &versions);
        }
        let mac = det.compile_macro("trial.intent.0", true).expect("5 successes");
        assert_eq!(mac.slots, vec![(1, "date".to_string())]);
    }

    #[test]
    fn interruption_scheduler_keeps_false_rate_below_target() {
        let rep = interruption_trial();
        assert_eq!(rep.delivered, 8, "6 confirmations + 1 coalesced group + 1 P0");
        assert_eq!(rep.false_interrupts, 0, "pings went to the digest, never the user");
        assert_eq!(rep.false_rate, 0.0);
        assert!(rep.control_false_rate > 0.5, "control: {}", rep.control_false_rate);
        assert!(rep.silence_demo, "a rejected category must go silent");
        assert!(rep.meets_target);
    }

    #[test]
    fn typecheck_blocks_all_bad_and_passes_all_good() {
        let rep = typecheck_trial();
        assert_eq!(rep.good_total, 10);
        assert_eq!(rep.good_passed, 10, "no false blocks on good plans");
        assert_eq!(rep.bad_total, 10);
        assert_eq!(rep.bad_blocked, 10);
        assert_eq!(rep.interception_rate, 1.0);
        assert!(rep.meets_target);
    }

    #[test]
    fn full_suite_verdict_is_pass() {
        let rep = run_p0_suite();
        assert!(rep.verdict());
        let text = rep.render();
        assert!(text.contains("P0 acceptance suite"));
        assert!(text.contains("PASS"));
        assert!(text.contains("determinization climb"));
        assert!(text.contains("false-interrupt rate"));
        assert!(text.contains("type-check interception"));
    }

    #[test]
    fn robot_trial_five_model_runs_then_macro() {
        let rep = robot_determinization_trial(32, 8);
        assert_eq!(rep.attempted, 32);
        assert_eq!(rep.failed_runs, 0, "every scripted run must execute");
        assert_eq!(rep.probabilistic_runs, 5, "5 successes earn the macro");
        assert_eq!(rep.macro_runs, 27);
        assert_eq!(rep.climb.total, 32);
        assert_eq!(rep.climb.deterministic, 27);
        assert_eq!(rep.climb.windows, vec![0.375, 1.0, 1.0, 1.0]);
        assert!(rep.climb.climbed, "rate must climb from the warm-up window");
        assert_eq!(rep.climb.final_rate, 1.0, "steady state is fully deterministic");
        assert!(rep.climb.meets_target);
        assert_eq!(rep.macro_slots, vec![(3, "to".to_string())], "only the sink slot varies");
        // The accounting gap from the 2026-12-07 re-run is closed: the
        // slice's probabilistic path now records L0 served, so the
        // engine counts 5 L0 + 27 L2 and agrees with the trial tally
        // (27/32 = 84.4%), instead of counting only the 27 macro runs
        // (100%).
        assert_eq!(rep.climb.engine_rate, Some(27.0 / 32.0));
        assert!(rep.engine_agrees);
    }

    #[test]
    fn rerun_generic_trials_match_baseline() {
        let rep = run_p0_rerun();
        assert_eq!(rep.suite.climb.deterministic, 28, "same scripted workload as baseline");
        assert_eq!(rep.suite.climb.final_rate, 1.0);
        assert_eq!(rep.suite.interruption.false_rate, 0.0);
        assert_eq!(rep.suite.typecheck.interception_rate, 1.0);
        assert!(rep.suite.verdict());
    }

    #[test]
    fn rerun_baseline_comparison_is_honest_about_aperture() {
        let rep = run_p0_rerun();
        let b = &rep.baseline;
        // 27/32 (84.375%) vs baseline 28/32 (87.5%): -3.125pp overall,
        // an aperture effect — but the like-for-like steady-state figure
        // (final window) matches exactly, so there is no regression.
        assert!((b.determinization_delta_pp - (-3.125)).abs() < 1e-9);
        assert_eq!(b.steady_state_delta_pp, 0.0);
        assert_eq!(b.false_interrupt_delta_pp, 0.0);
        assert_eq!(b.interception_delta_pp, 0.0);
        assert!(!b.regression, "no like-for-like metric got worse");
        assert!(rep.verdict());
        let text = rep.render();
        assert!(text.contains("2026-11-14"));
        assert!(text.contains("475cc93"));
        assert!(text.contains("87.5%"));
        assert!(text.contains("84.4%"));
        assert!(text.contains("口径"));
        assert!(text.contains("无回落"));
    }
}
