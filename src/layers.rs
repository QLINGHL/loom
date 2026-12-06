//! Overall architecture layers and the trust boundary (doc ch. 6).
//!
//! Doc ch. 6 fixes six layers, bottom-up:
//!
//! | # | 层 | 内容 | 确定性 |
//! |---|---|---|---|
//! | 0 | 异构算力 | NPU · GPU · CPU · 安全区 · 端云链路 | 确定性 |
//! | 1 | 微内核 | 能力校验 · 负能力 · 地址隔离 · 调度 · 无模型 | 确定性 |
//! | 2 | AI 运行时 | 意图编译器 · 模型路由 · 上下文 · 投机 · 验证 | 概率性 |
//! | 3 | 语义系统服务 | 语义对象 · 记忆 · 现实缓存 · 能力 · 账本 | 概率性 |
//! | 4 | 确定化层 | 计划缓存 · 意图宏 · 触发器 · 失效检测 | 趋近确定性 |
//! | 5 | 意图交互层 | 意图栏 · 生成式界面 · 渐进披露 | 概率性 |
//!
//! The **trust boundary sits between the microkernel (1) and the AI
//! runtime (2): the model never crosses it**. The AI runtime is a
//! privileged-but-untrusted userland service set: it asks the kernel to
//! do things through the normal capability-application flow, exactly
//! like a third-party agent, only with a wider capability set and
//! higher priority. Even fully compromised, an attacker only holds
//! whatever tokens the runtime held at the time.
//!
//! Two rules are enforced here as data, not prose:
//!
//! * **Dependency direction** — a layer may depend only on itself or
//!   on layers below it. A kernel-layer module depending on an
//!   AI-runtime module is a layering violation, caught by
//!   [`check_dependencies`].
//! * **No-model boot** — the boot set is exactly the two layers below
//!   the boundary. [`boot_check`] reuses the ch. 5 degradation
//!   criterion ([`DegradationManager::acceptance_boot`]): delete every
//!   model file and the system must still boot, open files, and finish
//!   everyday work by hand. If it cannot boot, it is not an OS — it is
//!   an application dressed as one.
//!
//! The determinization layer is the only layer that is *grown, not
//! designed*: it is compiled from actual usage patterns at runtime,
//! while the other five are designed up front (doc ch. 6, fig. 1).
//!
//! This module is the registry, not the implementation: it names the
//! layer each existing crate module belongs to so the direction rule
//! can be checked. It introduces no new runtime behaviour of its own
//! beyond the [`KernelGateway`] — the single choke point through which
//! above-boundary callers invoke kernel-side operations, always with a
//! verified (and consumed) capability.

use crate::capabilities::{CapError, Capability, CapabilityAuthority, DenyRule, Scope};
use crate::degradation::{DegradationManager, DegradationMode};
use crate::tcb::{self, Component};
use crate::Clock;
use std::rc::Rc;

/// One of the six layers of doc ch. 6, bottom-up. The numeric order is
/// the dependency order: higher layers depend on lower ones, never the
/// reverse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Layer {
    /// 异构算力 — NPU · GPU · CPU · 安全区 · 端云链路.
    HeterogeneousCompute,
    /// 微内核 · Ring 0 — 能力校验 · 负能力 · 地址隔离 · 调度 · 无模型.
    Microkernel,
    /// AI 运行时 — 意图编译器 · 模型路由 · 上下文 · 投机 · 验证.
    AiRuntime,
    /// 语义系统服务 — 语义对象 · 记忆 · 现实缓存 · 能力 · 账本.
    SemanticServices,
    /// 确定化层 — 计划缓存 · 意图宏 · 触发器 · 失效检测.
    /// The only layer that grows bottom-up from usage (doc ch. 6).
    Determinization,
    /// 意图交互层 — 意图栏 · 生成式界面 · 渐进披露.
    IntentInteraction,
}

impl Layer {
    /// All six layers, bottom-up (index 0 = bottom).
    pub const fn all() -> &'static [Layer] {
        &[
            Layer::HeterogeneousCompute,
            Layer::Microkernel,
            Layer::AiRuntime,
            Layer::SemanticServices,
            Layer::Determinization,
            Layer::IntentInteraction,
        ]
    }

    /// Bottom-up position: 0 is the hardware, 5 is the user.
    pub const fn index(self) -> usize {
        match self {
            Layer::HeterogeneousCompute => 0,
            Layer::Microkernel => 1,
            Layer::AiRuntime => 2,
            Layer::SemanticServices => 3,
            Layer::Determinization => 4,
            Layer::IntentInteraction => 5,
        }
    }

    /// Chinese name, matching the doc ch. 6 diagram.
    pub const fn name(self) -> &'static str {
        match self {
            Layer::HeterogeneousCompute => "异构算力",
            Layer::Microkernel => "微内核",
            Layer::AiRuntime => "AI 运行时",
            Layer::SemanticServices => "语义系统服务",
            Layer::Determinization => "确定化层",
            Layer::IntentInteraction => "意图交互层",
        }
    }

    /// How deterministic this layer is (doc ch. 6, "确定性" column).
    /// The determinization layer is neither fully deterministic nor
    /// probabilistic: it *approaches* determinism as macros compile.
    pub const fn determinism(self) -> Determinism {
        match self {
            Layer::HeterogeneousCompute | Layer::Microkernel => Determinism::Deterministic,
            Layer::Determinization => Determinism::ApproachingDeterministic,
            Layer::AiRuntime | Layer::SemanticServices | Layer::IntentInteraction => {
                Determinism::Probabilistic
            }
        }
    }

    /// True below the trust boundary (doc ch. 6: the boundary sits
    /// between the microkernel and the AI runtime). Trusted layers are
    /// the TCB side; everything above is untrusted by design.
    pub const fn is_trusted(self) -> bool {
        self.index() < TRUST_BOUNDARY_INDEX
    }

    /// True only for the determinization layer: it is compiled from
    /// actual usage patterns at runtime, not designed up front.
    pub const fn is_grown_not_designed(self) -> bool {
        matches!(self, Layer::Determinization)
    }
}

impl std::fmt::Display for Layer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// How deterministic a layer is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Determinism {
    /// Fully deterministic: same input, same output, no model involved.
    Deterministic,
    /// Compiled from usage into deterministic paths over time; the
    /// layer tends toward determinism but is not there yet.
    ApproachingDeterministic,
    /// May call a model; output is not guaranteed.
    Probabilistic,
}

/// The trust boundary sits above this layer index: everything with
/// `index() < 2` (heterogeneous compute, microkernel) is trusted; the
/// AI runtime and everything above it is not.
pub const TRUST_BOUNDARY_INDEX: usize = 2;

/// The layer directly below the boundary — the highest trusted layer.
pub const TRUST_BOUNDARY_BELOW: Layer = Layer::Microkernel;

/// The layer directly above the boundary — the lowest untrusted layer.
pub const TRUST_BOUNDARY_ABOVE: Layer = Layer::AiRuntime;

// ---------------------------------------------------------------------------
// Module registry
// ---------------------------------------------------------------------------

/// Every library module in this crate and the layer it belongs to,
/// sorted by module name. The assignment rule: a module belongs to the
/// layer whose *mechanism* it implements, not the layer that calls it —
/// e.g. the capability *authority* is microkernel (it signs and
/// verifies), while the capability *objects* agents hold are issued
/// through the semantic-services view of the same system; the
/// degradation *gate* is microkernel because it decides what may run
/// when the model is gone.
///
/// The compute layer is thin on purpose: this prototype has no real
/// NPU/GPU code yet. What it does have at the hardware edge is the
/// always-on sensing power states (`sensing`), which is why that
/// module is the layer's only member today.
pub const MODULE_LAYERS: &[(&str, Layer)] = &[
    // -- 异构算力 --
    ("sensing", Layer::HeterogeneousCompute),
    // -- 微内核 --
    ("attention", Layer::Microkernel),
    ("capabilities", Layer::Microkernel),
    ("concurrency", Layer::Microkernel),
    ("crypto", Layer::Microkernel),
    ("deadlock", Layer::Microkernel),
    ("degradation", Layer::Microkernel),
    ("delegation", Layer::Microkernel),
    ("kernel", Layer::Microkernel),
    ("kernel_objects", Layer::Microkernel),
    ("resources", Layer::Microkernel),
    ("safety", Layer::Microkernel),
    ("schedulers", Layer::Microkernel),
    ("tcb", Layer::Microkernel),
    ("transactions", Layer::Microkernel),
    ("trust_sched", Layer::Microkernel),
    ("watchdog", Layer::Microkernel),
    ("watchdog_ladder", Layer::Microkernel),
    // -- AI 运行时 --
    ("cascade", Layer::AiRuntime),
    ("device", Layer::AiRuntime),
    ("drift", Layer::AiRuntime),
    ("injection", Layer::AiRuntime),
    ("intent", Layer::AiRuntime),
    ("runtime", Layer::AiRuntime),
    ("semantic_prefetch", Layer::AiRuntime),
    ("speculation", Layer::AiRuntime),
    ("typesys", Layer::AiRuntime),
    // -- 语义系统服务 --
    ("benchmark", Layer::SemanticServices),
    ("blackboard", Layer::SemanticServices),
    ("interop", Layer::SemanticServices),
    ("memory", Layer::SemanticServices),
    ("metrics", Layer::SemanticServices),
    ("taint", Layer::SemanticServices),
    ("tools", Layer::SemanticServices),
    ("trace", Layer::SemanticServices),
    ("validation", Layer::SemanticServices),
    ("version_vector", Layer::SemanticServices),
    ("worldcache", Layer::SemanticServices),
    // -- 确定化层 --
    ("determinization", Layer::Determinization),
    ("macro_ecology", Layer::Determinization),
    // -- 意图交互层 --
    ("bridge", Layer::IntentInteraction),
    ("disclosure", Layer::IntentInteraction),
    ("genui", Layer::IntentInteraction),
    ("robot_slice", Layer::IntentInteraction),
    ("trust", Layer::IntentInteraction),
];

/// The layer a module belongs to, or `None` if the module is not
/// registered (new modules must be added to [`MODULE_LAYERS`]).
pub fn layer_of(module: &str) -> Option<Layer> {
    MODULE_LAYERS
        .iter()
        .find(|(name, _)| *name == module)
        .map(|(_, layer)| *layer)
}

/// All registered modules in a layer, in registry order.
pub fn modules_in(layer: Layer) -> Vec<&'static str> {
    MODULE_LAYERS
        .iter()
        .filter(|(_, l)| *l == layer)
        .map(|(name, _)| *name)
        .collect()
}

/// Number of registered modules. The test pins this to the real module
/// count so a new module that forgets to register fails loudly.
pub fn module_count() -> usize {
    MODULE_LAYERS.len()
}

// ---------------------------------------------------------------------------
// Dependency direction
// ---------------------------------------------------------------------------

/// May `from` depend on `to`? A layer may depend only on itself or on
/// layers below it — never on a layer above it. This is the direction
/// table of doc ch. 6: the kernel never reaches up into the runtime.
pub const fn dependency_allowed(from: Layer, to: Layer) -> bool {
    to.index() <= from.index()
}

/// Same check by module name; `None` when either module is unregistered.
pub fn module_dependency_allowed(from_module: &str, to_module: &str) -> Option<bool> {
    let from = layer_of(from_module)?;
    let to = layer_of(to_module)?;
    Some(dependency_allowed(from, to))
}

/// One upward dependency: `from_module` reaches into a higher layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependencyViolation {
    pub from_module: &'static str,
    pub from_layer: Layer,
    pub to_module: &'static str,
    pub to_layer: Layer,
}

impl std::fmt::Display for DependencyViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "layering violation: {} ({}) depends on {} ({}), a higher layer",
            self.from_module, self.from_layer, self.to_module, self.to_layer
        )
    }
}
impl std::error::Error for DependencyViolation {}

/// Check one dependency edge; `Err` when it points upward.
pub fn check_dependency(
    from_module: &'static str,
    to_module: &'static str,
) -> Result<(), DependencyViolation> {
    match module_dependency_allowed(from_module, to_module) {
        Some(true) => Ok(()),
        Some(false) => Err(DependencyViolation {
            from_module,
            from_layer: layer_of(from_module).unwrap_or(Layer::Microkernel),
            to_module,
            to_layer: layer_of(to_module).unwrap_or(Layer::Microkernel),
        }),
        // Unregistered modules are not a direction violation — the
        // registry-coverage test catches them separately.
        None => Ok(()),
    }
}

/// Check a whole dependency list; returns every upward edge found.
pub fn check_dependencies(deps: &[(&'static str, &'static str)]) -> Vec<DependencyViolation> {
    deps.iter()
        .filter_map(|(from, to)| check_dependency(from, to).err())
        .collect()
}

// ---------------------------------------------------------------------------
// Trust boundary crossing
// ---------------------------------------------------------------------------

/// Does a call from `from` to `to` cross the trust boundary? Only
/// downward crossings from above the boundary into the trusted layers
/// do — and those must carry a capability (see [`KernelGateway`]).
pub const fn crosses_trust_boundary(from: Layer, to: Layer) -> bool {
    from.index() >= TRUST_BOUNDARY_INDEX && to.index() < TRUST_BOUNDARY_INDEX
}

/// Same as [`crosses_trust_boundary`], named for the rule it enforces:
/// a boundary crossing is only legal with a verified capability.
pub const fn requires_capability(from: Layer, to: Layer) -> bool {
    crosses_trust_boundary(from, to)
}

/// The single choke point through which above-boundary callers invoke
/// kernel-side operations. The AI runtime never touches the kernel
/// directly: it requests a capability through the normal application
/// flow ([`KernelGateway::request`]) and presents it here; the token
/// is verified *and consumed* before the operation runs, so a forged,
/// expired, revoked, denied or already-spent token never reaches the
/// kernel at all. This is the doc ch. 6 rule — "AI 运行时……通过正常的
/// 能力申请流程请求内核做事，和第三方 agent 待遇相同" — as code.
pub struct KernelGateway {
    authority: CapabilityAuthority,
}

impl KernelGateway {
    pub fn new(secret: impl Into<Vec<u8>>, clock: Rc<dyn Clock>) -> Self {
        KernelGateway {
            authority: CapabilityAuthority::new(secret, clock),
        }
    }

    /// Request a capability for `holder` through the normal flow: the
    /// kernel issues; the caller never signs its own token.
    pub fn request(&mut self, holder: &str, scope: Scope, ttl_ms: u64) -> Capability {
        self.authority.issue(holder, scope, ttl_ms)
    }

    /// Request a capability with a bounded number of uses.
    pub fn request_with_uses(
        &mut self,
        holder: &str,
        scope: Scope,
        ttl_ms: u64,
        max_uses: u32,
    ) -> Capability {
        self.authority
            .issue_with_uses(holder, scope, ttl_ms, max_uses)
    }

    /// Invoke a kernel-side operation with a capability. The token is
    /// verified and one use consumed first; on any verification
    /// failure the operation is never executed.
    pub fn call<T>(&mut self, cap: &Capability, op: impl FnOnce() -> T) -> Result<T, CapError> {
        self.authority.verify_and_consume(cap)?;
        Ok(op())
    }

    /// Revoke a token (and its whole delegation subtree).
    pub fn revoke(&mut self, id: u64) {
        self.authority.revoke(id);
    }

    /// Add a negative-capability rule, evaluated at verification time.
    pub fn add_deny(&mut self, rule: DenyRule) {
        self.authority.add_deny(rule);
    }

    /// How many times a token has been spent through this gateway.
    pub fn uses_of(&self, id: u64) -> u32 {
        self.authority.uses_of(id)
    }
}

// ---------------------------------------------------------------------------
// TCB agreement (doc ch. 20)
// ---------------------------------------------------------------------------

/// The layer a ch. 20 TCB component lives in. The four kernel-side
/// components are microkernel; the five AI-runtime sub-components are
/// AI runtime — the same boundary, stated twice, so the two chapters
/// cannot drift apart silently.
pub const fn layer_of_component(component: Component) -> Layer {
    match component {
        Component::CapabilityRevocation
        | Component::NegativeCapabilityPropagation
        | Component::IpcMessageIsolation
        | Component::Scheduler => Layer::Microkernel,
        Component::AiRuntimeIntentCompiler
        | Component::AiRuntimeModelRouting
        | Component::AiRuntimeContext
        | Component::AiRuntimeSpeculation
        | Component::AiRuntimeValidation => Layer::AiRuntime,
    }
}

/// True when the ch. 20 TCB table and the ch. 6 layer boundary agree
/// for every component: in-TCB components sit below the boundary,
/// AI-runtime components sit above it.
pub fn tcb_agrees_with_layers() -> bool {
    Component::all()
        .iter()
        .all(|c| tcb::in_tcb(*c) == layer_of_component(*c).is_trusted())
}

// ---------------------------------------------------------------------------
// No-model boot (doc ch. 6 acceptance criterion)
// ---------------------------------------------------------------------------

/// The layers the system needs in order to boot: exactly the trusted
/// layers below the boundary. Nothing above the boundary is required
/// to start the machine.
pub const fn boot_layers() -> &'static [Layer] {
    &[Layer::HeterogeneousCompute, Layer::Microkernel]
}

/// The modules in the boot set.
pub fn boot_modules() -> Vec<&'static str> {
    let mut modules = Vec::new();
    for layer in boot_layers() {
        modules.extend(modules_in(*layer));
    }
    modules
}

/// True when no boot module sits above the trust boundary — the
/// structural half of the ch. 6 criterion. The behavioural half is
/// the degradation manager's acceptance check (see [`boot_check`]).
pub fn boot_requires_no_model() -> bool {
    boot_modules()
        .iter()
        .all(|m| layer_of(m).is_some_and(|l| l.is_trusted()))
}

/// Outcome of the no-model boot check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootReport {
    /// The system boots without any model file (structural + behavioural).
    pub booted: bool,
    /// The modules the boot depends on (trusted layers only).
    pub boot_modules: Vec<&'static str>,
    /// Model calls are refused once the model is gone.
    pub model_call_denied: bool,
    /// The degradation mode the system landed in.
    pub mode: DegradationMode,
}

/// Run the doc ch. 6 acceptance check against a degradation manager
/// that has already been told the model is gone (call
/// `report_model_unavailable()` first): the system must still boot,
/// open files, and do everyday work by hand, while model calls are
/// refused. Combines the degradation manager's behavioural criterion
/// with the structural check that the boot set needs no model.
pub fn boot_check(manager: &DegradationManager) -> BootReport {
    let acceptance = manager.acceptance_boot();
    BootReport {
        booted: acceptance.passes() && boot_requires_no_model(),
        boot_modules: boot_modules(),
        model_call_denied: acceptance.model_call_denied,
        mode: acceptance.mode,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::DenyRule;
    use crate::typesys::Effect;
    use crate::ManualClock;

    fn gateway() -> (KernelGateway, Rc<ManualClock>) {
        let clock = Rc::new(ManualClock::new(1_000_000));
        let gw = KernelGateway::new(b"kernel-secret".to_vec(), clock.clone());
        (gw, clock)
    }

    fn file_scope() -> Scope {
        Scope::new("file.read", &["/docs"], &[Effect::Read])
    }

    #[test]
    fn six_layers_in_bottom_up_order() {
        let layers = Layer::all();
        assert_eq!(layers.len(), 6);
        assert_eq!(layers[0], Layer::HeterogeneousCompute);
        assert_eq!(layers[1], Layer::Microkernel);
        assert_eq!(layers[2], Layer::AiRuntime);
        assert_eq!(layers[3], Layer::SemanticServices);
        assert_eq!(layers[4], Layer::Determinization);
        assert_eq!(layers[5], Layer::IntentInteraction);
        for (i, layer) in layers.iter().enumerate() {
            assert_eq!(layer.index(), i);
            assert!(!layer.name().is_empty());
        }
    }

    #[test]
    fn trust_boundary_sits_between_microkernel_and_ai_runtime() {
        assert_eq!(TRUST_BOUNDARY_INDEX, 2);
        assert_eq!(TRUST_BOUNDARY_BELOW, Layer::Microkernel);
        assert_eq!(TRUST_BOUNDARY_ABOVE, Layer::AiRuntime);
        assert!(Layer::HeterogeneousCompute.is_trusted());
        assert!(Layer::Microkernel.is_trusted());
        assert!(!Layer::AiRuntime.is_trusted());
        assert!(!Layer::SemanticServices.is_trusted());
        assert!(!Layer::Determinization.is_trusted());
        assert!(!Layer::IntentInteraction.is_trusted());
    }

    #[test]
    fn determinism_grading_matches_doc() {
        assert_eq!(
            Layer::HeterogeneousCompute.determinism(),
            Determinism::Deterministic
        );
        assert_eq!(Layer::Microkernel.determinism(), Determinism::Deterministic);
        assert_eq!(Layer::AiRuntime.determinism(), Determinism::Probabilistic);
        assert_eq!(
            Layer::SemanticServices.determinism(),
            Determinism::Probabilistic
        );
        assert_eq!(
            Layer::Determinization.determinism(),
            Determinism::ApproachingDeterministic
        );
        assert_eq!(
            Layer::IntentInteraction.determinism(),
            Determinism::Probabilistic
        );
    }

    #[test]
    fn determinization_is_the_only_grown_layer() {
        let grown: Vec<Layer> = Layer::all()
            .iter()
            .copied()
            .filter(|l| l.is_grown_not_designed())
            .collect();
        assert_eq!(grown, vec![Layer::Determinization]);
    }

    #[test]
    fn every_module_registered_exactly_once() {
        // 45 library modules (everything in src/*.rs except lib.rs).
        // If this count drifts, a new module forgot to register — or a
        // deleted one is still listed.
        assert_eq!(module_count(), 45);
        let mut names: Vec<&str> = MODULE_LAYERS.iter().map(|(n, _)| *n).collect();
        // Registry order is deterministic: grouped by layer bottom-up,
        // alphabetically sorted within each layer.
        let mut prev_layer = Layer::HeterogeneousCompute;
        let mut prev_name = "";
        for (name, layer) in MODULE_LAYERS {
            assert!(
                layer.index() >= prev_layer.index(),
                "registry must stay grouped bottom-up"
            );
            if *layer == prev_layer {
                assert!(
                    *name > prev_name,
                    "registry must stay alphabetically sorted within a layer"
                );
            }
            prev_layer = *layer;
            prev_name = name;
        }
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 45, "duplicate module in registry");
        // The modules the BACKLOG item names explicitly.
        assert_eq!(layer_of("kernel"), Some(Layer::Microkernel));
        assert_eq!(layer_of("capabilities"), Some(Layer::Microkernel));
        assert_eq!(layer_of("tcb"), Some(Layer::Microkernel));
        assert_eq!(layer_of("intent"), Some(Layer::AiRuntime));
        assert_eq!(layer_of("cascade"), Some(Layer::AiRuntime));
        assert_eq!(layer_of("nonexistent"), None);
    }

    #[test]
    fn every_layer_has_at_least_one_module() {
        for layer in Layer::all() {
            assert!(
                !modules_in(*layer).is_empty(),
                "{layer} has no registered module"
            );
        }
    }

    #[test]
    fn dependency_direction_table() {
        // Same layer and downward are fine.
        assert!(dependency_allowed(Layer::Microkernel, Layer::Microkernel));
        assert!(dependency_allowed(Layer::AiRuntime, Layer::Microkernel));
        assert!(dependency_allowed(
            Layer::IntentInteraction,
            Layer::Determinization
        ));
        assert!(dependency_allowed(
            Layer::Determinization,
            Layer::SemanticServices
        ));
        // Upward is forbidden.
        assert!(!dependency_allowed(Layer::Microkernel, Layer::AiRuntime));
        assert!(!dependency_allowed(
            Layer::HeterogeneousCompute,
            Layer::Microkernel
        ));
        assert!(!dependency_allowed(
            Layer::Determinization,
            Layer::IntentInteraction
        ));
    }

    #[test]
    fn kernel_modules_must_not_depend_on_ai_runtime_modules() {
        // The BACKLOG item's core check, by the registry: no kernel-layer
        // module may reach into any AI-runtime module.
        let kernel_mods = modules_in(Layer::Microkernel);
        let runtime_mods = modules_in(Layer::AiRuntime);
        assert!(!kernel_mods.is_empty() && !runtime_mods.is_empty());
        for from in &kernel_mods {
            for to in &runtime_mods {
                assert_eq!(
                    module_dependency_allowed(from, to),
                    Some(false),
                    "{from} must not depend on {to}"
                );
            }
        }
        // And the reverse direction is the legal one.
        for from in &runtime_mods {
            for to in &kernel_mods {
                assert_eq!(
                    module_dependency_allowed(from, to),
                    Some(true),
                    "{from} may depend on {to}"
                );
            }
        }
    }

    #[test]
    fn check_dependencies_reports_only_upward_edges() {
        let deps = [
            ("kernel", "capabilities"),    // same layer: ok
            ("intent", "kernel"),          // downward: ok
            ("genui", "determinization"),  // downward: ok
            ("determinization", "memory"), // downward: ok
            ("kernel", "intent"),          // upward: violation
            ("capabilities", "cascade"),   // upward: violation
            ("worldcache", "genui"),       // upward: violation
        ];
        let violations = check_dependencies(&deps);
        assert_eq!(violations.len(), 3);
        assert_eq!(violations[0].from_module, "kernel");
        assert_eq!(violations[0].to_module, "intent");
        assert_eq!(violations[1].from_module, "capabilities");
        assert_eq!(violations[2].from_module, "worldcache");
        assert!(check_dependency("kernel", "capabilities").is_ok());
        assert!(check_dependency("kernel", "intent").is_err());
    }

    #[test]
    fn boundary_crossing_needs_a_capability() {
        assert!(crosses_trust_boundary(Layer::AiRuntime, Layer::Microkernel));
        assert!(requires_capability(
            Layer::IntentInteraction,
            Layer::HeterogeneousCompute
        ));
        // Within one side of the boundary, no crossing.
        assert!(!crosses_trust_boundary(
            Layer::Microkernel,
            Layer::HeterogeneousCompute
        ));
        assert!(!crosses_trust_boundary(
            Layer::AiRuntime,
            Layer::SemanticServices
        ));
    }

    #[test]
    fn runtime_call_to_kernel_needs_verified_capability() {
        let (mut gw, _clock) = gateway();
        let cap = gw.request("ai-runtime", file_scope(), 600_000);
        let ran = gw.call(&cap, || 42).unwrap();
        assert_eq!(ran, 42);
        assert_eq!(gw.uses_of(cap.id()), 1);
    }

    #[test]
    fn forged_capability_never_reaches_the_kernel() {
        let (mut gw, _clock) = gateway();
        let real = gw.request("ai-runtime", file_scope(), 600_000);
        let mut forged = real.clone();
        forged.sig = [7u8; 32];
        let mut ran = false;
        let result = gw.call(&forged, || {
            ran = true;
        });
        assert!(result.is_err());
        assert!(!ran, "kernel op must not run on a forged token");
    }

    #[test]
    fn expired_capability_cannot_cross_boundary() {
        let (mut gw, clock) = gateway();
        let cap = gw.request("ai-runtime", file_scope(), 60_000);
        clock.advance(60_000);
        let mut ran = false;
        assert!(gw
            .call(&cap, || {
                ran = true;
            })
            .is_err());
        assert!(!ran);
    }

    #[test]
    fn single_use_capability_cannot_be_replayed() {
        let (mut gw, _clock) = gateway();
        let cap = gw.request_with_uses("ai-runtime", file_scope(), 600_000, 1);
        assert!(gw.call(&cap, || {}).is_ok());
        assert!(gw.call(&cap, || {}).is_err());
    }

    #[test]
    fn revoked_and_denied_capabilities_cannot_cross_boundary() {
        let (mut gw, _clock) = gateway();
        let cap = gw.request("ai-runtime", file_scope(), 600_000);
        gw.revoke(cap.id());
        assert!(gw.call(&cap, || {}).is_err());

        let (mut gw, _clock) = gateway();
        gw.add_deny(DenyRule::for_tool("file.read", "/docs"));
        let cap = gw.request("ai-runtime", file_scope(), 600_000);
        assert!(gw.call(&cap, || {}).is_err());
    }

    #[test]
    fn boot_set_needs_no_model() {
        assert!(boot_requires_no_model());
        let boot = boot_modules();
        assert!(!boot.is_empty());
        for m in &boot {
            let layer = layer_of(m).unwrap();
            assert!(layer.is_trusted(), "{m} is above the boundary");
            assert_ne!(layer, Layer::AiRuntime);
        }
        // Nothing above the boundary is in the boot set.
        for layer in [
            Layer::AiRuntime,
            Layer::SemanticServices,
            Layer::Determinization,
            Layer::IntentInteraction,
        ] {
            for m in modules_in(layer) {
                assert!(!boot.contains(&m), "{m} must not be needed to boot");
            }
        }
    }

    #[test]
    fn no_model_boot_assertion() {
        let clock = Rc::new(ManualClock::new(1_000_000));
        let mut mgr = DegradationManager::new(clock);
        // Model present: the acceptance criterion must NOT claim a
        // no-model boot, because model calls are still allowed.
        assert!(!boot_check(&mgr).booted);

        // Delete every model file: report the trigger, then boot.
        mgr.report_model_unavailable();
        let report = boot_check(&mgr);
        assert!(report.booted, "system must boot without any model file");
        assert!(report.model_call_denied);
        assert_eq!(report.mode, DegradationMode::MacroOnly);
        assert_eq!(report.boot_modules, boot_modules());
    }

    #[test]
    fn no_model_boot_holds_at_manual_rung_too() {
        let clock = Rc::new(ManualClock::new(1_000_000));
        let mut mgr = DegradationManager::new(clock);
        mgr.report_model_unavailable();
        mgr.report_battery(5); // critical battery: down to Manual
        let report = boot_check(&mgr);
        assert!(report.booted, "manual rung must still boot");
        assert_eq!(report.mode, DegradationMode::Manual);
    }

    #[test]
    fn tcb_boundary_agrees_with_layer_boundary() {
        assert!(tcb_agrees_with_layers());
        for component in Component::all() {
            let layer = layer_of_component(*component);
            assert_eq!(tcb::in_tcb(*component), layer.is_trusted());
            if component.is_ai_runtime() {
                assert_eq!(layer, Layer::AiRuntime);
            } else {
                assert_eq!(layer, Layer::Microkernel);
            }
        }
    }
}
