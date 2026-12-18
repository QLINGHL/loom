//! Capability tokens (doc ch. 8 + ch. 13).
//!
//! A capability is an unforgeable, attenuable, short-lived, revocable
//! bearer token issued *only* by the kernel-side [`CapabilityAuthority`]:
//!
//! * **Unforgeable** — claims are HMAC-signed with the authority's secret.
//!   The token is a plain readable struct (like a JWT): anyone may inspect
//!   it, but mutating any claim invalidates the signature.
//! * **Attenuation only narrows** — deriving a child token requires the new
//!   scope to be a subset of the parent's, and its expiry cannot exceed the
//!   parent's. There is no API that widens a scope. Narrowing applies to
//!   every dimension of the grant, not just scope: a derived token's
//!   *lifetime* is bounded by its ancestors' expiry (renewal cannot push a
//!   delegate past the bound it was delegated under), and its *use budget*
//!   is shared with the whole delegation tree (deriving children never
//!   multiplies the number of times the grant can be exercised).
//! * **Short leases** — every token carries an expiry checked against the
//!   injected clock on each verification.
//! * **Revocation is total** — revoking a token revokes its whole delegation
//!   subtree.
//! * **Negative capabilities are monotonic** (doc ch. 13): a deny rule
//!   applies to a scope and to *every scope derived from it*, and it is
//!   evaluated at verification time — so a deny added *after* a delegation
//!   still blocks the delegate. Deny can never be attenuated away.
//! * **Renewal re-evaluates risk** (doc ch. 13): a long task renews its
//!   short lease instead of holding a long one, and renewal is a fresh
//!   decision, not a silent extension — current deny rules, revocation,
//!   expiry and remaining uses are all re-checked, high-risk scopes need
//!   a fresh user confirmation, the new lease is never longer than the
//!   original window, consumed uses carry over, and the old token is
//!   superseded so two live copies never coexist.

use crate::crypto::{hex, hmac_sha256, mac_eq};
use crate::typesys::{derive_risk, Effect, Risk};
use crate::Clock;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;

/// What a capability authorizes: one tool, a set of resources, a set of
/// effects. Scopes are the currency of attenuation: a child scope must be a
/// subset of its parent's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scope {
    pub tool: String,
    pub resources: BTreeSet<String>,
    pub effects: BTreeSet<Effect>,
}

impl Scope {
    pub fn new(tool: impl Into<String>, resources: &[&str], effects: &[Effect]) -> Self {
        Scope {
            tool: tool.into(),
            resources: resources.iter().map(|s| s.to_string()).collect(),
            effects: effects.iter().copied().collect(),
        }
    }

    /// `self` ⊆ `other`: same tool, resources and effects both subsets.
    pub fn is_subset_of(&self, other: &Scope) -> bool {
        self.tool == other.tool
            && self.resources.is_subset(&other.resources)
            && self.effects.is_subset(&other.effects)
    }

    /// Does this scope touch anything the deny rule forbids?
    fn intersects_deny(&self, deny: &DenyRule) -> bool {
        if let Some(tool) = &deny.tool {
            if *tool != self.tool {
                return false;
            }
        }
        let effect_hit = deny.effects.is_empty() || !self.effects.is_disjoint(&deny.effects);
        let resource_hit = self
            .resources
            .iter()
            .any(|r| r.starts_with(&deny.resource_prefix));
        effect_hit && resource_hit
    }
}

/// A negative capability: "no capability at or below this scope may ever be
/// exercised" (doc ch. 13). An empty `effects` set means all effects; an
/// empty `resource_prefix` matches every resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenyRule {
    pub tool: Option<String>,
    pub resource_prefix: String,
    pub effects: BTreeSet<Effect>,
}

impl DenyRule {
    pub fn for_tool(tool: &str, resource_prefix: &str) -> Self {
        DenyRule {
            tool: Some(tool.to_string()),
            resource_prefix: resource_prefix.to_string(),
            effects: BTreeSet::new(),
        }
    }
}

/// The signed payload of a capability token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapClaims {
    pub id: u64,
    pub holder: String,
    pub scope: Scope,
    pub issued_ms: u64,
    pub expires_ms: u64,
    pub max_uses: u32,
    pub parent: Option<u64>,
    pub generation: u32,
}

impl CapClaims {
    /// Deterministic encoding that the signature covers. Any change to any
    /// field changes this string and thus breaks the signature. Every
    /// string field is length-prefixed and every set carries its count:
    /// with plain separator joins, one resource named "a,b" encoded
    /// identically to the two resources "a" and "b" (and an empty set
    /// identically to one empty resource), so a holder could widen its
    /// own scope by editing the readable claims while the signature
    /// still verified — "unforgeable" (doc ch. 13) requires the encoding
    /// itself to be injective, not just the MAC.
    fn canonical(&self) -> String {
        fn field(s: &str) -> String {
            format!("{}:{}", s.len(), s)
        }
        let resources: Vec<String> = self.scope.resources.iter().map(|s| field(s)).collect();
        let effects: Vec<String> = self.scope.effects.iter().map(|e| field(e.name())).collect();
        format!(
            "cap:v2|id={}|holder={}|tool={}|resources={}:[{}]|effects={}:[{}]|issued={}|expires={}|max_uses={}|parent={}|gen={}",
            self.id,
            field(&self.holder),
            field(&self.scope.tool),
            resources.len(),
            resources.join(","),
            effects.len(),
            effects.join(","),
            self.issued_ms,
            self.expires_ms,
            self.max_uses,
            self.parent.map(|p| format!("some:{p}")).unwrap_or_else(|| "none".to_string()),
            self.generation
        )
    }
}

/// A capability token: claims plus the authority's HMAC over them.
/// Fields are public (bearer-token style); integrity comes from the
/// signature, exactly as with a JWT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capability {
    pub claims: CapClaims,
    pub sig: [u8; 32],
}

impl Capability {
    pub fn id(&self) -> u64 {
        self.claims.id
    }
    pub fn holder(&self) -> &str {
        &self.claims.holder
    }
    pub fn scope(&self) -> &Scope {
        &self.claims.scope
    }
    /// Short fingerprint for ledger entries and logs.
    pub fn fingerprint(&self) -> String {
        hex(&self.sig[..6])
    }
}

/// A single-use capability. The only way to spend it is to hand the whole
/// value to the kernel (`Kernel::act_linear` consumes `self`), so spending
/// the same linear capability twice is impossible *by construction* — the
/// borrow checker rejects the second use at compile time. This is the
/// affine-type reading of doc ch. 7's linear arrow, in the type system
/// rather than in a runtime counter. Deliberately not `Clone`: a cloneable
/// linear capability could be spent once per clone, which is exactly the
/// double-spend the type exists to prevent.
#[derive(Debug, PartialEq, Eq)]
pub struct LinearCapability {
    cap: Capability,
}

impl LinearCapability {
    pub fn new(cap: Capability) -> Self {
        LinearCapability { cap }
    }
    pub fn capability(&self) -> &Capability {
        &self.cap
    }
    /// Consume the wrapper and return the underlying token (kernel-side).
    pub fn into_capability(self) -> Capability {
        self.cap
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CapError {
    BadSignature,
    Expired { expires_ms: u64, now_ms: u64 },
    Revoked { id: u64 },
    Denied,
    UsesExhausted { id: u64 },
    NotSubset,
    ExpiryExceedsParent,
    Unknown { id: u64 },
    /// The token was replaced by a renewed lease; only the newest
    /// token of a renewal chain is live.
    Superseded { id: u64 },
    /// Renewal asked for a lease longer than the original window
    /// (or a zero lease): renewal never widens the grant in time.
    InvalidLease { requested_ms: u64, max_ms: u64 },
    /// High/Critical-risk scopes may only renew with a fresh user
    /// confirmation (doc ch. 13, risk re-evaluation at renewal).
    RenewalNeedsConfirmation { risk: Risk },
}

impl std::fmt::Display for CapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CapError::BadSignature => write!(f, "capability signature invalid (forged or tampered)"),
            CapError::Expired { expires_ms, now_ms } => {
                write!(f, "capability expired at {expires_ms} (now {now_ms})")
            }
            CapError::Revoked { id } => write!(f, "capability {id} has been revoked"),
            CapError::Denied => write!(f, "capability intersects a negative-capability deny rule"),
            CapError::UsesExhausted { id } => write!(f, "capability {id} has no uses left"),
            CapError::NotSubset => write!(f, "derived scope is not a subset of the parent scope"),
            CapError::ExpiryExceedsParent => write!(f, "derived expiry exceeds the parent's expiry"),
            CapError::Unknown { id } => write!(f, "capability {id} was not issued by this authority"),
            CapError::Superseded { id } => {
                write!(f, "capability {id} was superseded by a renewed lease")
            }
            CapError::InvalidLease { requested_ms, max_ms } => {
                write!(f, "renewal lease {requested_ms}ms exceeds the original {max_ms}ms window")
            }
            CapError::RenewalNeedsConfirmation { risk } => {
                write!(f, "renewing a {}-risk capability needs fresh user confirmation", risk.name())
            }
        }
    }
}
impl std::error::Error for CapError {}

/// What the caller can present at renewal time for the risk
/// re-evaluation (doc ch. 13). A confirmation is *fresh* evidence the
/// user still wants this grant alive; it is not stored on the token.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenewalContext {
    pub user_confirmed: bool,
}

impl RenewalContext {
    pub fn confirmed() -> Self {
        RenewalContext { user_confirmed: true }
    }
}

/// The kernel-side issuer/verifier. Holds the signing secret; userland code
/// never sees it, which is what makes tokens unforgeable.
pub struct CapabilityAuthority {
    secret: Vec<u8>,
    clock: Rc<dyn Clock>,
    next_id: u64,
    issued: HashSet<u64>,
    revoked: HashSet<u64>,
    superseded: HashSet<u64>,
    children: HashMap<u64, Vec<u64>>,
    /// Consumed uses, keyed by use-pool root id (see `pools`).
    uses: HashMap<u64, u32>,
    /// Token id → use-pool root id. A root grant opens a pool; every
    /// token derived from it by attenuation or renewal draws from the
    /// same pool, so the tree as a whole can be exercised at most
    /// `max_uses` times. Without this, attenuation copied the parent's
    /// full `max_uses` to each child with an independent counter, and a
    /// single-use grant could be amplified into arbitrarily many uses
    /// by deriving enough children.
    pools: HashMap<u64, u64>,
    /// Token id → ancestor expiry ceiling (ms). Root grants are
    /// unbounded (`u64::MAX`): they may renew past their own expiry,
    /// with risk re-evaluation. A token derived by attenuation is
    /// bounded by `min(parent ceiling, parent expiry)` — the lifetime
    /// it was delegated under — and renewal inherits the ceiling, so a
    /// delegate can never renew its way past its delegator's bound.
    ceilings: HashMap<u64, u64>,
    denies: Vec<DenyRule>,
}

impl CapabilityAuthority {
    pub fn new(secret: impl Into<Vec<u8>>, clock: Rc<dyn Clock>) -> Self {
        CapabilityAuthority {
            secret: secret.into(),
            clock,
            next_id: 1,
            issued: HashSet::new(),
            revoked: HashSet::new(),
            superseded: HashSet::new(),
            children: HashMap::new(),
            uses: HashMap::new(),
            pools: HashMap::new(),
            ceilings: HashMap::new(),
            denies: Vec::new(),
        }
    }

    fn sign(&self, claims: &CapClaims) -> [u8; 32] {
        hmac_sha256(&self.secret, claims.canonical().as_bytes())
    }

    /// Issue a fresh root capability with the default short lease
    /// accounting (unbounded uses unless [`issue_with_uses`] is used).
    pub fn issue(&mut self, holder: &str, scope: Scope, ttl_ms: u64) -> Capability {
        self.issue_with_uses(holder, scope, ttl_ms, u32::MAX)
    }

    pub fn issue_with_uses(
        &mut self,
        holder: &str,
        scope: Scope,
        ttl_ms: u64,
        max_uses: u32,
    ) -> Capability {
        let now = self.clock.now_ms();
        let claims = CapClaims {
            id: self.next_id,
            holder: holder.to_string(),
            scope,
            issued_ms: now,
            expires_ms: now + ttl_ms,
            max_uses,
            parent: None,
            generation: 0,
        };
        self.next_id += 1;
        self.issued.insert(claims.id);
        // A root grant opens its own use pool and has no ancestor
        // ceiling: renewal may extend it, with risk re-evaluation.
        self.pools.insert(claims.id, claims.id);
        self.ceilings.insert(claims.id, u64::MAX);
        let sig = self.sign(&claims);
        Capability { claims, sig }
    }

    /// The use pool a token draws from (its root grant's id).
    fn pool_of(&self, id: u64) -> u64 {
        self.pools.get(&id).copied().unwrap_or(id)
    }

    /// Verify a token end-to-end: issued here, signature intact, not
    /// expired (neither its own lease nor its ancestor ceiling), not
    /// revoked, not denied, uses remaining in its pool.
    pub fn verify(&self, cap: &Capability) -> Result<(), CapError> {
        if !self.issued.contains(&cap.claims.id) {
            return Err(CapError::Unknown { id: cap.claims.id });
        }
        let expected = self.sign(&cap.claims);
        if !mac_eq(&expected, &cap.sig) {
            return Err(CapError::BadSignature);
        }
        let now = self.clock.now_ms();
        if now >= cap.claims.expires_ms {
            return Err(CapError::Expired { expires_ms: cap.claims.expires_ms, now_ms: now });
        }
        // The ancestor ceiling binds even if the token's own lease were
        // somehow longer: a delegate's authority ends where the bound
        // it was delegated under ends.
        let ceiling = self.ceilings.get(&cap.claims.id).copied().unwrap_or(u64::MAX);
        if now >= ceiling {
            return Err(CapError::Expired { expires_ms: ceiling, now_ms: now });
        }
        if self.revoked.contains(&cap.claims.id) {
            return Err(CapError::Revoked { id: cap.claims.id });
        }
        if self.superseded.contains(&cap.claims.id) {
            return Err(CapError::Superseded { id: cap.claims.id });
        }
        if self.denies.iter().any(|d| cap.claims.scope.intersects_deny(d)) {
            return Err(CapError::Denied);
        }
        // Uses are counted against the whole delegation tree's pool,
        // not per token: parent and children together may be exercised
        // at most `max_uses` times (every token in a tree carries the
        // root grant's `max_uses`).
        let used = self.uses.get(&self.pool_of(cap.claims.id)).copied().unwrap_or(0);
        if used >= cap.claims.max_uses {
            return Err(CapError::UsesExhausted { id: cap.claims.id });
        }
        Ok(())
    }

    /// Verify and record one use of the token, charged to its pool.
    pub fn verify_and_consume(&mut self, cap: &Capability) -> Result<CapClaims, CapError> {
        self.verify(cap)?;
        let pool = self.pool_of(cap.claims.id);
        *self.uses.entry(pool).or_insert(0) += 1;
        Ok(cap.claims.clone())
    }

    /// Derive a strictly narrower token from `parent` (delegation is
    /// attenuation under a new holder). Refuses — by construction of the
    /// API — any widening of tool, resources, effects or lifetime. The
    /// child also inherits the parent's use pool (deriving children
    /// never multiplies the grant's use budget) and an expiry ceiling
    /// of `min(parent ceiling, parent expiry)` that bounds every later
    /// renewal of the child.
    pub fn attenuate(
        &mut self,
        parent: &Capability,
        new_holder: &str,
        narrower: Scope,
        ttl_ms: u64,
    ) -> Result<Capability, CapError> {
        self.verify(parent)?;
        if !narrower.is_subset_of(&parent.claims.scope) {
            return Err(CapError::NotSubset);
        }
        let now = self.clock.now_ms();
        let expires = now + ttl_ms;
        if expires > parent.claims.expires_ms {
            return Err(CapError::ExpiryExceedsParent);
        }
        let claims = CapClaims {
            id: self.next_id,
            holder: new_holder.to_string(),
            scope: narrower,
            issued_ms: now,
            expires_ms: expires,
            max_uses: parent.claims.max_uses,
            parent: Some(parent.claims.id),
            generation: parent.claims.generation + 1,
        };
        self.next_id += 1;
        self.issued.insert(claims.id);
        self.children.entry(parent.claims.id).or_default().push(claims.id);
        let pool = self.pool_of(parent.claims.id);
        self.pools.insert(claims.id, pool);
        let parent_ceiling = self.ceilings.get(&parent.claims.id).copied().unwrap_or(u64::MAX);
        self.ceilings.insert(claims.id, parent_ceiling.min(parent.claims.expires_ms));
        let sig = self.sign(&claims);
        Ok(Capability { claims, sig })
    }

    /// Renew a short lease for a long task (doc ch. 13: "长期任务需续租，
    /// 续租时重新评估风险"). Renewal is a fresh decision against current
    /// state, never a silent extension of `expires_ms`:
    ///
    /// * the old token must verify *now* — expired, revoked, newly
    ///   denied or use-exhausted tokens cannot renew (an expired lease
    ///   must be re-requested from scratch, or the lease means nothing);
    /// * the new lease may not exceed the original lease window;
    /// * the new expiry may not pass the token's ancestor ceiling: a
    ///   root grant may renew past its own expiry, but a delegate may
    ///   never renew past the bound it was delegated under — otherwise
    ///   attenuation's lifetime clamp could be undone one renewal at a
    ///   time, and delegated authority would never expire;
    /// * holder, scope and `max_uses` carry over unchanged, and uses
    ///   already consumed carry over too (the renewed token draws from
    ///   the same use pool) — renewal cannot widen the grant or reset
    ///   its use budget;
    /// * High/Critical-risk scopes (per [`derive_risk`]) require a
    ///   fresh user confirmation in `ctx`;
    /// * the old token is superseded the moment the new one is issued,
    ///   and the new token hangs under the old one in the delegation
    ///   tree, so revoking the original still cascades to the renewal.
    ///
    /// A refused renewal leaves the old token exactly as it was: it
    /// stays live until its own expiry.
    pub fn renew(
        &mut self,
        cap: &Capability,
        ttl_ms: u64,
        ctx: &RenewalContext,
    ) -> Result<Capability, CapError> {
        self.verify(cap)?;
        let original_lease = cap.claims.expires_ms - cap.claims.issued_ms;
        if ttl_ms == 0 || ttl_ms > original_lease {
            return Err(CapError::InvalidLease { requested_ms: ttl_ms, max_ms: original_lease });
        }
        let risk = derive_risk(&cap.claims.scope.effects);
        if risk >= Risk::High && !ctx.user_confirmed {
            return Err(CapError::RenewalNeedsConfirmation { risk });
        }
        let now = self.clock.now_ms();
        let ceiling = self.ceilings.get(&cap.claims.id).copied().unwrap_or(u64::MAX);
        if now.saturating_add(ttl_ms) > ceiling {
            return Err(CapError::ExpiryExceedsParent);
        }
        let claims = CapClaims {
            id: self.next_id,
            holder: cap.claims.holder.clone(),
            scope: cap.claims.scope.clone(),
            issued_ms: now,
            expires_ms: now + ttl_ms,
            max_uses: cap.claims.max_uses,
            parent: Some(cap.claims.id),
            generation: cap.claims.generation + 1,
        };
        self.next_id += 1;
        self.issued.insert(claims.id);
        self.children.entry(cap.claims.id).or_default().push(claims.id);
        // Same pool, same ceiling: consumed uses carry over by
        // construction, and the renewal chain stays under the bound
        // the original token was delegated under.
        let pool = self.pool_of(cap.claims.id);
        self.pools.insert(claims.id, pool);
        self.ceilings.insert(claims.id, ceiling);
        self.superseded.insert(cap.claims.id);
        let sig = self.sign(&claims);
        Ok(Capability { claims, sig })
    }

    /// Revoke a token and its entire delegation subtree. Returns the ids
    /// *newly* revoked by this call (the token plus every descendant not
    /// already revoked), so the kernel can react to exactly what this
    /// revocation killed — aborting in-flight work that used those caps
    /// (doc ch. 13: "one-click recall; in-flight actions abort at once
    /// and compensation fires"). Revoking an already-revoked subtree is
    /// idempotent and returns an empty vec.
    pub fn revoke(&mut self, id: u64) -> Vec<u64> {
        let mut newly = Vec::new();
        let mut stack = vec![id];
        while let Some(cur) = stack.pop() {
            if self.revoked.insert(cur) {
                newly.push(cur);
            }
            if let Some(kids) = self.children.get(&cur) {
                stack.extend(kids.iter().copied());
            }
        }
        newly
    }

    /// Add a negative-capability rule. Rules are evaluated at verification
    /// time against the presented scope, so they bind every existing and
    /// future derivation of a matching scope — monotonic by construction.
    pub fn add_deny(&mut self, rule: DenyRule) {
        self.denies.push(rule);
    }

    pub fn is_denied(&self, scope: &Scope) -> bool {
        self.denies.iter().any(|d| scope.intersects_deny(d))
    }

    /// Uses consumed so far from the pool `id` draws from — i.e. by the
    /// token and every other token in its delegation tree combined.
    pub fn uses_of(&self, id: u64) -> u32 {
        self.uses.get(&self.pool_of(id)).copied().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ManualClock;

    fn authority(clock: &Rc<ManualClock>) -> CapabilityAuthority {
        CapabilityAuthority::new(b"kernel-secret".to_vec(), clock.clone())
    }

    fn clock() -> Rc<ManualClock> {
        Rc::new(ManualClock::new(1_000_000))
    }

    fn file_scope() -> Scope {
        Scope::new("file.read", &["/docs", "/docs/a.txt"], &[Effect::Read])
    }

    #[test]
    fn issued_token_verifies() {
        let c = clock();
        let mut auth = authority(&c);
        let cap = auth.issue("agent-1", file_scope(), 600_000);
        assert!(auth.verify(&cap).is_ok());
        assert_eq!(cap.claims.holder, "agent-1");
        assert_eq!(cap.claims.generation, 0);
    }

    #[test]
    fn tampered_scope_breaks_signature() {
        let c = clock();
        let mut auth = authority(&c);
        let mut cap = auth.issue("agent-1", file_scope(), 600_000);
        // Attacker tries to widen the resource set in the token itself.
        cap.claims.scope.resources.insert("/etc/passwd".to_string());
        assert_eq!(auth.verify(&cap), Err(CapError::BadSignature));
    }

    #[test]
    fn scope_widening_by_separator_splitting_breaks_signature() {
        let c = clock();
        let mut auth = authority(&c);
        // One resource whose name contains the old join separator.
        let mut cap = auth.issue(
            "agent-1",
            Scope::new("file.read", &["/docs/a.txt,/etc/passwd"], &[Effect::Read]),
            600_000,
        );
        assert!(auth.verify(&cap).is_ok());
        // Splitting it into two resources must not keep the signature:
        // that is exactly the widening the injective encoding prevents.
        cap.claims.scope.resources =
            ["/docs/a.txt".to_string(), "/etc/passwd".to_string()].into_iter().collect();
        assert_eq!(auth.verify(&cap), Err(CapError::BadSignature));
        // Empty resource set vs one empty-named resource likewise.
        let mut cap = auth.issue("agent-1", Scope::new("file.read", &[], &[Effect::Read]), 600_000);
        cap.claims.scope.resources.insert(String::new());
        assert_eq!(auth.verify(&cap), Err(CapError::BadSignature));
        // Holder/tool boundary cannot be shifted either.
        let mut cap = auth.issue("agent|tool=file.write", file_scope(), 600_000);
        cap.claims.holder = "agent".to_string();
        cap.claims.scope.tool = "file.write|tool=file.read".to_string();
        assert_eq!(auth.verify(&cap), Err(CapError::BadSignature));
    }

    #[test]
    fn forged_token_from_scratch_is_rejected() {
        let c = clock();
        let mut auth = authority(&c);
        let real = auth.issue("agent-1", file_scope(), 600_000);
        // Attacker fabricates claims and guesses a signature.
        let mut forged = real.clone();
        forged.sig = [7u8; 32];
        assert_eq!(auth.verify(&forged), Err(CapError::BadSignature));
        // A token "issued" by a different authority (different secret) too.
        let mut other = CapabilityAuthority::new(b"other-secret".to_vec(), c.clone());
        let foreign = other.issue("agent-1", file_scope(), 600_000);
        assert!(matches!(
            auth.verify(&foreign),
            Err(CapError::Unknown { .. }) | Err(CapError::BadSignature)
        ));
    }

    #[test]
    fn expired_token_is_rejected_after_lease() {
        let c = clock();
        let mut auth = authority(&c);
        let cap = auth.issue("agent-1", file_scope(), 600_000); // 10 min
        assert!(auth.verify(&cap).is_ok());
        c.advance(600_000);
        assert!(matches!(auth.verify(&cap), Err(CapError::Expired { .. })));
    }

    #[test]
    fn attenuation_narrows_and_links_parent() {
        let c = clock();
        let mut auth = authority(&c);
        let parent = auth.issue("agent-1", file_scope(), 600_000);
        let child = auth
            .attenuate(&parent, "agent-2", Scope::new("file.read", &["/docs/a.txt"], &[Effect::Read]), 60_000)
            .unwrap();
        assert_eq!(child.claims.parent, Some(parent.id()));
        assert_eq!(child.claims.generation, 1);
        assert!(auth.verify(&child).is_ok());
    }

    #[test]
    fn attenuation_cannot_widen_resources_or_effects() {
        let c = clock();
        let mut auth = authority(&c);
        let parent = auth.issue("agent-1", file_scope(), 600_000);
        let wider_resources =
            Scope::new("file.read", &["/docs", "/docs/a.txt", "/secrets"], &[Effect::Read]);
        assert_eq!(auth.attenuate(&parent, "agent-2", wider_resources, 60_000), Err(CapError::NotSubset));
        let wider_effects = Scope::new("file.read", &["/docs"], &[Effect::Read, Effect::Write]);
        assert_eq!(auth.attenuate(&parent, "agent-2", wider_effects, 60_000), Err(CapError::NotSubset));
        let other_tool = Scope::new("file.write", &["/docs"], &[Effect::Read]);
        assert_eq!(auth.attenuate(&parent, "agent-2", other_tool, 60_000), Err(CapError::NotSubset));
    }

    #[test]
    fn attenuation_cannot_extend_lifetime() {
        let c = clock();
        let mut auth = authority(&c);
        let parent = auth.issue("agent-1", file_scope(), 60_000);
        let child_scope = Scope::new("file.read", &["/docs"], &[Effect::Read]);
        assert_eq!(
            auth.attenuate(&parent, "agent-2", child_scope, 120_000),
            Err(CapError::ExpiryExceedsParent)
        );
    }

    #[test]
    fn revocation_cascades_to_descendants() {
        let c = clock();
        let mut auth = authority(&c);
        let parent = auth.issue("agent-1", file_scope(), 600_000);
        let child = auth
            .attenuate(&parent, "agent-2", Scope::new("file.read", &["/docs"], &[Effect::Read]), 60_000)
            .unwrap();
        let grandchild = auth
            .attenuate(&child, "agent-3", Scope::new("file.read", &["/docs"], &[Effect::Read]), 30_000)
            .unwrap();
        auth.revoke(parent.id());
        assert!(matches!(auth.verify(&parent), Err(CapError::Revoked { .. })));
        assert!(matches!(auth.verify(&child), Err(CapError::Revoked { .. })));
        assert!(matches!(auth.verify(&grandchild), Err(CapError::Revoked { .. })));
    }

    #[test]
    fn deny_rule_blocks_existing_delegation_monotonically() {
        let c = clock();
        let mut auth = authority(&c);
        let fin = Scope::new("file.read", &["/finance", "/finance/q3.xlsx"], &[Effect::Read]);
        let parent = auth.issue("agent-1", fin.clone(), 600_000);
        let child = auth
            .attenuate(&parent, "agent-2", Scope::new("file.read", &["/finance/q3.xlsx"], &[Effect::Read]), 60_000)
            .unwrap();
        assert!(auth.verify(&child).is_ok());
        // Policy lands *after* the delegation: "no agent reads /finance".
        auth.add_deny(DenyRule::for_tool("file.read", "/finance"));
        assert_eq!(auth.verify(&parent), Err(CapError::Denied));
        // The derived token cannot attenuate the deny away.
        assert_eq!(auth.verify(&child), Err(CapError::Denied));
        // And no new derivation from a denied parent is possible either.
        assert!(auth.attenuate(&parent, "agent-3", fin, 60_000).is_err());
    }

    #[test]
    fn deny_rule_is_scoped_and_does_not_block_unrelated() {
        let c = clock();
        let mut auth = authority(&c);
        auth.add_deny(DenyRule::for_tool("file.read", "/finance"));
        let cap = auth.issue("agent-1", file_scope(), 600_000);
        assert!(auth.verify(&cap).is_ok());
    }

    #[test]
    fn use_limit_is_enforced() {
        let c = clock();
        let mut auth = authority(&c);
        let cap = auth.issue_with_uses("agent-1", file_scope(), 600_000, 2);
        assert!(auth.verify_and_consume(&cap).is_ok());
        assert!(auth.verify_and_consume(&cap).is_ok());
        assert_eq!(auth.verify(&cap), Err(CapError::UsesExhausted { id: cap.id() }));
        assert_eq!(auth.uses_of(cap.id()), 2);
    }

    #[test]
    fn renewal_extends_lease_and_supersedes_old_token() {
        let c = clock();
        let mut auth = authority(&c);
        let cap = auth.issue("agent-1", file_scope(), 600_000);
        c.advance(500_000); // long task, lease nearly out
        let renewed = auth.renew(&cap, 600_000, &RenewalContext::default()).unwrap();
        assert_eq!(renewed.holder(), "agent-1");
        assert_eq!(renewed.scope(), cap.scope());
        assert_eq!(renewed.claims.parent, Some(cap.id()));
        // Old token is dead immediately; only the renewal is live.
        assert_eq!(auth.verify(&cap), Err(CapError::Superseded { id: cap.id() }));
        assert!(auth.verify(&renewed).is_ok());
        // Past the original expiry the renewal still works...
        c.advance(200_000);
        assert!(auth.verify(&renewed).is_ok());
        // ...and it can itself be renewed (a chain, not a long lease).
        let again = auth.renew(&renewed, 600_000, &RenewalContext::default()).unwrap();
        assert!(auth.verify(&again).is_ok());
        assert_eq!(auth.verify(&renewed), Err(CapError::Superseded { id: renewed.id() }));
    }

    #[test]
    fn renewal_lease_never_exceeds_original_window() {
        let c = clock();
        let mut auth = authority(&c);
        let cap = auth.issue("agent-1", file_scope(), 60_000);
        assert_eq!(
            auth.renew(&cap, 60_001, &RenewalContext::default()),
            Err(CapError::InvalidLease { requested_ms: 60_001, max_ms: 60_000 })
        );
        assert_eq!(
            auth.renew(&cap, 0, &RenewalContext::default()),
            Err(CapError::InvalidLease { requested_ms: 0, max_ms: 60_000 })
        );
        // A refused renewal leaves the old token live.
        assert!(auth.verify(&cap).is_ok());
    }

    #[test]
    fn expired_revoked_or_denied_tokens_cannot_renew() {
        let c = clock();
        let mut auth = authority(&c);
        // Expired: must re-request from scratch, not renew.
        let cap = auth.issue("agent-1", file_scope(), 60_000);
        c.advance(60_000);
        assert!(matches!(
            auth.renew(&cap, 60_000, &RenewalContext::default()),
            Err(CapError::Expired { .. })
        ));
        // Revoked.
        let cap = auth.issue("agent-1", file_scope(), 600_000);
        auth.revoke(cap.id());
        assert_eq!(
            auth.renew(&cap, 600_000, &RenewalContext::default()),
            Err(CapError::Revoked { id: cap.id() })
        );
        // A deny rule that landed after issuance blocks renewal too:
        // risk is re-evaluated against *current* policy.
        let cap = auth.issue("agent-1", file_scope(), 600_000);
        auth.add_deny(DenyRule::for_tool("file.read", "/docs"));
        assert_eq!(auth.renew(&cap, 600_000, &RenewalContext::default()), Err(CapError::Denied));
    }

    #[test]
    fn renewal_carries_consumed_uses_over() {
        let c = clock();
        let mut auth = authority(&c);
        let cap = auth.issue_with_uses("agent-1", file_scope(), 600_000, 2);
        auth.verify_and_consume(&cap).unwrap();
        let renewed = auth.renew(&cap, 600_000, &RenewalContext::default()).unwrap();
        // One use was already spent; renewal does not reset the budget.
        assert_eq!(auth.uses_of(renewed.id()), 1);
        auth.verify_and_consume(&renewed).unwrap();
        assert_eq!(auth.verify(&renewed), Err(CapError::UsesExhausted { id: renewed.id() }));
        // And an exhausted token cannot renew its way back to life.
        assert_eq!(
            auth.renew(&renewed, 600_000, &RenewalContext::default()),
            Err(CapError::UsesExhausted { id: renewed.id() })
        );
    }

    #[test]
    fn high_risk_renewal_needs_fresh_confirmation() {
        let c = clock();
        let mut auth = authority(&c);
        let pay = Scope::new("bank.transfer", &["acct"], &[Effect::Transfer]);
        let cap = auth.issue("agent-1", pay, 600_000);
        assert_eq!(
            auth.renew(&cap, 600_000, &RenewalContext::default()),
            Err(CapError::RenewalNeedsConfirmation { risk: Risk::Critical })
        );
        // Refusal leaves the old token live until its own expiry.
        assert!(auth.verify(&cap).is_ok());
        let renewed = auth.renew(&cap, 600_000, &RenewalContext::confirmed()).unwrap();
        assert!(auth.verify(&renewed).is_ok());
        // Medium risk (Write) renews without confirmation.
        let w = auth.issue(
            "agent-1",
            Scope::new("cal.write", &["calendar"], &[Effect::Write]),
            600_000,
        );
        assert!(auth.renew(&w, 600_000, &RenewalContext::default()).is_ok());
    }

    #[test]
    fn revoking_original_cascades_to_renewal() {
        let c = clock();
        let mut auth = authority(&c);
        let cap = auth.issue("agent-1", file_scope(), 600_000);
        let renewed = auth.renew(&cap, 600_000, &RenewalContext::default()).unwrap();
        assert!(auth.verify(&renewed).is_ok());
        // One-click revocation of the original grant kills the renewal
        // too — renewal is not an escape from revocation.
        auth.revoke(cap.id());
        assert_eq!(auth.verify(&renewed), Err(CapError::Revoked { id: renewed.id() }));
    }

    #[test]
    fn delegate_renewal_cannot_pass_delegator_expiry() {
        let c = clock();
        let mut auth = authority(&c);
        // Parent grant lives 60s; the delegate is derived for the full
        // 60s. Renewing the delegate must not push it past the bound
        // it was delegated under — otherwise delegated authority could
        // be renewed forever, long after the delegator's grant ended.
        let parent = auth.issue("agent-1", file_scope(), 60_000);
        let child = auth
            .attenuate(&parent, "agent-2", Scope::new("file.read", &["/docs"], &[Effect::Read]), 60_000)
            .unwrap();
        c.advance(50_000);
        assert_eq!(
            auth.renew(&child, 60_000, &RenewalContext::default()),
            Err(CapError::ExpiryExceedsParent)
        );
        // The refused renewal leaves the child live until its own expiry.
        assert!(auth.verify(&child).is_ok());
        // Renewing exactly up to the ceiling is allowed...
        let renewed = auth.renew(&child, 10_000, &RenewalContext::default()).unwrap();
        assert_eq!(renewed.claims.expires_ms, parent.claims.expires_ms);
        // ...but no further: the chain stays under the ceiling.
        c.advance(5_000);
        assert_eq!(
            auth.renew(&renewed, 10_000, &RenewalContext::default()),
            Err(CapError::ExpiryExceedsParent)
        );
        c.advance(5_000); // now == parent expiry == ceiling
        assert!(matches!(auth.verify(&renewed), Err(CapError::Expired { .. })));
    }

    #[test]
    fn delegate_renewal_within_delegator_bound_is_allowed() {
        let c = clock();
        let mut auth = authority(&c);
        // The ceiling is the delegator's expiry, not the delegate's own
        // short lease: a delegate derived for 60s from a 600s grant may
        // renew within the 600s bound (risk is still re-evaluated).
        let parent = auth.issue("agent-1", file_scope(), 600_000);
        let child = auth
            .attenuate(&parent, "agent-2", Scope::new("file.read", &["/docs"], &[Effect::Read]), 60_000)
            .unwrap();
        // A grandchild derived from the short-lived child is bounded by
        // the child's expiry at derivation time, the nearest ancestor
        // bound — not by the root's longer one.
        let grandchild = auth
            .attenuate(&child, "agent-3", Scope::new("file.read", &["/docs"], &[Effect::Read]), 60_000)
            .unwrap();
        c.advance(50_000);
        let renewed = auth.renew(&child, 60_000, &RenewalContext::default()).unwrap();
        assert!(renewed.claims.expires_ms > child.claims.expires_ms);
        assert!(renewed.claims.expires_ms <= parent.claims.expires_ms);
        assert!(auth.verify(&renewed).is_ok());
        assert_eq!(
            auth.renew(&grandchild, 60_000, &RenewalContext::default()),
            Err(CapError::ExpiryExceedsParent)
        );
    }

    #[test]
    fn attenuation_shares_the_use_budget() {
        let c = clock();
        let mut auth = authority(&c);
        // A single-use grant derived into many children is still
        // single-use in total: attenuation narrows, it never multiplies.
        let parent = auth.issue_with_uses("agent-1", file_scope(), 600_000, 1);
        let kids: Vec<Capability> = (0..3)
            .map(|i| {
                auth.attenuate(
                    &parent,
                    &format!("agent-{i}"),
                    Scope::new("file.read", &["/docs"], &[Effect::Read]),
                    60_000,
                )
                .unwrap()
            })
            .collect();
        auth.verify_and_consume(&kids[0]).unwrap();
        for kid in &kids[1..] {
            assert_eq!(
                auth.verify_and_consume(kid),
                Err(CapError::UsesExhausted { id: kid.id() })
            );
        }
        // The parent itself is spent too — the one use is gone.
        assert_eq!(
            auth.verify(&parent),
            Err(CapError::UsesExhausted { id: parent.id() })
        );
        assert_eq!(auth.uses_of(parent.id()), 1);
        assert_eq!(auth.uses_of(kids[1].id()), 1);
    }

    #[test]
    fn parent_and_child_draw_from_one_pool() {
        let c = clock();
        let mut auth = authority(&c);
        let parent = auth.issue_with_uses("agent-1", file_scope(), 600_000, 2);
        let child = auth
            .attenuate(&parent, "agent-2", Scope::new("file.read", &["/docs"], &[Effect::Read]), 60_000)
            .unwrap();
        auth.verify_and_consume(&parent).unwrap();
        auth.verify_and_consume(&child).unwrap();
        // Two uses total across the tree; both tokens are now spent.
        assert!(matches!(auth.verify(&parent), Err(CapError::UsesExhausted { .. })));
        assert!(matches!(auth.verify(&child), Err(CapError::UsesExhausted { .. })));
        // Renewal does not refill the pool, and a separate root grant
        // has its own budget, unaffected by this tree's exhaustion.
        assert!(matches!(
            auth.renew(&parent, 600_000, &RenewalContext::default()),
            Err(CapError::UsesExhausted { .. })
        ));
        let other = auth.issue_with_uses("agent-9", file_scope(), 600_000, 1);
        assert!(auth.verify_and_consume(&other).is_ok());
    }

    #[test]
    fn linear_capability_moves_by_value() {
        let c = clock();
        let mut auth = authority(&c);
        let cap = auth.issue("agent-1", file_scope(), 600_000);
        let linear = LinearCapability::new(cap);
        assert_eq!(linear.capability().holder(), "agent-1");
        let inner = linear.into_capability(); // consumes `linear`
        assert_eq!(inner.holder(), "agent-1");
        // A second `into_capability` call would not compile — that is the
        // point of the type; the runtime half of the guarantee is the
        // authority's use counter, tested above.
    }
}
