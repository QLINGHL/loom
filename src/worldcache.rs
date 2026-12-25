//! The reality cache (doc ch. 11): cache coherence for the *outside world*.
//! Agents constantly need world state (is the calendar slot free? has this
//! mail been read?), but the world changes underneath them. The cache
//! borrows MESI's structure with adapted semantics:
//!
//! * **E** — exclusive-fresh: just fetched, no concurrent writer known.
//! * **M** — modified: we changed it locally, server ack outstanding
//!   (reads still see our write: read-your-writes).
//! * **S** — shared: was correct, but another holder may have changed it;
//!   readable, but high-risk operations must revalidate first.
//! * **I** — invalid: known stale; must refetch before any read.
//!
//! The consistency level is declared by the *tool's manifest*, never chosen
//! by the caller: payments are Strong (caching forbidden), calendar is
//! Causal, weather is Eventual-with-TTL, sensors are BestEffort. When an
//! external change hits an M entry, that is a *conflict*: the cache never
//! auto-merges reality — it records the conflict and the caller escalates
//! to a human `yield`.
//!
//! Hardening invariants (ch. 11, 2026-12-25): a Strong read retains
//! nothing — not via `read`, not via `revalidate` — and evicts any weaker
//! entry for the key, so a balance fetched under Strong can never be
//! served later under a weaker level; a pending conflict is sticky —
//! further external changes only refresh its remote side, and neither a
//! refetch, a `store`, nor a new local write may clobber it before the
//! human resolves it; a pending local write (M) outranks TTL expiry; an
//! entry timestamped in the future (clock moved backwards) is never
//! served as fresh.

use crate::typesys::Consistency;
use crate::Value;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheState {
    E,
    M,
    S,
    I,
}

#[derive(Debug, Clone)]
pub struct CacheEntry {
    pub value: Value,
    pub state: CacheState,
    pub version: u64,
    pub fetched_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadSource {
    Cache,
    Refetch,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReadOutcome {
    pub value: Value,
    pub source: ReadSource,
    pub state: CacheState,
    /// True when served from S: fine for display, not for high-risk action
    /// without a revalidation.
    pub stale_risk: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ChangeOutcome {
    /// Entry invalidated (was E/S/I); next read refetches.
    Invalidated,
    /// We hold an unacknowledged local write and the world moved too:
    /// a human must decide. Both versions are preserved in the outcome.
    Conflict { local: Value, remote: Value },
    /// Nobody had it cached; nothing to do.
    Uncached,
}

pub struct WorldCache {
    entries: HashMap<String, CacheEntry>,
    conflicts: Vec<(String, Value, Value)>,
}

impl WorldCache {
    pub fn new() -> Self {
        WorldCache { entries: HashMap::new(), conflicts: Vec::new() }
    }

    pub fn state_of(&self, key: &str) -> Option<CacheState> {
        self.entries.get(key).map(|e| e.state)
    }

    pub fn version_of(&self, key: &str) -> Option<u64> {
        self.entries.get(key).map(|e| e.version)
    }

    /// The sync-conflict record awaiting a human decision (doc ch. 11:
    /// conflicts trigger `yield`, never auto-merge).
    pub fn conflicts(&self) -> &[(String, Value, Value)] {
        &self.conflicts
    }

    fn has_conflict(&self, key: &str) -> bool {
        self.conflicts.iter().any(|(k, _, _)| k == key)
    }

    fn next_version(&self, key: &str) -> u64 {
        self.entries.get(key).map(|e| e.version.saturating_add(1)).unwrap_or(1)
    }

    /// Fetch from the world. `retain` is false for Strong reads: the
    /// value is returned but never cached, and any weaker entry for the
    /// key is evicted so it cannot be served stale later — unless that
    /// entry is a pending local write or a pending conflict, which a
    /// read must never destroy. A refetch likewise never stores over a
    /// pending conflict: the fresh value is returned for display, but
    /// the conflict record stays until the human resolves it.
    fn refetch(
        &mut self,
        key: &str,
        now_ms: u64,
        fetcher: &mut dyn FnMut(&str) -> Value,
        retain: bool,
    ) -> ReadOutcome {
        let value = fetcher(key);
        if retain && !self.has_conflict(key) {
            let version = self.next_version(key);
            self.entries.insert(
                key.to_string(),
                CacheEntry {
                    value: value.clone(),
                    state: CacheState::E,
                    version,
                    fetched_ms: now_ms,
                },
            );
        } else if !retain
            && !self.has_conflict(key)
            && !matches!(self.entries.get(key), Some(e) if e.state == CacheState::M)
        {
            self.entries.remove(key);
        }
        ReadOutcome { value, source: ReadSource::Refetch, state: CacheState::E, stale_risk: false }
    }

    fn hit(&self, entry: &CacheEntry) -> ReadOutcome {
        ReadOutcome {
            value: entry.value.clone(),
            source: ReadSource::Cache,
            state: entry.state,
            stale_risk: entry.state == CacheState::S,
        }
    }

    /// Peek without fetching: `Some(outcome)` when the entry may serve a
    /// read at `consistency` right now, `None` when the caller must
    /// re-read the world. Pure: never fetches, never mutates. The
    /// kernel calls this with the level from the tool's own manifest,
    /// so no caller can weaken it (doc ch. 11: the level is declared
    /// by the tool, never chosen by the caller).
    pub fn cached(
        &self,
        key: &str,
        consistency: Consistency,
        now_ms: u64,
    ) -> Option<ReadOutcome> {
        let entry = self.entries.get(key)?;
        match consistency {
            // Caching is forbidden: never serve, even when an entry exists
            // (a previous read of the same key under another level may
            // have stored one).
            Consistency::Strong => None,
            Consistency::BestEffort => {
                if entry.state == CacheState::I { None } else { Some(self.hit(entry)) }
            }
            Consistency::Eventual { ttl_ms } => {
                // M is our own unacknowledged write: read-your-writes
                // outranks TTL expiry. Otherwise the entry must be
                // inside its TTL, and a future `fetched_ms` (clock moved
                // backwards) is never fresh.
                if entry.state == CacheState::M
                    || (entry.state != CacheState::I
                        && now_ms >= entry.fetched_ms
                        && now_ms - entry.fetched_ms < ttl_ms)
                {
                    Some(self.hit(entry))
                } else {
                    None
                }
            }
            Consistency::Causal => {
                if entry.state != CacheState::I { Some(self.hit(entry)) } else { None }
            }
        }
    }

    /// Store a freshly fetched value as E. A no-op for Strong (payments
    /// and balances are never cached, even by accident) and for entries
    /// in M: a pending local write must not be clobbered by a fetch —
    /// read-your-writes outranks the fetched value until the server
    /// acks or a human resolves the conflict.
    pub fn store(
        &mut self,
        key: &str,
        value: Value,
        consistency: Consistency,
        now_ms: u64,
    ) {
        if matches!(consistency, Consistency::Strong) {
            return;
        }
        if self.has_conflict(key) {
            return;
        }
        if let Some(e) = self.entries.get(key) {
            if e.state == CacheState::M {
                return;
            }
        }
        let version = self.next_version(key);
        self.entries.insert(
            key.to_string(),
            CacheEntry { value, state: CacheState::E, version, fetched_ms: now_ms },
        );
    }

    /// Read `key` under the tool-declared consistency level. `fetcher`
    /// performs the authoritative re-read when the level demands one.
    pub fn read(
        &mut self,
        key: &str,
        consistency: Consistency,
        now_ms: u64,
        fetcher: &mut dyn FnMut(&str) -> Value,
    ) -> ReadOutcome {
        // A pending local write is served under every non-Strong level,
        // TTL or not: refetching over it would silently drop our write.
        if !matches!(consistency, Consistency::Strong) {
            if let Some(e) = self.entries.get(key) {
                if e.state == CacheState::M {
                    return self.hit(e);
                }
            }
        }
        match consistency {
            // Payments & balances: caching is forbidden, always re-read,
            // and retain nothing.
            Consistency::Strong => self.refetch(key, now_ms, fetcher, false),
            Consistency::BestEffort => match self.entries.get(key) {
                Some(e) if e.state != CacheState::I => self.hit(e),
                _ => self.refetch(key, now_ms, fetcher, true),
            },
            Consistency::Eventual { ttl_ms } => match self.entries.get(key) {
                Some(e)
                    if e.state != CacheState::I
                        && now_ms >= e.fetched_ms
                        && now_ms - e.fetched_ms < ttl_ms =>
                {
                    self.hit(e)
                }
                _ => self.refetch(key, now_ms, fetcher, true),
            },
            Consistency::Causal => match self.entries.get(key) {
                // M and E are safe; S is readable but flagged; I refetches.
                Some(e) if e.state != CacheState::I => self.hit(e),
                _ => self.refetch(key, now_ms, fetcher, true),
            },
        }
    }

    /// Forced revalidation — the fallback for high-risk operations, applied
    /// even when the entry looks fresh (doc ch. 11).
    pub fn revalidate(
        &mut self,
        key: &str,
        consistency: Consistency,
        now_ms: u64,
        fetcher: &mut dyn FnMut(&str) -> Value,
    ) -> ReadOutcome {
        // The level still binds: revalidating a Strong key must not
        // sneak its value into the cache through the back door.
        let retain = !matches!(consistency, Consistency::Strong);
        self.refetch(key, now_ms, fetcher, retain)
    }

    /// Record a local write: state M until the server acks. Reads under
    /// Causal consistency see this value (read-your-writes).
    /// Returns false (changing nothing) while a conflict for the key is
    /// pending: a new local write must not paper over a divergence the
    /// human has not resolved yet, nor spawn a second conflict record.
    pub fn write_local(&mut self, key: &str, value: Value, now_ms: u64) -> bool {
        if self.has_conflict(key) {
            return false;
        }
        let version = self.next_version(key);
        self.entries.insert(
            key.to_string(),
            CacheEntry { value, state: CacheState::M, version, fetched_ms: now_ms },
        );
        true
    }

    /// Server acknowledged our write: M → E.
    pub fn ack(&mut self, key: &str) {
        if let Some(e) = self.entries.get_mut(key) {
            if e.state == CacheState::M {
                e.state = CacheState::E;
            }
        }
    }

    /// Another holder started reading this key: E → S.
    pub fn mark_shared(&mut self, key: &str) {
        if let Some(e) = self.entries.get_mut(key) {
            if e.state == CacheState::E {
                e.state = CacheState::S;
            }
        }
    }

    /// The world changed underneath us (push invalidation — the best of the
    /// three invalidation sources in doc ch. 11).
    pub fn external_change(&mut self, key: &str, remote: Value) -> ChangeOutcome {
        // A conflict is already pending: the world moved again, so only
        // the record's remote side is refreshed. Downgrading this to a
        // plain invalidation would lose the newest remote value and let
        // the human resolve against a stale one.
        if let Some((_, local, recorded_remote)) =
            self.conflicts.iter_mut().find(|(k, _, _)| k == key)
        {
            *recorded_remote = remote.clone();
            let local = local.clone();
            if let Some(e) = self.entries.get_mut(key) {
                e.state = CacheState::I;
            }
            return ChangeOutcome::Conflict { local, remote };
        }
        match self.entries.get(key) {
            None => ChangeOutcome::Uncached,
            Some(e) => match e.state {
                CacheState::M => {
                    let local = e.value.clone();
                    self.entries.get_mut(key).expect("present").state = CacheState::I;
                    self.conflicts.push((key.to_string(), local.clone(), remote.clone()));
                    ChangeOutcome::Conflict { local, remote }
                }
                _ => {
                    self.entries.get_mut(key).expect("present").state = CacheState::I;
                    ChangeOutcome::Invalidated
                }
            },
        }
    }

    /// Resolve a recorded conflict with the human's decision (from a
    /// `yield`): keep the local write (state M, still to be pushed) or take
    /// the remote version (state E).
    pub fn resolve_conflict(&mut self, key: &str, keep_local: bool, now_ms: u64) -> bool {
        if let Some(pos) = self.conflicts.iter().position(|(k, _, _)| k == key) {
            let (_, local, remote) = self.conflicts.remove(pos);
            let (value, state) =
                if keep_local { (local, CacheState::M) } else { (remote, CacheState::E) };
            let version = self.next_version(key);
            self.entries.insert(
                key.to_string(),
                CacheEntry { value, state, version, fetched_ms: now_ms },
            );
            true
        } else {
            false
        }
    }
}

impl Default for WorldCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fetcher_with(v: &str) -> impl FnMut(&str) -> Value {
        let v = v.to_string();
        move |_k: &str| Value::text(v.clone())
    }

    #[test]
    fn strong_consistency_never_serves_cache() {
        let mut cache = WorldCache::new();
        let mut calls = 0u32;
        let mut fetch = |_k: &str| {
            calls += 1;
            Value::int(calls as i64)
        };
        let r1 = cache.read("balance", Consistency::Strong, 0, &mut fetch);
        let r2 = cache.read("balance", Consistency::Strong, 1, &mut fetch);
        assert_eq!(r1.source, ReadSource::Refetch);
        assert_eq!(r2.source, ReadSource::Refetch);
        assert_eq!(r2.value, Value::int(2), "every strong read re-reads the world");
    }

    #[test]
    fn eventual_consistency_serves_within_ttl_then_refetches() {
        let mut cache = WorldCache::new();
        let level = Consistency::Eventual { ttl_ms: 600_000 }; // weather: 10 min
        let r1 = cache.read("weather", level, 0, &mut fetcher_with("sunny"));
        assert_eq!(r1.source, ReadSource::Refetch);
        let r2 = cache.read("weather", level, 599_999, &mut fetcher_with("rainy"));
        assert_eq!(r2.source, ReadSource::Cache);
        assert_eq!(r2.value, Value::text("sunny"));
        let r3 = cache.read("weather", level, 600_000, &mut fetcher_with("rainy"));
        assert_eq!(r3.source, ReadSource::Refetch);
        assert_eq!(r3.value, Value::text("rainy"));
    }

    #[test]
    fn causal_read_your_writes() {
        let mut cache = WorldCache::new();
        cache.read("cal:event", Consistency::Causal, 0, &mut fetcher_with("free"));
        cache.write_local("cal:event", Value::text("booked-by-me"), 10);
        assert_eq!(cache.state_of("cal:event"), Some(CacheState::M));
        // Even though the "server" would still say "free", our own write wins.
        let r = cache.read("cal:event", Consistency::Causal, 20, &mut fetcher_with("free"));
        assert_eq!(r.source, ReadSource::Cache);
        assert_eq!(r.value, Value::text("booked-by-me"));
    }

    #[test]
    fn ack_moves_modified_to_exclusive() {
        let mut cache = WorldCache::new();
        cache.write_local("k", Value::int(1), 0);
        assert_eq!(cache.state_of("k"), Some(CacheState::M));
        cache.ack("k");
        assert_eq!(cache.state_of("k"), Some(CacheState::E));
    }

    #[test]
    fn external_change_invalidates_fresh_entry() {
        let mut cache = WorldCache::new();
        cache.read("k", Consistency::Causal, 0, &mut fetcher_with("v1"));
        assert_eq!(cache.state_of("k"), Some(CacheState::E));
        let outcome = cache.external_change("k", Value::text("v2"));
        assert_eq!(outcome, ChangeOutcome::Invalidated);
        assert_eq!(cache.state_of("k"), Some(CacheState::I));
        let r = cache.read("k", Consistency::Causal, 5, &mut fetcher_with("v2"));
        assert_eq!(r.source, ReadSource::Refetch);
    }

    #[test]
    fn external_change_during_local_write_is_a_conflict_not_a_merge() {
        let mut cache = WorldCache::new();
        cache.read("meeting", Consistency::Causal, 0, &mut fetcher_with("10:00"));
        cache.write_local("meeting", Value::text("11:00 (mine)"), 10);
        let outcome = cache.external_change("meeting", Value::text("12:00 (theirs)"));
        assert_eq!(
            outcome,
            ChangeOutcome::Conflict {
                local: Value::text("11:00 (mine)"),
                remote: Value::text("12:00 (theirs)"),
            }
        );
        assert_eq!(cache.conflicts().len(), 1);
        // Human picks theirs at the yield.
        assert!(cache.resolve_conflict("meeting", false, 20));
        assert_eq!(cache.state_of("meeting"), Some(CacheState::E));
        let r = cache.read("meeting", Consistency::Causal, 30, &mut fetcher_with("x"));
        assert_eq!(r.value, Value::text("12:00 (theirs)"));
        assert!(cache.conflicts().is_empty());
    }

    #[test]
    fn shared_entries_are_flagged_stale_risk_and_revalidate() {
        let mut cache = WorldCache::new();
        cache.read("doc", Consistency::Causal, 0, &mut fetcher_with("rev1"));
        cache.mark_shared("doc");
        assert_eq!(cache.state_of("doc"), Some(CacheState::S));
        let r = cache.read("doc", Consistency::Causal, 5, &mut fetcher_with("rev2"));
        assert_eq!(r.source, ReadSource::Cache);
        assert!(r.stale_risk);
        let r2 = cache.revalidate("doc", Consistency::Causal, 6, &mut fetcher_with("rev2"));
        assert_eq!(r2.state, CacheState::E);
        assert_eq!(r2.value, Value::text("rev2"));
    }

    #[test]
    fn best_effort_serves_anything_cached() {
        let mut cache = WorldCache::new();
        cache.read("battery", Consistency::BestEffort, 0, &mut fetcher_with("82%"));
        cache.mark_shared("battery");
        let r = cache.read("battery", Consistency::BestEffort, 999_999, &mut fetcher_with("81%"));
        assert_eq!(r.source, ReadSource::Cache);
    }

    #[test]
    fn store_is_a_noop_for_strong_even_when_an_entry_exists() {
        let mut cache = WorldCache::new();
        // An Eventual read of the same key stored a value first.
        cache.store("balance", Value::int(100), Consistency::Eventual { ttl_ms: 600_000 }, 0);
        assert_eq!(cache.state_of("balance"), Some(CacheState::E));
        // A Strong store must not touch it, and a Strong peek never hits.
        cache.store("balance", Value::int(999), Consistency::Strong, 1);
        assert_eq!(cache.cached("balance", Consistency::Strong, 2), None);
        let r = cache.read("balance", Consistency::Strong, 2, &mut fetcher_with("fresh"));
        assert_eq!(r.value, Value::text("fresh"));
        // The Strong read also evicted the weaker entry: nothing about
        // this key may be served from cache afterwards.
        assert_eq!(cache.state_of("balance"), None);
        assert_eq!(cache.cached("balance", Consistency::Eventual { ttl_ms: 600_000 }, 3), None);
    }

    #[test]
    fn cached_serves_eventual_within_ttl_and_misses_after() {
        let mut cache = WorldCache::new();
        let level = Consistency::Eventual { ttl_ms: 600_000 };
        cache.store("weather", Value::text("sunny"), level, 0);
        let hit = cache.cached("weather", level, 599_999).expect("within TTL");
        assert_eq!(hit.source, ReadSource::Cache);
        assert_eq!(hit.value, Value::text("sunny"));
        assert_eq!(cache.cached("weather", level, 600_000), None, "TTL expired");
    }

    #[test]
    fn cached_never_serves_invalid() {
        let mut cache = WorldCache::new();
        cache.store("k", Value::text("v1"), Consistency::Causal, 0);
        assert!(cache.cached("k", Consistency::Causal, 1).is_some());
        cache.external_change("k", Value::text("v2"));
        assert_eq!(cache.state_of("k"), Some(CacheState::I));
        assert_eq!(cache.cached("k", Consistency::Causal, 2), None);
    }

    #[test]
    fn store_never_clobbers_a_pending_local_write() {
        let mut cache = WorldCache::new();
        cache.write_local("k", Value::text("mine"), 0);
        assert_eq!(cache.state_of("k"), Some(CacheState::M));
        cache.store("k", Value::text("fetched"), Consistency::Causal, 1);
        assert_eq!(cache.state_of("k"), Some(CacheState::M));
        let hit = cache.cached("k", Consistency::Causal, 2).expect("M serves reads");
        assert_eq!(hit.value, Value::text("mine"), "read-your-writes survives the fetch");
    }

    #[test]
    fn versions_increase_on_refetch_and_write() {
        let mut cache = WorldCache::new();
        cache.read("k", Consistency::Causal, 0, &mut fetcher_with("a"));
        assert_eq!(cache.version_of("k"), Some(1));
        cache.external_change("k", Value::text("a2"));
        cache.read("k", Consistency::Causal, 1, &mut fetcher_with("a2"));
        assert_eq!(cache.version_of("k"), Some(2));
        cache.write_local("k", Value::text("b"), 2);
        assert_eq!(cache.version_of("k"), Some(3));
    }

    #[test]
    fn strong_read_and_revalidate_retain_nothing() {
        let mut cache = WorldCache::new();
        let r = cache.read("balance", Consistency::Strong, 0, &mut fetcher_with("100"));
        assert_eq!(r.value, Value::text("100"));
        assert_eq!(cache.state_of("balance"), None, "Strong value must not linger");
        assert_eq!(cache.version_of("balance"), None);
        let r2 = cache.revalidate("balance", Consistency::Strong, 1, &mut fetcher_with("101"));
        assert_eq!(r2.value, Value::text("101"));
        assert_eq!(cache.state_of("balance"), None, "revalidate is not a back door");
        // A pending local write is not destroyed by a Strong read either.
        cache.write_local("cal", Value::text("mine"), 2);
        cache.read("cal", Consistency::Strong, 3, &mut fetcher_with("theirs"));
        assert_eq!(cache.state_of("cal"), Some(CacheState::M));
    }

    #[test]
    fn future_timestamped_entry_is_never_fresh() {
        let mut cache = WorldCache::new();
        let level = Consistency::Eventual { ttl_ms: 600_000 };
        cache.store("weather", Value::text("sunny"), level, 1_000_000);
        // Clock moved backwards: age would saturate to 0 and serve
        // "fresh" until real time catches up plus a full TTL.
        assert_eq!(cache.cached("weather", level, 500), None);
        let r = cache.read("weather", level, 500, &mut fetcher_with("rainy"));
        assert_eq!(r.source, ReadSource::Refetch);
        assert_eq!(r.value, Value::text("rainy"));
    }

    #[test]
    fn pending_write_outranks_eventual_ttl() {
        let mut cache = WorldCache::new();
        let level = Consistency::Eventual { ttl_ms: 1_000 };
        cache.write_local("cal", Value::text("mine"), 0);
        let hit = cache.cached("cal", level, 999_999).expect("M serves past TTL");
        assert_eq!(hit.value, Value::text("mine"));
        let r = cache.read("cal", level, 999_999, &mut fetcher_with("theirs"));
        assert_eq!(r.source, ReadSource::Cache);
        assert_eq!(r.value, Value::text("mine"), "refetch must not drop the pending write");
        assert_eq!(cache.state_of("cal"), Some(CacheState::M));
    }

    #[test]
    fn pending_conflict_is_sticky_until_resolved() {
        let mut cache = WorldCache::new();
        cache.read("meeting", Consistency::Causal, 0, &mut fetcher_with("10:00"));
        assert!(cache.write_local("meeting", Value::text("11:00 (mine)"), 10));
        cache.external_change("meeting", Value::text("12:00 (theirs)"));
        // The world moves again before the human decides: the record's
        // remote side refreshes, still exactly one conflict.
        let outcome = cache.external_change("meeting", Value::text("13:00 (theirs)"));
        assert_eq!(
            outcome,
            ChangeOutcome::Conflict {
                local: Value::text("11:00 (mine)"),
                remote: Value::text("13:00 (theirs)"),
            }
        );
        assert_eq!(cache.conflicts().len(), 1);
        // Neither a refetch, a store, nor a new local write may clobber it.
        let r = cache.read("meeting", Consistency::Causal, 20, &mut fetcher_with("13:00 (theirs)"));
        assert_eq!(r.source, ReadSource::Refetch);
        assert_eq!(cache.state_of("meeting"), Some(CacheState::I));
        cache.store("meeting", Value::text("sneaky"), Consistency::Causal, 21);
        assert_eq!(cache.state_of("meeting"), Some(CacheState::I));
        assert!(!cache.write_local("meeting", Value::text("14:00 (mine)"), 22));
        assert_eq!(cache.conflicts().len(), 1);
        // Resolving takes the newest remote, not the stale first one.
        assert!(cache.resolve_conflict("meeting", false, 30));
        let r2 = cache.read("meeting", Consistency::Causal, 31, &mut fetcher_with("x"));
        assert_eq!(r2.value, Value::text("13:00 (theirs)"));
        // And local writes are allowed again afterwards.
        assert!(cache.write_local("meeting", Value::text("15:00 (mine)"), 32));
    }
}
