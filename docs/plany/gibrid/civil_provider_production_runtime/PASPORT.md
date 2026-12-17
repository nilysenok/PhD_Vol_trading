# Concrete dated-bar production router: pure code preparation

Scope DATED_DAILYBAR_REPLAY_V1: canonical versioned daily bar is assumed
available at logical end-of-bar-date, strictly BEFORE00 next day Moscow.
This is a conditional dailybar backtest convention, NOT historical machine
receipt, first-publication or no-revision evidence. No actual final/raw/
forecast/Y file reader exists here; parent final preflight remains unchanged.

New functional classes: Packet/Manifest/Queue, typed Barrier, Provider,
Sessions, Teachers and adapter.replay. Source RV+jump binds to immutable
row-body SHA, immutable snapshot/version/policy and admitted row manifest.
Complete personal session manifest is separate from the feature API. The
actual source-purpose signature and final source/read admission are pending.

The sealed date-only run_backbone cannot distinguish past(cut00) from
past(origin09). New event adapter therefore reuses its sealed schedule,
FrozenLJ, TeacherBank, receipt validation, issue ledger and materializer:
CLOSE00 receives strict prefix and closes previous quarter; FIT00 fits only
at the fixed schedule cut; ISSUE09 advances raw state then issues. Even
identical prefixes have different typed barrier/audit entries. Annual JanY,
warm-quarter teacher fits, mature validation and same-quarter/pending
permanent discard remain the original schedule. No new learner/identity
production rule is introduced. Default factory is the real sealed FrozenLJ;
only pure tests inject an explicitly artificial model to exercise routing.

Provider delegates immutable raw validation to sealed CivilProvider._accept
inside an atomic batch with a stricter selected barrier gate; open_day still
provides the original51 civil requests. Sealed modules are not edited. A
late insertion/revision, unknown manifest row, mixed policy/snapshot, naive
clock, unsealed prior request, incomplete dated prefix or reopened quarter
is STOP. Zero-valued origin is PRESENT; unknown is never ABSENT_FINAL.

Sessions prove the h-th following personal session, not mean/sum RV. Only
known origin/target bars strictly before CLOSE00 create receipt slots.
Native readiness/positive-target/IRAO masks and weights remain TeacherBank;
positive-origin teacher19 keys are compared to sealed generic materializer.
Own XP/O/T0/R issued denominators stay frozen; genericY/LJ audit does not
replace the nativeY/T0 response. Targets are never passed to feature/model
issue API. Additional civil requests add no native teachers or sample counts.

OBSERVED_RECEIPT_CLOCK_V1 is a separate pure clock-mechanics fixture: a
02:00 prior-day arrival is excluded at FIT00 and included at ISSUE09. Such
arrival is impossible under the declared DATED logical before00 contract.
Neither policy object alone grants actual production/source admission.

CHECK: python3 -W error -m docs.plany.gibrid.civil_provider_production_runtime.pure
Synthetic only: actual final/raw/forecast/Y reads0, no network. Separate
independent review/source-purpose signing and root final grant remain ahead.

DATED source scope additionally requires declared session coverage from the
source-specific required prior start (mandatory constructor argument) through barrier.day−1. A stale
calendar cannot silently turn unknown later days into absence. The caller must
bind required scope to an independently qualified source passport; a helper
date filter alone proves no completeness. Current-day
session presence is not consulted when constructing civil queries.
