# Unit44.1 независимый RED до нового unit-code

G1 План и независимость.
CHECK: source/test manifests и ручное сравнение с294b106fb.
EXPECT: old11byteexact,publicmethods,нетimportновогоUNIT/runtimeданных.
EVIDENCE: frozen11 cmp11 exit0 before RED; shasum -c FROZEN11.sha256
after RED exit0, 11 OK. Plan and oracles registered before unit-code.

G2 RED level rank.
CHECK: pytest test_trend_cel44_unit_behavior.py::test_rank_rejects_known_mixed_unit_levels
EXPECT: старый public scores44 ошибочно finiteIRAO, assertionRED.
EVIDENCE: session3141, expected RED: finite IRAO score0.75,
AssertionError 'cross-unit levels admitted into rank'. Log receipt below.

G3 RED phase latch.
CHECK: pytest test_trend_cel44_unit_behavior.py::test_phase_rejects_mixed_F_before_price_comparison
EXPECT: старый phase_result держитpost-unitфазу, assertionRED.
EVIDENCE: session3141, expected RED: q=[True,True,True],
expected [True,False,False], semantic AssertionError.

G4 RED held cash.
CHECK: pytest test_trend_cel44_unit_behavior.py::test_positions_refuse_unpriceable_effective_cash_leg
EXPECT: старыйpositions25неотказываетприудержанномgap,behaviorRED.
EVIDENCE: session3141, held pre-gap precondition passed;
positions25 DID NOT RAISE ValueError. Expected behavior RED.

G5 RED hypothetical attribution.
CHECK: pytest test_trend_cel44_unit_behavior.py::test_removed_finance_is_unknown_before_unsafe_M_call
EXPECT: старыйdiagnosticsпередаётunsafehypotheticalвM,assertionRED.
EVIDENCE: session3141, spy AssertionError: unsafe removed attribution
passed to M.bar_series. No invalid hypothetical money computed by spy.

G6 Передача результатов и immutable sources.
CHECK: полныйузкийREDлог/exit/sourceSHAдо-после,авторуточныепричины.
EXPECT: никакойImportError/fixturefailureзасчитыватьнельзя;newunitcode
толькоавторпослеRED, GREENтолькопоследующегоrootGO.
EVIDENCE: narrow pytest exit1, 4 expected semantic failures in1.76s;
RED_RESULT.md records SHA and exact reasons, sent to author/root.
Read-only rg acceptance of all4 expected reasons + summary exit0.
No ImportError/fixture error. No GREEN runtime after this receipt.

G7 Дополнительные известные ответы и мутанты unit-контракта.
CHECK: новый полный synthetic unit-набор после source freeze/root GO.
EXPECT: две маски, masked WPA, смешанные корректные outcomes, старый
min20, p/pp/cm/xc, phase q=b&mask, ledger и UNKNOWN attribution верны.
EVIDENCE: source04eb7e84, root GO:48passed2.37s =8NaT/clock+7collision+
33public/unit. Все expected semantic RED4 теперь GREEN, own knownanswers
и mutants без ослабления. Protocol-only posthash guards4passed1.48s,
real guards, fake producer. См NAT_FINAL_GREEN.md; source12 exact before/after.

G8 GREEN и родительская перепроверка.
CHECK: те же4 поведенческих nodeids на новом source + полный unit-набор,
после отдельного root GO, затем собственный повтор parent.
EXPECT: terminal exit0 без skips/deselected; original fullcopy deferred
до actual44 integration, реальный рынок44 всё ещё запрещён.
EVIDENCE: independent GREEN получен:48+4 protocol guards; original121passed
1deselected20.10s. Единственный deferredfullcopy не подменён/не удалён,
canonical integration G6 OPEN. Родительская перепроверка pending.
Это не научный допуск44 и не полный canonicalpytest.
