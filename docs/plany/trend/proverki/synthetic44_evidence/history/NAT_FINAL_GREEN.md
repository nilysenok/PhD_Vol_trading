# NaT/provenance final synthetic GREEN

Source FILES04eb7e84727679f8c8ec189899f929d7db7c4474b0b8068c963d406933071ade,
patch8fc1af6b2f2fda0af488e2b732ff58a46383707b94a01993b10afb6cadbbd3be.
Root отдельный GO после targetedRED acceptedNaT2. Реальных данных/моделей44:0.
Один CPU, три процесса строго последовательно. ROOT/production не менялись.
12SHA exact до/после; source12_nat_before.json/source12_nat_after.json.

1. UNIT44_SOURCE=/tmp/trend44_impl/scripts/trend python3 -m pytest
   /tmp/test44/test_trend_cel44_metadata_nat.py
   /tmp/test44/test_trend_cel44_manifest_collision.py
   /tmp/test44/test_trend_cel44_unit_behavior.py
   /tmp/test44/test_trend_cel44_unit_contract.py
   /tmp/test44/test_trend_cel44_unit_ledger.py -q
   --basetemp=/tmp/test44_nat_green_unit_tmp
   pytest exit0:48passed2.37s. Это8NaT/clocks+7collision+33public/unit.
   Full log nat_green_unit.log.

2. TREND44_SOURCE=/tmp/trend44_impl/scripts/trend python3 -m pytest
   /tmp/trend44_tests/test_trend_cel44_*.py -q
   -k 'not test_fullcopy_open_svod_itog_and_check_without_ROOTwrites'
   --basetemp=/tmp/trend44_nat_original_tmp
   pytest exit0:121passed1deselected20.10s.
   Full log nat_green_original_without_deferred.log.

3. UNIT44_SOURCE=/tmp/trend44_impl/scripts/trend python3 -m pytest
   /tmp/test44/test_trend_cel44_mutation_guard.py -q
   --basetemp=/tmp/test44_mutation_guard_tmp
   pytest exit0:4passed1.48s. Full log mutation_guard.log.

Plan MUTATION_GUARD_PLAN.md записан ДО тестового кода/исполнения.
Не monkeypatch guards: direct actualstate mismatch; before-reference;
before-fullpoint после reference mutation; after fake financial producer
до completed. Первые два run отказа дают0started; последний даёт ровно
одинstarted,0completed,0returned product, ни следующей точки. Metadata fault
не выдумывается как unit денежный fault. Это protocol-only, не финансовый barsim.

Accepted optional announceNaT теперь serializable/deterministic/distinct;
NaT/future required bar/rate/cal clocks по-прежнему отвергаются.
ИсходныеRED/failedfixture логи и snapshots сохранены отдельно, не ретконим.
Все targeted expectations прежние после разрешённых адаптаций API/фикстур.
Единственный original fullcopy deferred до настоящих devrows44; G6 OPEN.
Parent повтор, научный pre-count/frozenrunner и реальные44 модели не разрешены
этими результатами. Не заявлять canonical/fullbranch GREEN или победу.
