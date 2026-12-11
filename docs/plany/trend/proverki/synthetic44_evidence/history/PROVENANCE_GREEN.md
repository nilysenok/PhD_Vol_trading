# Provenance-only fix: повтор синтетики

Source FILESccacc23ec6fd9d4a7046b628993c75becde6dafa6891e6fc428e7bb490fb5f5a,
patch edba962b8e6388d4d932583db79cc484f4da3117a74b47bfef07b0d09e62db49.
Root отдельный GREEN GO после измеренного RED7. Один CPU последовательно,
реальных данных/моделей44:0. Source12 до/после12exact, снимки
source12_provenance_before.json/source12_provenance_after.json.

Команды — UNIT44_SOURCE=/tmp/trend44_impl/scripts/trend python3 -m pytest:
- test_trend_cel44_manifest_collision.py:7passed1.71s,pytest exit0,
  --basetemp=/tmp/test44_manifest_green_tmp,
  log manifest_collision_green.log.
- test_trend_cel44_unit_behavior.py + test_trend_cel44_unit_contract.py +
  test_trend_cel44_unit_ledger.py:33passed1.83s,pytest exit0,
  --basetemp=/tmp/test44_provenance_green_contract_tmp,
  log provenance_green_contract.log. Это прежние4public+29UNIT.
- TREND44_SOURCE=/tmp/trend44_impl/scripts/trend python3 -m pytest
  /tmp/trend44_tests/test_trend_cel44_*.py -q
  -k 'not test_fullcopy_open_svod_itog_and_check_without_ROOTwrites'
  --basetemp=/tmp/trend44_provenance_original_tmp:
  121passed1deselected19.46s,pytest exit0,
  log provenance_green_original_without_deferred.log.

Единственная новая разрешённая fixture adaptation: run-ledger STOP использует
existing development_ledger44 от synthetic_market, knownrate, synthetic svod.
Старый произвольный manifest direct-event тест сохраняет; financial STOP /
started-before-model / blocked / remaining-unexecuted assertions не менялись.

Это не fullcopy/canonical integration: G6 остаётся OPEN. Кроме того peer
нашёл отдельный statically suspected serialization conflict accepted announce
NaT в старом dividend contract. Текущие tests не покрывают этот metadata-case.
Поэтому эти GREEN не являются допуском реальных моделей44; до решения root
и отдельного целевого RED source остаётся frozen. Результаты RED7 сохранены.
