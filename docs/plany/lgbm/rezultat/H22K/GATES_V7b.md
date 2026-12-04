# GATES — В7b-H22K (строгий набор Д8 в слое K1), kodir, 04.12.2026

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`, `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`.

## G1 — тест, падающий на прежнем коде (синтетика `godna` = 0, `godna_korr` = 1) и тест на реальном dev: 95 строк гэпа
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h22k_layer.py -q -k "d8_ or real_dev"
EXPECT: до правки — 2 failed (111 ≠ 95; событие net_istochnika проходит); после — passed
EVIDENCE: до правки 2 failed (`assert 111 == 95`, KeyError счётчика); после правки и `--dev` — оба passed в полном прогоне (63 passed)

## G2 — правило `godna` = 1 в events.py одинаково для dev и full, счётчик причины «второй источник не подтверждён»
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h22k_layer.py tests/test_gl3v_lgbm_h22k_gate.py -q (счётчики в `events_dropped` — end-to-end тест gate)
EXPECT: passed; ключ `второй_источник_не_подтверждён` в `events_dropped`
EVIDENCE: 63 passed (229 с); `events.py:38-57`; в DEV_SOBYTIYA.csv «второй_источник_не_подтверждён» 26

## G3 — пересчёт dev, вердикты H22-16 и H22-18 по неизменным критериям, сверка с проверяющим
CHECK: python3 -m models_v2.gl3v.lgbm_h22k --dev --data-root $R
EXPECT: K1 над ансамблем ≈ +3,96 %, над S4 ≈ +3,59 %
EVIDENCE: H22-16.S4K1 +3,585 % принята; H22-18.ENSK1 +3,957 % принята; H22-17 +0,232 % «принята» (было «нет»); Δ к проверяющему < 0,001 п. п.

## G4 — сверка K1 над F3 = 0,50347 на наборе диагностики
CHECK: DEV_SVERKA.csv, строки «сверка K1 над F3 (набор диагностики…) в допуске»
EXPECT: да, |Δ| ≤ 5e-6, 117 строк
EVIDENCE: 0,503470, |Δ| 2,7e-7, 117 строк, «да»

## G5 — новый `--sha`, `--dev-equal` обоих кандидатов, отметки, отказ `--gate` без разрешения
CHECK: --sha; --cand <К> --dev-equal --data-root $R; --cand <К> --check; --cand <К> --gate --data-root $R (без строки в VOROTA.csv)
EXPECT: max |Δ ln F| = 0.0, отметка с новым sha; check(dev): OK; отказ rc 3 до чтения данных
EVIDENCE: sha 9e70721a5efe8ad22bcfb6794c15e7204f7f4a38a7ff54e3b86a0ab108a3e5ab; оба dev-equal 0.0 rc 0, отметки с этим sha; check(dev): OK; gate rc 3 «отказ --gate (данные не читались, ничего не записано)»

## G6 — OTCHET: p DM по csv и раздел «В7b», прежние таблицы с `_do_D8`
CHECK: ls docs/plany/lgbm/rezultat/H22K/*_do_D8.csv; grep "В7b: строгий набор Д8" OTCHET_V7_H22K.md
EXPECT: 4 файла `_do_D8`; раздел есть; p 7,6·10⁻⁵ / 1,03·10⁻⁴ / 1,21·10⁻⁴
EVIDENCE: выполнено (4 файла, раздел с таблицей «было → стало», p исправлены)

## G7 — DOPOLNENIE.md: правило отбора (файл:строка)
CHECK: grep "events.py:38-57" docs/plany/lgbm/vorota/*/DOPOLNENIE.md
EXPECT: обе записи
EVIDENCE: выполнено (H22-18.ENSK1/DOPOLNENIE.md разд. 2, H22-16.S4K1/DOPOLNENIE.md преамбула)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
