# GATES — В2-H22B (H22-3, относительная цель, только dev), kodir, 04.12.2026

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`.

## G1 — `--check` ничего не пишет, rc 0
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_h22b.run --check` (снимок stat+sha каталогов результатов и рядов до/после)
EXPECT: rc 0, `CHECK OK`, снимок совпал
EVIDENCE: `max_tp=2020-02-04 steps=[2017, 2018, 2019] trained=3` / `CHECK OK`, rc=0, `NOWRITE_OK`; неизвестный флаг `--bogus` → rc 2. ЗАКРЫТ.

## G2 — pytest зелёный, мутанты пойманы
CHECK: `python3 -m pytest -q -p no:cacheprovider -W ignore tests/test_gl3v_lgbm_h22b.py`
EXPECT: все passed
EVIDENCE: `13 passed in 1.54s` (мутанты: цель d ≤ D; блок Y−1; эмбарго по дате вместо t⁺; признак d+1; ẑ не центрирован; перестановка со сдвигом 0). ЗАКРЫТ.

## G3 — тождество рынка ≤ 1e-12
CHECK: на рядах шагов 2017–2019: среднее ln F по дате − среднее ln F3 по дате
EXPECT: ≤ 1e-12
EVIDENCE: 1.78e-15 (разведочный скрипт на рядах остановки); в тестах — `test_market_identity_and_mutant_uncentered_caught`. Для основной таблицы из 5 лет (`identity_max` в `H22B_DEV.md`) — ABANDON: G3-full.
ЗАКРЫТ для 2017–2019, остальное см. ABANDON.

## G4 — max t⁺ ≤ 2021-12-30, ни одной модели шага ≥ 2022
CHECK: `--check` (строка `max_tp`, `steps`); `run --inputs` (max date среза)
EXPECT: max_tp ≤ 2021-12-30; steps ⊂ 2017…2021
EVIDENCE: max_tp (t⁺ рядов) = 2020-02-04, steps = [2017, 2018, 2019]; срезы входов max date 2021-12-30. ЗАКРЫТ.

## G5 — `H22B_DEV.md`: правило остановки (число, решение)
CHECK: `STOP.csv`, `H22B_DEV.md`; журнал `RUNLOG.csv`
EXPECT: решение записано до остальных 12 обучений
EVIDENCE: STOP.csv (2026-12-04T08:26:34): эффект к срезу −7,108 %, порог −2,0 %, решение STOP; остальных обучений в журнале нет. Базу М17 dev F3 0,526468 кадр воспроизвёл (0,526468). Метрики пяти лет — ABANDON: G5-full (остановка по карточке). ЗАКРЫТ в части правила остановки.

## G6 — число обучений ≤ 15 + контроль
CHECK: `RUNLOG.csv`, строки trained=1
EXPECT: ≤ 15 + контроль
EVIDENCE: 3 обучения (зерно 42, 2017–2019); контроль не запускался. ЗАКРЫТ.

## ABANDON
ABANDON: G5-full Правило остановки сработало (STOP): 12 обучений и контроль не запускались, М17 за 5 лет, по зёрнам, контроль, вердикт по условиям R2 не считаются.
ABANDON: G3-full Тождество на 5-летнем кандидате не измерено: ряды 2020–2021 и зёрна 43/44 не обучались; на 2017–2019 — 1,78e-15, в тестах проверено.

## Реестр
закрыто 6 из 6 (G3 и G5 — частично); ABANDON: 2; pending: 0
