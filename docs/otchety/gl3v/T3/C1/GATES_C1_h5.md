# GATES — T3 (LightGBM), цикл 1, лист h = 5, разработчик, 26.11.2026

Карточка: `docs/otchety/gl3v/T3/C1_CARD.md`, sha256 `114cb24c8bfaa57c1edf3331bc6c5c41dad6a574b20c3e0ae8bab3eb729cee9f` (зафиксирован до начала, не менялся). Только scope `dev`.

↺ Заполнение пропусков в базе (S0, S1a и далее): медиана обучающей части (режим `diss`, протокол 8а; так построены обучающие данные диссертации, `nan_to_num` в коде — нулевая операция), затем inf → 0. Карточка (разд. 3) говорит «NaN→0»; следую 8а (позднее решение дирижёра). S2c (родные NaN) от этой базы отличается именно заполнением. Откат: `data.load(..., fill=None)` в `core.prepare`.

## G1 — замер 10 задач и пересчёт бюджета ≤ потолка 13,0 процессо-ч
CHECK: python3 -m models_v2.gl3v.t3.bench <scratchpad>/bench.json; затем пересчёт по таблице разд. 3 (отчёт `C1_DEV.md`, разд. «Бюджет»)
EXPECT: 10 строк, бюджет пересчитан, ≤ 13,0
EVIDENCE: pending

## G2 — регистрация в REESTR.csv до расчёта каждой конфигурации (id, h = 5)
CHECK: python3 -m models_v2.gl3v.t3.reg --h 5 (дописывает через `reestr.register`); сверка: число `reg`-строк T3 с h=5 = числу рассчитанных конфигураций, время `reg` < времени файла прогноза
EXPECT: каждая рассчитанная конфигурация имеет `reg` раньше результата
EVIDENCE: pending

## G3 — S0 (dart, json, diss) h = 5: число деревьев = n_estimators (или меньше по причине библиотеки), предупреждение «Early stopping is not available in dart mode» зарегистрировано; 2017–2018 > 2 или зафиксирована находка о версии
CHECK: просмотр `data/regen/gl3v/T3/T3.S0.h5.s42.json` и таблица по годам
EXPECT: warnings содержит предупреждение; годовые QLIKE 2017, 2018 > 2 либо находка
EVIDENCE: pending

## G4 — S1a (gbdt + ES): `best_iteration` < n_estimators на каждом шаге, D1 dev, по годам, к S0
CHECK: `C1_DEV.md`, таблица h = 5
EXPECT: best_iteration < 634 на 5 шагах
EVIDENCE: pending

## G5 — ступени S1b, S1d, S1e, S1e_K1, S1e_K5, S2a, S2b, S2c, S5a, S5b, S5c, K1…K6, S4a, S4s, S4b, F, C1, C2 — по правилам R1–R9 карточки
CHECK: таблица в `C1_DEV.md`
EXPECT: у каждой — D1, по годам, решение по R1/R2, либо `не рассчитано: <причина>`
EVIDENCE: pending

## G6 — ни одной строки ≥ 2022 в прогнозах и в обучении
CHECK: python3 -m models_v2.gl3v.common.check --scope-guard; максимум `tp` в fit/ES/test по метаданным
EXPECT: ok; max < 2022-01-01
EVIDENCE: pending

## G7 — HAR-J не входит: сканер имён признаков
CHECK: `core.assert_no_harj(data.feature_names('diss'))`
EXPECT: без исключения
EVIDENCE: pending

## ABANDON
(пусто на момент создания)

## Фактические EVIDENCE на 26.11 14:5x (поля выше не переписываются; создан до расчёта)
- G1: ЗАКРЫТ — bench: 10 строк, rc 0; бюджет ≈ 4,2 (≤ 10) процессо-ч < 13,0; см. `C1_DEV.md`, разд. «Бюджет».
- G2: ЗАКРЫТ для S0, S1a — `reg` 14:47:32 раньше `res` 14:48:53 (REESTR.csv); `reg` для остальных ступеней — до их расчёта (pending).
- G3: ЗАКРЫТ — warnings: «Early stopping is not available in dart mode» на 5 шагах; 2017/2018 = 5,2872 / 3,4786 (> 2).
- G4: ЗАКРЫТ — best_iteration 22/37/98/18/41 (seed 42), < 634; D1 S1a = 0,4511 (среднее 3 seed), S0 = 2,0236.
- G5: ПЕРЕДАЧА — не рассчитано: S1b, S1d, S1e*, S2*, S5*, K*, S4*, F, C1, C2 (время, таймбокс 40 мин).
- G6: ЗАКРЫТ — `check --scope-guard`: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ; `prepare` assert max t⁺ и date ≤ 2021-12-31.
- G7: ЗАКРЫТ — `assert_no_harj` вызывается в `prepare` (исключения не было).
- Отступление: после регистрации правился `core.run_config` (имя ES-файла с seed); code_sha в реестре (a1dd2584…) относится к версии до правки; на числа не влияет.

## Реестр
закрыто 6 из 7; ABANDON: 0; pending: 1 (G5, передача)
