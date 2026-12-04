# GATES — В10-T19b, тест 2019 полный год (4 284 строки), kodir, 04–05.12.2026 (написан до кода; время по `date` и mtime: 23:16 MSK)

## G1 — дополнение к разведке записано до кода и счёта
CHECK: `stat -f '%Sm %N' -t '%H:%M:%S' docs/plany/lgbm/t19/RAZVEDKA_V10.md models_v2/gl3v/lgbm_t19/cut.py data/regen/gl3v_lgbm/t19/H1-5.VOL.t19.s42.parquet`
EXPECT: mtime RAZVEDKA_V10.md < mtime cut.py < mtime нового ряда (старые ряды переложены в `urezano/`)
EVIDENCE: `23:16:30 RAZVEDKA_V10.md` < `23:20:23 cut.py` < `23:25:43 H1-5.VOL.t19.s42.parquet`. Пункт 8 RAZVEDKA_V10 (определение свёртки зёрен h1) дописан 00:40 — после первой сверки, до итоговой таблицы; отмечено в самом файле. ЗАКРЫТ.

## G2 — тест, падающий на прежнем коде (строк теста = все строки 2019 года; RV после 2019-12-30 не в признаках и оценке — мутанты ловятся)
CHECK: до правки `python3 -m pytest tests/test_gl3v_lgbm_t19_full.py -q`, после правки — тот же вызов вместе с `tests/test_gl3v_lgbm_t19.py` и `tests/test_gl3v_lgbm_vorota_sha.py`
EXPECT: до правки failed > 0 (в том числе по утверждению о числе строк), после — 0 failed; мутанты: «строки цели остались в панели» (`check_panel`), «окно признака смотрит вперёд» (`test_mutant_window_looking_forward_is_caught`), «цель читается позже 2020-02-10» (`test_target_read_*`, `test_check_target_*`, `test_rows_beyond_target_limit_never_read`), «пара с t⁺ 2020 закрыта на d 2019» (`test_pairs_with_2020_tp_are_never_closed_on_2019_dates`), «свёртка зёрен h1 по потерям» (`test_seed_aggregation_*`)
EVIDENCE: до правки (23:2x): `17 failed, 2 passed`; `test_full_year_rows_all_horizons[False-22]`: `assert 476 == 260 * 2` (строки теста обрезаны на h = 22 сессии на бумагу). После правки: `49 passed in 3.64s` (t19 20 + t19_full 24 + vorota_sha 5). Оговорка: гейт «известный ответ» по строкам 2019 общего ряда h1 пойман реальным запуском, не синтетикой (G5). ЗАКРЫТ.

## G3 — отказ на строке/цели позже 2020-02-10; журнал чтений
CHECK: тесты `test_target_read_predicate_and_columns`, `test_check_target_and_check_pairs_refuse`, `test_rows_beyond_target_limit_never_read`; `python3 -m models_v2.gl3v.lgbm_t19 report` (строка G4 в `T19_CHECKS.csv`)
EXPECT: CutError на дате > 2020-02-10; журнал: чтение цели с `target_only`, max_date ≤ 2020-02-10, столбцы date/ticker/rv; все прочие чтения ≤ 2019-12-30
EVIDENCE: тесты зелёные (49 passed); `T19_CHECKS.csv`, последняя строка: `max date рядов 2019-12-30; нарушений 0; чтений цели 10, max 2020-02-10`, ok = True. ЗАКРЫТ.

## G4 — число строк теста = 4 284 на каждом горизонте для каждой версии
CHECK: `python3 -m models_v2.gl3v.lgbm_t19 report` (строки «строк теста = 4284» в `T19_CHECKS.csv`; `cut.check_n_test` в `prepare` h1 / h5 / h22)
EXPECT: VOL (а, б), OBA (а, б), GF175, ENS, ENSK1: n_rows = 4284
EVIDENCE: `T19.csv`: n_rows = 4284 во всех 7 строках; 7 проверок «строк теста = 4284» — ok. ЗАКРЫТ.

## G5 — известный ответ: размороженный протокол на полном годе = строки 2019 общего ряда, допуск 1e-9
CHECK: `report`: проверки «против ITOG_2019.csv, допуск 1e-9» в `T19_CHECKS.csv` + побитно против dev-рядов
EXPECT: |Δ| ≤ 1e-9 по четырём (H1-5.VOL 0,270262468; GF175 0,403999098; ENS 0,413113839; ENSK1 0,393814887); max |Δ ln F| = 0 против dev-рядов
EVIDENCE: Δ: VOL 4,9e-10; GF175 1,9e-10; ENS 1,9e-10; ENSK1 3,0e-10; все ok. max |Δ ln F| против dev-рядов = 0,0 (14 проверок). С ПЕРВОГО ПРОГОНА H1-5.VOL НЕ СОШЁЛСЯ (0,270370, Δ 1,1e-4) — остановка и разбор по звеньям: причина — моя унаследованная из В9-T19 свёртка зёрен h1 (среднее потерь зёрен вместо QLIKE ряда геометрического среднего зёрен, как в `lgbm_h1f` / ITOG); ряды и обучения не менялись; исправление — определение, не подгонка (RAZVEDKA_V10 п. 8, тест `test_seed_aggregation_*`). ЗАКРЫТ.

## G6 — воспроизводимость: новые прогнозы на 4 267 / 4 199 / 3 910 прежних строках = старые ряды `urezano/` побитно
CHECK: `report`: проверки «на прежних строках» в `T19_CHECKS.csv`
EXPECT: max |Δ ln F| = 0 по всем версиям и зёрнам
EVIDENCE: H1-5.VOL, H1-5.OBA (chain, TR а, TR б, ES × 3 зерна; 102 969 строк каждая), GF175 (38 403), h22 F3 и MON (23 460): max |Δ ln F| = 0,0, ok. ЗАКРЫТ.

## G7 — таблицы: T19.md / T19.csv / T19_BY_TICKER.csv пересчитаны; прежние сохранены `_urezano`
CHECK: `ls docs/plany/lgbm/t19/*urezano* && head -3 docs/plany/lgbm/t19/T19.csv`
EXPECT: четыре файла `_urezano`; T19.csv: 7 строк, n_rows = 4284
EVIDENCE: `T19_urezano.md`, `T19_urezano.csv`, `T19_BY_TICKER_urezano.csv`, `T19_CHECKS_urezano.csv` есть; `T19.csv` — 7 строк, n_rows = 4284; столбцы: тест 2019 (отдельный прогон), строки 2019 общего ряда, ITOG, Δ, цель, к цели %, планки. Старые ряды — `data/regen/gl3v_lgbm/t19/urezano/`. ЗАКРЫТ.

## G8 — разбор странности: строк с t⁺ > 2019-12-30, средняя потеря, вклад в М17 по h5 и h22, даты цели
CHECK: `report` → `T19_TAIL.csv`, `T19_TAIL_BY_DATE.csv`; тесты `test_tail_decomposition_*`, `test_tail_by_date_shares`
EXPECT: М17 = вклад остальных + вклад хвоста (точно); числа в отчёте из `T19_TAIL.csv`
EVIDENCE: h5 GF175 (85 строк, t⁺ 03–10.01.2020): средняя потеря хвоста 2,982 против 0,352, вклад 0,0592 в М17 0,4045; h22 ENS (374 строки, t⁺ 03.01–04.02.2020): 0,933 против 0,362, вклад 0,0815 в 0,4116; М17 без хвоста = значения В9-T19 (0,352361 / 0,361695 / 0,341058, совпали). Тесты зелёные. ЗАКРЫТ.

## G9 — тесты листа и ворот зелёные; пакеты вне владения не правлены
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_t19.py tests/test_gl3v_lgbm_t19_full.py tests/test_gl3v_lgbm_vorota_sha.py -q`; `git status --short` (изменённые отслеживаемые файлы)
EXPECT: 0 failed; изменённые отслеживаемые файлы — только `lgbm_t19/`, `docs/plany/lgbm/t19/`
EVIDENCE: `49 passed`; `git status --short | grep -v '^??'` — только `models_v2/gl3v/lgbm_t19/*.py` и `docs/plany/lgbm/t19/T19*.{csv,md}`; в `lgbm_h1*`, `lgbm_h22*`, `t3*`, `upr8`, `kal` изменений нет. Хук остановки гонял чужие `*_report.py` — красные из-за отсутствия data/ в копии (`test_v2_de0_report.py` FileNotFoundError), не мои, не чинились. ЗАКРЫТ.

## G10 — чтения: ни одна запись журнала не выходит за 2019-12-30, кроме целевых (≤ 2020-02-10, столбцы date/ticker/rv); отложенная выборка не открывалась
CHECK: `report` (строка G4 в `T19_CHECKS.csv`) + `grep -c "fwd\|OTL\|PROTOKOL" data/regen/gl3v_lgbm/t19/READS.jsonl`
EXPECT: нарушений 0; grep = 0
EVIDENCE: нарушений 0, чтений цели 10, max 2020-02-10; `grep -c` = 0. Читались: `features_all.parquet` (цель, предикат `LAST < date < 2020-02-11`, только date/ticker/rv), прочие входы — `date < 2019-12-31`. ЗАКРЫТ.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
(нет)

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
