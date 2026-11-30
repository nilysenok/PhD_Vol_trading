# IZMENENO_R8 — потребители FIX R8 и DEF8 (лист Р7-W8, kodir, 30.11.2026)

Снимок sha `docs/otchety/gl3v/` до и после: `FIX/snap_w8.py snap|diff` (→ 1 473 файла; изменено 80, добавлено 43, удалено 0). Из 43 добавленных 1 — мой (`FIX/GATES_W8.md`; `FIX/IZMENENO_R8.md` — этот файл; `FIX/GATES_T8b.md` — тестировщика), остальные 40 — выходы соседних листов (`T1/C10/`, `T3/C10H22/`, `T4/C9/`), я их не создавал и не трогал. Изменены также `REESTR.csv`, `ZAPUSKI.csv` — пишут соседние листы (не мои). Ряды моделей не пересчитывались, `common/fix_h*` не правились, `data/` не тронут.

## Команды `--write` (порядок; rc 0 все)

`stat.final`, `stat.tekushchie`, `stat.slozhnost`, `stat.ni_fix` → `tab3` → `fig4.build` → `svod.build` → `pres.build` → `cov.build` → `otd.build` → `dx5.gen`.
`stat.final --write` выполнен дважды (после исправления порядка каналов в `final_md.hyb_line`, ниже); после него заново `svod`, `pres`, `cov`, `otd` (их входы — `STAT/FINAL*.csv`, `COVERAGE/STATUSY.csv`). `t2tab`, `t2019`, `t2ust`, `slozhnost2` не пересобирались (закрыты, читают снимок своего выпуска): только `--check`, все rc 0.

## Изменённые выходы и причина

| Группа файлов | Причина | Главное в числах |
|---|---|---|
| `STAT/FINAL.md`, `FINAL_ZH1…ZH7.csv`, `FINAL_H18.csv`, `STAT/INPUTS/*_FIX.json` | канал гибрида — блок `hybrid` манифеста R8 (`T4C8H{1,5,22}.F`), версии самостоятельных — по ролям R8; снимок входов содержит блок `hybrid` | М17 full гибрида: h1 0,3689 → 0,3606 (против HAR-J 0,3737: Δ +3,50 %, p Холма 0,0001); h5 0,6166 → 0,6168 (против 0,6354: Δ +2,92 %, p Холма 0,0122); h22 0,9280 (резерв LightGBM) → 0,9433 (против 0,9137: Δ −3,24 %, p Холма 1,0000) |
| `STAT/DM_TEKUSHCHIE.csv`, `NI_FIX.csv`, `SLOZHNOST.csv` | рекомендованные и точные версии R8 (HAR-J h1 `T1S5.h1.Z.K1E1`, h5 `T1S4.h5.Cjfe`; XGBoost `T2S3.S1`/`T2S2.D1`/`T2S4.Kc`; LightGBM `T3c5.F2f`/`T3S3.h5.S1`/`T3c3.F3`) | строки версий и пар «точная против простой» заменены |
| `TAB/TAB_ITOG_3.2…3.9*`, `TAB_ITOG_B8_TICKERS.csv`, `TAB_ITOG_BLOCKS.md`, `TAB3_SNAPSHOT.json` | `tab3` читает канал гибрида из `hybrid` и версии R8; DEF8 п. 2 (режимы), п. 3 (оговорка про общие ключи семи рядов) | гибрид на трёх h — принятая ступень C8, строк «резерв» нет |
| `FIG/FIG_ITOG_3.7…3.9.*`, `FIG_ITOG_REESTR.md`, `FIG_UTVERZHDENIYA.md` | рисунки и утверждения по таблицам `TAB_ITOG`; тексты про C7/резерв заменены на канал `hybrid` | |
| `SVOD/SVOD.md` | `svod/hyb.py` — `Hyb` по блоку `hybrid`; тексты источников и пояснений | |
| `PRES/*` (слайды 3, 4, 5, 7, 13, 14, 16, 25, индекс, снимок) | статусы и числа слайдов берутся из `FINAL_ZH5`, а не зашиты; подпись канала `T4C8H{h}.F` в каждой фразе о гибриде | вывод по H1 изменился (h1, h5 подтверждены по принятому критерию, h22 не подтверждена; в целом «частично») |
| `COVERAGE/*` | `cov/cells.py`, `status.py`, `known.py`: R8-версии и канал гибрида; без резерва | |
| `OTD/OTD_T1…`, `OTD_HARJ…`, `OTD_HYB…` | таблица 1: одна строка гибрида на h из `hybrid` (21 строка вместо 22, резервных строк нет); таблица 2: HAR-J h1 `T1S5.h1.Z.K1E1` (признаки/параметры из `T1/S5/decision.json`), прежняя `T1S4.h1.R1` — «вытеснена в R8»; таблица 3: цикл C8 в прогрессе циклов, сверка ANC с `hybrid.numbers.m17_full_b0` | |
| `T4/DX5/*` | `dx5.inputs.pick`: файлы окна full по `files_by_window` (иначе зёрна XGBoost/LightGBM R8 читались как разные ключи); канал гибрида h1 — из `hybrid` | |
| `FIX/DEF7_V9.md` | DEF8 п. 1: «i − 20 … i» → «i − 21 … i» (22 сессии) | числа В9/У3 не менялись |

## Изменения кода (файлы)

`stat/series.py, final.py, final_md.py` (порядок каналов по h: снимок JSON сортирует ключи как строки, `--check` давал другой порядок, чем `--write`), `tab3/calc.py, snap.py, spec.py, tabs.py, tabs_full.py, blocks.py, regimes.py`, `fig4/build.py, claims.py, tie.py`, `svod/hyb.py, known_k4.py, render.py`, `pres/slide.py, s_text.py, s_res.py, s_oth.py, claims.py, build.py`, `cov/cells.py, build.py, src.py, status.py, known.py`, `otd/t1.py, harj.py, hyb.py, hyb_a.py, known.py, known_root.py`, `dx5/inputs.py`; новый тест `tests/test_gl3v_def8_regimes.py`; `FIX/snap_w8.py`.

## Дефекты, найденные при переводе (исправлены в коде потребителей)

1. `stat/series.py::version_files`: версия КЛ0 с файлами `….dev.h1` и `….full.h1` в `series` (`T1S5.h1.Z.K1E1`, без `files_by_window`) читала оба файла как зёрна; окно full давало М17 dev (0,2847 вместо 0,3763), в `FINAL_ZH1R` строка HAR-J h1 full была «недостаточно данных». Теперь окно full читает только файл с `.full.` в имени (тест манифеста `test_gl3v_stat_kl.py::test_version_m17_equals_manifest_with_its_kl[h1-T1S5.h1.Z.K1E1-KL0-full]` был красным и стал зелёным). После правки: HAR-J h1 рекомендованная M17 full 0,3763, гибрид против неё Δ +4,16 %, p Холма 0,0009.
2. `stat/final_md.py::hyb_line`: `--write` и `--check` давали разный порядок каналов (JSON-снимок сортирует ключи как строки: «1», «22», «5») — `FINAL.md --check` был красным сразу после `--write`. Порядок теперь по h.
3. `dx5/inputs.py`: файлы окна full по `files_by_window` (иначе зёрна XGBoost `T2S3.S1` и LightGBM `T3S2.R2` читались как разные ключи, `KeyMismatch`).

## Тесты своих модулей (после всех правок)

`stat*`, `tab3*`, `def8*`: 244 passed, 5 failed; `svod*`, `cov*`, `otd*`, `dx5*`: 6 failed (до правки lint otd — 6; после — 4 + `otd_real`); `t2tab*`, `t2019*`, `t2ust*`: 144 passed; `fig4*`, `pres*`: 155 passed. Красные — класс (а), ожидания R7, правит тестировщик Р7-T8b: `test_gl3v_tab3_res.py` (5: `hybrid_reserve`/резерв по C4_FULL), `test_gl3v_otd_known.py::test_mutant_reserve_signed_*` (2: `t1.RESERVE`, резервной строки нет), `test_gl3v_otd_real.py::test_t2_cells_equal_sources` (ждёт признаки/параметры T1S5 в `SLOZHNOST_V2.csv`; они в `T1/S5/decision.json`). Класс (а), найдено позже общим прогоном хука: `tests/test_gl3v_def7_claims.py` (5 тестов; фикстуры R7 «h5: C7 ANC… резерв HAR-C», «h22: LightGBM» против правила канала `T4C8H{h}.F` в `pres/claims.py`). Не мой модуль: `tests/test_s18_w1_reg_dry_snap.py` (состояние реестра W12 соседних листов). Итого общий прогон хука: 8 красных, 933 зелёных, все красные — не дефекты кода автора. Класс (б), состояние реестра: `test_gl3v_cov_verify.py::test_mutants_change_real_counts` — готовых таблиц 3 вместо 9, потому что `TAB/TAB_ITOG_*` пересобраны и их sha в реестре независимой проверки устарел (нужна повторная проверка таблиц, не правка кода).

## Отступления и оговорки

↺ Правило (66) в `pres/claims.py` смягчено: допускаются квалификаторы «частично», «по принятому критерию», «по горизонтам», «не подтвержд», «недостаточно» (вывод R8 по H1 разный по h). Откат: вернуть `H1_QUALIFIERS`.
↺ `otd/harj.lint`: для версий из `T1/S5/decision.json` (`T1S5.h1.Z.K1E1`: три признака d, w+m, ln J) скачок сверяется с полем `jump` решения S5 и списком HAR-RV, а не числом признаков (> 3); для остальных правило прежнее.
↺ DX5: гибрид только на h = 1 (как в постановке листа DX5); h5/h22 в диагностике не добавлялись.
❓ В `cov/build.py` остаётся зашитое число «HAR-C h=5 … 0,6106» (не мои правки).
❓ `common/fix_h_s7.py`, `stat/c7h5.py` — мёртвые для R8 (читают C7); удалять или нет — решает владелец.
❓ `COVERAGE/STATUSY.csv` и `SVOD/STATUSY.csv` правит дирижёр; в `SVOD/STATUSY.csv` столбец «проверка» ещё содержит «цикл 2 (T4/C2)…».
