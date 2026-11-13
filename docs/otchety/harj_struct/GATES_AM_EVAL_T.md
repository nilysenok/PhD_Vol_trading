# GATES_AM_EVAL_T — гейты тестировщика листа AM-EVAL (оценка К2, `S_AM_SPEC.md` разд. 6, 10), 13.11.2026

Файлы: `tests/am_eval_world.py` (подставной мир 2198 дат + независимый счёт + `mutate`), `tests/test_s18_am_eval.py` (честный путь, известные ответы), `tests/test_s18_am_eval_dec.py` (AM-DEC по разд. 6.6 на 7 мирах, «подтверждено», У5-S), `tests/test_s18_am_eval_mut.py` (числовые мутации), `tests/test_s18_am_eval_key.py` (`--check` только читает, ключ до таблиц, подмена числа, AM-DEC-0).
Мир: ln F_k = ln F_RCK + e_k·sign(ln(RV/F)) на активных днях (d ≥ 2020-08-03, 1549 дат); календарь как D_M (2198, h1 = 1010, h2 = 1188, 2018 = 253, есть 2022-02-24); боевых рядов S-AM нет — реальные `rck.parquet`, CHECKPOINT, реестр, `S_AM_*.csv` не читаются тестами и не пишутся (sha до/после ниже).
Счёт тестировщика независим от кода автора (№ 172): QLIKE, Δ, Холм N = 877 / 3459 из своего ключа, периоды, срезы, DX-LVL (цикл по месяцам), набор защиты У1-S…У6-R, AM-DEC (разд. 6.6), формулировки (разд. 6.5), вклады лет.
Мутанты — копии исходника модуля с одной заменой (`mutate`), каждая `old` встречается ровно один раз; копии сохраняются в `AM_MUT_DIR` (= `<scratchpad>/am_mut_eval/src/`, 27 файлов). Мутация считается пойманной, если тест на ней падает (проверки `--check`/ключа — функции `chk_*`, на мутанте падающие под `pytest.raises`; числовые — `own_problems` ≠ []).

## T1 (= E.G2) — все тесты на коде автора
CHECK: python3 -m pytest tests/test_s18_am_eval.py tests/test_s18_am_eval_dec.py tests/test_s18_am_eval_mut.py tests/test_s18_am_eval_key.py -q -W ignore
EXPECT: все прошли
EVIDENCE: 65 passed in 239.84s (0:03:59) на `tests/test_s18_am_eval*.py` (с `test_s18_am_eval_dec0.py`), после смены формата AM-DEC-0 (13.11 20:03); боевые CHECKPOINT и `S_AM_*.csv` — sha до/после равны

## T2 — мутации (какой тест ловит)
| гейт | мутация (копия модуля) | ловит |
|---|---|---|
| T2 AM-M7 | Холм N = числу строк (`S.holm_n(p, len(p))`), `am_eval_tab` | `test_mut::test_number_mutation_caught[holm_n_equals_rows]` (p_holm_N ≠ независимому Холму N = 877); честно — `test_eval::test_holm_n_from_own_key_not_rows_not_max` |
| T3 AM-M7 (№ 178) | `registered_n` берёт максимум по `S.*.registered` (N = 900 чужого ключа), `am_eval_cfg` | `…[n_max_over_registered_keys]` + `test_honest_recount_is_clean` (N = 877 / 3459) |
| T4 AM-M8 | `--check` пишет файл (`am_eval_chk.problems`) | `test_key::test_check_writes_mutation_caught` (`chk_readonly` падает: sha выходов до/после) |
| T5 | ключ `S.AM.eval` после таблиц (`write`: merge после цикла) | `test_key::test_key_after_tables_mutation_caught` (шпион записи: в момент записи первой таблицы ключа нет) |
| T5b | проверка «ключ позже таблицы» удалена из `p_key` | `test_key::test_late_key_check_removed_mutation_caught` |
| T6 № 125 | знак Δ таблицы перевёрнут; Δ DEC перевёрнут | `…[table_delta_sign]`, `…[dec_delta_sign]` |
| T6b № 125 | «лучше / хуже»: `if not delta > 0` вместо `< 0` | `test_dec::test_verdict_mutation_caught[flip_sign]` |
| T7 | Δ не от уровня базы (÷ q[кандидата]); в таблице и в DEC | `…[table_delta_not_from_base_level]`, `…[dec_delta_not_from_base_level]` |
| T8 | обрезка дат: QLIKE по `[50:]`; маска основного Δ с 50-й даты | `…[dates_cut_in_qlike]`, `…[dates_cut_in_main_stats]` (n ≠ 2198) |
| T9 № 160 | QLIKE окна = среднее годовых | `…[qlike_mean_of_annual_means]` (мир различает: расхождение > 1e-4, `test_eval::test_qlike_is_plain_mean…`) |
| T10 | Σ вкладов лет ≠ Δ (год 2019 выброшен из масок), `a_eval_yr` | `…[years_sum_not_delta]` |
| T11 | AM-DEC-1 без набора А/Б (`if True`) | `test_dec::test_dec_mutation_caught[set_less_dec1]` (мир d2: ожидается AM-DEC-2) |
| T12 | AM-DEC без LVL | `…[no_lvl]` (мир d3l: ожидается AM-DEC-3) |
| T13 | AM-DEC без H-AM4 | `…[no_h_am4]` (мир d4: AM-DEC-4) |
| T14 | AM-DEC без H-AM2/H-AM3; H-AM1 пропущен (порядок 6.6) | `…[no_h_am2_h_am3]`, `…[h_am1_skipped]` |
| T15 | ответ «да» не при AM-DEC-1 | `…[answer_yes_at_dec2]`; подмена «да» в таблице — `test_dec::test_check_catches_decision_mutant_independently` (мутант decide, `--check` сам не верит) |
| T16 | «подтверждено» при p ≥ 0,05: `or` вместо `and`; без p SPA; без p Холма | `test_dec::test_verdict_mutation_caught[or|no_spa|no_holm]` (три случая: честный, p SPA = 0,5, N = 10^120) |
| T17 | У5-S без исключения лучшего периода | `test_mut::test_y5_without_exclusion_caught` (мир: 2023 лучший, У5 = +2,74 % → мутант −1,37 %) |
| T18 | DX-LVL по всей выборке вместо месяца | `…[lvl_whole_sample_not_month]` |
| T19 | подменённое число в CSV не ловится `--check` | `test_key::test_substituted_number_caught_by_check[TABLE|STATS|YEARS|DEC|CHANGE|PARAMS]` (контроль: перезапись без подмены — `[]`); слепой `--check` — `test_blind_check_mutation_caught` |
| T19b | AM-DEC-0 (две строки, числа из ключа `S.AM.SYN`, ответ «нет»): ответ «да» при DEC-0; числа текста не из ключа (`0.15` вместо `a["share"]`), `am_eval_gd` | `test_dec0::test_answer_yes_at_dec0_mutation_caught`, `…::test_numbers_not_from_key_mutation_caught`; `--check` на мутанте после честной записи — `…::test_check_catches_dec0_mutant_after_honest_write[answer_yes|numbers_not_from_key]`; честно — `test_dec0_two_rows_numbers_from_key_and_check_ok`, `…_other_numbers_other_text`, `…_refused_without_syn_or_when_admitted` |
| T20 | обвязка мутаций нейтральна | `test_mut::test_mutation_harness_is_neutral` (замена на себя → 0 замечаний) |

EVIDENCE T2…T20: 59 passed (все мутанты пойманы своим тестом; сами тесты — в T1). Мутанты без ловящего теста: нет.

## T21 — боевые файлы не тронуты (№ 145)
CHECK: sha256 до и после прогона (`docs/otchety/harj_x1/CHECKPOINT.json`, `ALL_TRIALS.csv`, `data/regen/harj_struct/R/rck.parquet`) + `ls docs/otchety/harj_struct/S_AM_*.csv`; плюс автоиспользуемые фикстуры `real_untouched` в трёх файлах
EXPECT: без изменений
EVIDENCE: REAL_UNCHANGED (CHECKPOINT bb336aa5…, ALL_TRIALS 334b817d…, rck 97d6fff2…; из `S_AM_*.csv` существует только `S_AM_SYN.csv` — до и после)

## Ограничения / находки
- p DM, SPA/StepM, MCS, бутстрап 90 % и мощность считаются модулями `a_eval_*` (без правок автором, вне листа); независимо пересчитаны Холм, Δ, QLIKE, вклады, DX-LVL, набор защиты, AM-DEC. Интервалы бутстрапа, p DM и SPA сверяются только по знаку / поведению (fake-SPA), не вторым расчётом.
- `--check` независимо выводит AM-DEC (мутант `no_lvl` ловится) — но ключ для подмены числа в CSV ловится сравнением «таблица ≠ пересчёту»; контрольная сумма ключа от подмены файла не защищает (хэш — от пересчёта, не от файла). Для боевого `--check` этого достаточно, пока пересчёт идёт из рядов.
- Хрупкость (не дефект на реальных данных): проверка CHANGE «доли дисперсии складываются в 1» на активном окне верна только при границе активности на начале календарного месяца (2020-08-03 — первая сессия августа). В подставном мире с датами 1–2 августа 2020 она ложно падает.
- Тест AM-DEC-1 «предложение владельцу» проверен только на мире с p Холма ~ 1e-96; случая «подтверждено у части гипотез» (смесь) в AM-DEC-1/2 текстом не покрыт.
