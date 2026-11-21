# GATES_DXT — тестировщик раздела DX (Ж-304), 21.11.2026

Тесты: `tests/test_s18_dre_dx_syn.py` (20), `tests/test_s18_dre_dx_real.py` (8). Код DX и выходы DX не менялись. Мутанты — копии в `scratchpad/dxt/` (`DXT_MUT_DIR`).
Общий CHECK: `python3 -W ignore -m pytest tests/test_s18_dre_dx_real.py tests/test_s18_dre_dx_syn.py -q -p no:cacheprovider` → EXPECT: 28 passed.
EVIDENCE общего: «28 passed in 16.50s». Закрыт.

| № | Что | Тест | Мутант (пойман) |
|---|---|---|---|
| T1 | группы по знаку a, вклад = 100·Σ(L_DRe−L_W9)/(n·Q_W9), Σ = Δ % | `syn::test_t1_*` | знак вклада `L0−L` — `test_sign_of_contribution_mutant_caught` |
| T2 | квинтили |a| среди активных × направление | `syn::test_t2_*` | — |
| T3 | 4 клетки исхода, отказ при RV = W9 | `syn::test_t3_*` | — |
| T4 | метки всех признаков = независимому оракулу (n = 900), покрытие дат, Σ = Δ % | `syn::test_features_equal_independent_oracle`, `test_t4_*` | порог b с датой d, порог f с RV_d, окно g 21 — `test_known_answer_mutant_caught` |
| PIT (b, c2, d, e, f, g) | порча будущего (rv[K:], F[K+1:], x[K+1:]) не меняет метки ≤ K | `syn::test_pit_honest_*`, `real::test_real_features_are_pit` (2198 дат) | пороги b, c2, f по всей выборке; g с незакрытой парой; z̃ по всей выборке; RV_d := цель строки — `test_pit_mutant_caught` |
| T5 | честная половина: группы выбраны по t⁺ < 2022-01-01 | `syn::test_t5_honest_half_selects_groups_only_before_2022` | выбор по всей выборке — `test_t5_honest_half_mutant_*` |
| Δ | Δ % = `DRE_HIST_T1.csv` (−0,884690760349) до 12 знаков; Q совпали | `real::test_delta_pct_equals_hist_t1_*` | — |
| `--check` | rc 0, снимок DRE/**, CHECKPOINT, ALL_TRIALS до/после равен | `real::test_check_rc0_and_writes_nothing` | подмена числа в отчёте → `check` отказ — `test_check_catches_substituted_number_in_report` |
| № 119 | `models_v2/s19/*`, `wdr_*`, `wx_*` не импортируют `dre_dx*` (AST, строки) | `real::test_forecast_path_*` | сканер ловит 4 вида импорта — `test_isolation_scanner_catches_mutants` |
| Отчёт | числа отчёта из таблиц; файлы на диске = генератору | `real::test_report_numbers_come_from_tables` | см. выше |

Наблюдение (не дефект): тождество Σ T2/T3 = Δ % для DRr держится, только пока DRr неактивна ровно там, где неактивна DRe (на реальных данных это так: 649 = 649, проверено тестом `test_real_identities_and_groups_sum`); при расхождении множеств T2/T3 по DRr не сойдутся.
Дефектов в коде DX не найдено. Не проверено: независимый пересчёт z̃ на реальном складе (G3 автора) — только синтетический оракул.
