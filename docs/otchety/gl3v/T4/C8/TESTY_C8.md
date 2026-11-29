# TESTY_C8 — мутанты цикла 8 (kodir-T, 29.11.2026; до счёта dev)

**Своя ошибка (первой строкой).** Два раза набрал запрещённые формы шелла (`2>&1` у pytest и пустой heredoc); данных, кода и реестра они не затронули. Подробно — `GATES_K8T.md`.

Статус: тесты написаны до счёта K8-4; результатов в реестре нет (`grep -c "^res,T4C8"` = 0). Все тесты — синтетика или чтение архивных единиц dev ≤ 2021-12-31 с PIN sha; подмены — `MonkeyPatch.context` или копии в `tmp_path`.
Итог: 79 тестов, зелёные; дефектов честного кода не найдено (xfail strict нет). Файлы: `tests/test_gl3v_t4c8_t_anchor.py` (якорь, HHi, пулы, плацебо, S, пул/эмбарго), `…_t_inputs.py` (кадры, sha, живой FIX), `…_t_ladder_reg.py` (лестница, регистрация, N, lin_full, разд. 5).

## Таблица

| мутант | что подложено | тест | статус |
|---|---|---|---|
| О1 | ℓ из строки d + 1 (`ell_of`); ряд кадра из следующей строки единицы | `t_anchor::test_O1_mutant_ell_from_row_d_plus_1_is_caught` (усечение хвоста меняет ln F; мир «утечки»); `t_inputs::test_O1_mutant_series_from_next_row_is_caught` | пойман |
| О2 | единица без сверки sha (`load_unit`); кадр C7 через живой FIX (`I7.frame`); ANC подменён другим рядом | `t_inputs::test_O2_mutant_unit_loaded_without_sha_is_caught`, `…_mutant_frame_from_live_c7_is_caught`, `…_mutant_anc_replaced_by_other_series_is_caught` | пойман |
| О3 | пул t⁺ ≤ D (`W.closed`); эмбарго h = 0 (`blocks_of`) | `t_anchor::test_O3_mutant_pool_includes_tplus_equal_D_is_caught`, `…_mutant_embargo_removed_is_caught` (h = 5, 22) | пойман |
| О4 | θ = 0 недоступна (`decide` не отказывает); правило «1 из 3» — для S1 и HHi | `t_anchor::test_O4_mutant_theta_zero_absent_is_caught`, `…_mutant_rule_one_of_three_is_caught` | пойман |
| О5 | S по пулу бумаг (`fit_s`); проверка уровня не на применённом множителе (`apply_s`/`level_dev`) | `t_anchor::test_O5_mutant_S_over_pool_of_tickers_is_caught`, `…_mutant_level_checked_outside_applied_multiplier_is_caught` | пойман |
| О6 | вес ≠ ½ (0,6/0,4) и вес-параметр у `pool`; M = 0,6X + 0,4L в кадре; у ступени без параметров 18 параметров или S/R в формуле | `t_anchor::test_O6_mutant_pool_*`; `t_inputs::test_O6_mutant_m_weight_not_half_is_caught`; `t_ladder_reg::test_O6_mutant_param_free_step_gets_weight_is_caught` (7 ступеней) | пойман |
| О7 | плацебо через `np.roll`; сдвиг 251; формулы плацебо сдвигают B0 / ядро или не сдвигают канал | `t_anchor::test_O7_mutant_np_roll_is_caught`, `…_mutant_shift_251_is_caught`; `t_ladder_reg::test_O7_mutant_placebo_*` (3) | пойман частично; сборка плацебо в `run_steps` — **отложен до K8-4** |
| О8 | в кадре ядро F⁰ заменено LIN; формулы HHk / HHk½ содержат LIN | `t_inputs::test_O8_mutant_kernel_replaced_by_lin_is_caught`; `t_ladder_reg::test_O8_mutant_hhk_with_lin_is_caught` | пойман частично; сборка ℓ_K в `run_steps` — **отложен до K8-4** |
| О9 | сверка dev-части с допуском; `rfit_canon` без `won` или с post-dev снимками; любое содержимое принято как «то же»; dev-сверка пропущена; файл full = архив C7 | `t_ladder_reg::test_O9_mutant_*` (6) | пойман (файл `lin_full.py` есть) |
| О10 | N = число строк реестра / число строк `T4C8*` с результатами / все `reg` включая чужой цикл | `t_ladder_reg::test_O10_mutant_n_*` (3) | пойман для `reg.n_own`; Холм в оценке (N вместо строк, максимум по ключам) — **отложен до K8-4/K8-5** (`rep`) |
| О11 | регистрация после результата принята; запись реестра до отказа (PIN, незаявленная пара) | `t_ladder_reg::test_O11_mutant_registration_after_result_allowed_is_caught`, `…_mutant_write_before_refusal_is_caught` | пойман для `reg`; «регистрация после прогноза» в `run.guard` (id без регистрации, запись результата до отказа) — **отложен до K8-4** |
| О12 | порядок цепочки h5 ANC-L → ANC-Ly → P5½ нарушен; ANC-Ly не условна | `t_ladder_reg::test_O12_mutant_chain_reordered_is_caught` | пойман частично (порядок); упрощение (42) против ANC, остановка на первом непрошедшем — **отложен до K8-4/K8-5** (`run_calc.simplify`, `rep`) |
| разд. 5, h1 | пары А5 (S-B10), X1n, А4 (Z), LIN над B0, K1 в лестнице; лишний модуль пакета | `t_ladder_reg::test_section5_mutant_forbidden_pair_added_is_caught` (12 пар), `…_mutant_k1_registered_is_caught`, `…_mutant_extra_module_in_package_is_caught` | пойман |
| разд. 5, h5 | D1 h5, ANC2, ANC над HAR-J, LIN/GBM над ANC-L; ANC-Lк как main | то же, `…_mutant_anc_l_kernel_as_main_is_caught` | пойман |
| разд. 5, h22 | LIN/GBM над M22, ANC2, вес по бумаге (HHi) на h22 | то же | пойман |
| K8C, решение 1 | плацебо канала: первые 252 сессии — NaN вместо запасного ряда (P5½p: L := F⁰; поправка A = 1) | `t_anchor::test_K8C_mutant_placebo_fill_nan_is_caught` | пойман |
| K8A, решение 1 | HHi: эталон блока валидации — S1 не на том же T_b (на всём пуле) | `t_anchor::test_K8A_mutant_hhi_reference_on_other_pool_is_caught` | пойман |

## Отложено (без заглушек)

- **К8-4 (`run*.py`, `run_perm.py`):** сборка плацебо (какой ряд сдвигается — канал, а не B0/ядро), сборка ℓ_K контроля HHk, запись результата до отказа / регистрация после результата в `run.guard`, к2 (19 перестановок блоками 22 без `np.roll`).
- **К8-5 (`rep.py`):** Холм N (строки / максимум по ключам, № 103, 178), правило (42) и остановка цепочки (О12), R1 (а)–(е).

## Перерегистрация `.r2` и нестабильный тест (29.11, kodir-T)

**Четыре красных теста переведены на смысл вне серии** (код не менялся): id берутся из `LD.pid(h, i)`, N — собственным разбором реестра (`_own_regs`: различные `(id, h)` со строкой `reg` и префиксом `T4C8`; для `.r2` в `tmp_path` — 36, в боевом реестре N = 72), `n_own` сверяется с ним и с `len(LD.all_registered())`. Изменено: `test_gl3v_t4c8_t_ladder_reg.py` (O10, O11 — честный и мутант «запись до отказа»), `test_gl3v_t4c8_d_run.py::test_synthetic_run_writes_unit_results_and_refuses_repeat`. Мутанты О10 (строки, результаты, хвост), О11 (после результата, запись до отказа) по-прежнему пойманы. Ещё: `reg_full` добавлен в `ALLOWED_MODULES` (новый лист full, 12:20; тест раздела 5 краснел).

**`test_h22_informative_x_is_accepted_s2_runs_k2_19_and_check_clean`: причину воспроизвести не удалось.** Гипотезы: (1) порядок тестов — отброшена: прогон в прямом, обратном порядке и весь `t4c8_*` — зелёные; (2) общее состояние модуля или кэша — отброшена: в `t4c8` кэшей и глобалов нет, тест строит свой контекст; (3) случайность без seed — отброшена: `default_rng(1)`, `make_ctx(seed=7)`, перестановки seed 1…19; (4) гонка за файлом — отброшена: единственная запись в `tmp_path`; (5) число потоков BLAS — отброшена: `compute` при 1/2/4/8 потоках и повторах в процессе даёт побитно одинаковые `accepted`, `s1`, `c2.p`, `m17`; (6) боевой реестр — отброшена: путь счёта и `check_unit` реестр не читают. Не отброшена: правка `run_calc.py`, `run_io.py`, `run.py` другими листами во время общего прогона (mtime 12:00–12:20 при прогоне в фоне). Тест оставлен как есть (без xfail: strict-xfail красит прохождение); 8 прогонов подряд зелёные. Кода-причины нет.

## Передача автору

Дефектов честного кода (xfail strict) нет. Наблюдение, не дефект: `AnchorDesign.fit` при λ ≥ 1e5 (в сетке максимум 10) недосходится — L-BFGS-B останавливается по `ftol`, G между HHi и S1 при λ = 1e9 доходит до 0,03; тест HHi-эталона использует λ = 1e3.
