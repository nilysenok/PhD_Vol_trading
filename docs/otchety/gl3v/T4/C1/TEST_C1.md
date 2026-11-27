# TEST_C1 — тестировщик команды №4 (гибрид), цикл 1 (Ж-309, лист T4-T)

Статус: разработка, scope dev; код `models_v2/gl3v/t4/` не правился. Тесты: `tests/test_gl3v_t4_c1_{fit,pit,dre,stats,ctl,reg,v1c,state}.py`
(плюс авторский `test_gl3v_t4_c1_nprog.py`, № 178 — не дублировался), помощники `tests/gl3v_t4_helpers.py`. Мутанты — копии модулей в
scratchpad `.../scratchpad/gl3v/T4T/`. Реальные ряды `data/regen/gl3v/T4/`, реестр и отчёты только читаются; запись — в tmp.

## Гейты

Общая команда: `python3 -m pytest tests/test_gl3v_t4_*.py -q -W ignore -rxX` — EXPECT: `77 passed, 4 xfailed`, код 0 (≈ 18 с, 1 процесс).

| id | результат | CHECK | EXPECT / EVIDENCE |
|---|---|---|---|
| G1 | ядро: симплекс, π, L1/L2, std, гребень, оператор S (mean_T A = 1 на применённом множителе) | `pytest tests/test_gl3v_t4_c1_fit.py` | 14 passed / 14 passed |
| G2 | PIT ступеней P1/P1h/X1/X1n/L1/L2/W/D и множителя L1 в конверсии каналов; `c1_pit.run` | `pytest tests/test_gl3v_t4_c1_pit.py -rx` | 11 passed, 1 xfailed / то же |
| G3 | склад M10: E_перест[D], PIT x_d и e_d, seed, ворота П-1, ветка | `pytest tests/test_gl3v_t4_c1_dre.py -rx` | 14 passed, 1 xfailed / то же |
| G4 | Холм N, t*_N, знак DM, таблица отчёта, `--check` не пишет | `pytest tests/test_gl3v_t4_c1_stats.py -rx` | 12 passed, 1 xfailed / то же |
| G5 | C2 (блочная перестановка), p, абляции, цепочка | `pytest tests/test_gl3v_t4_c1_ctl.py` | 10 passed / то же |
| G6 | реестр до расчёта, register_all/abl, перезапись, порядок `_unit` | `pytest tests/test_gl3v_t4_c1_reg.py -rx` | 8 passed, 1 xfailed / то же |
| G7 | V1c: очистка t⁺ и шаг 2017; X1 ≡ X1n; U1o; терцили G1 | `pytest tests/test_gl3v_t4_c1_v1c.py tests/test_gl3v_t4_c1_state.py` | passed / passed |
| G8 | реальный реестр и отчёт не тронуты | `md5 -q docs/otchety/gl3v/REESTR.csv docs/otchety/gl3v/T4/C1/C1_DEV.md` | f0da7e07… / b8beddc3… до = после |

## Покрытие мутаций карточки разд. 11 и замечаний VERIFY_C1

| М | ловит | тест · мутант |
|---|---|---|
| MT4-01 «закрыто + 1» в пуле и доверии X1 | `date < start` вместо `t⁺ < start` | pit · `walk_closed_plus_one` (pool_fit, pool_hier, x1_state, x1n, level, ridge); `c1_pit.run` падает на нём |
| MT4-02 V1c без очистки | цели с t⁺ > 31.12.(Y−1) в подборе | v1c · `purge_plus_year` (v1_rule) |
| MT4-03 шаг 2017 | прогноз 2017 зависит от целей 2017; формула в уровнях | v1c · `v1c_2017_lookahead` |
| MT4-04/05 симплекс, логарифмы | веса вне симплекса; пул — в логарифмах (w = ½ при ln 1, ln 4) | fit · `simplex_bounds` |
| MT4-06 e_d | порог по всем барам | dre · `e_threshold_all_bars` |
| MT4-07 X1 ≡ X1n | одно состояние → побитно X1n | state · `x1n_uses_state` |
| MT4-08 L1/L2 | ddof = 0; среднее логарифмов вместо mean(y/F) | fit · `l2_ddof0`, `l1_geo` |
| MT4-11 оператор S | k по Йенсену / нет k / границы по R / нет обрезки; журнал `mean_a` лжёт; S не применён | fit · `S_*`, `ridge_s_not_applied_log_lies` |
| MT4-12 стандартизация | ddof, обрезка ±4 | fit · `std_ddof0`, `zclip3` |
| MT4-13 DRe | перестановка включает бар 1; нет перестановки; уровни не переставлены | dre · `perm_*` (точный перебор 24 перестановок) |
| MT4-14 x_d с RV дня d+1 | `rvs[s+1]` | dre · `x_with_rv_of_next_day` |
| MT4-15 U1o | z1 не ортогонализована | state · `u1o_no_ortho` |
| MT4-16 терцили G1 | история с днём d / min_periods / не 2/3 | state · `tercile_*` |
| MT4-17 Холм | N = числу строк; Холм-9 с N; `confirmed` по `or` | stats · `holm_*` |
| MT4-18 знак Δ | DM(F, канал) перепутан; процент F/H перевёрнут | stats · `dm_swapped`, `pct_swapped`, `pct_base_x` |
| MT4-19 `--check` пишет | запись файла в каталог отчёта | stats · `check_writes`; реальные файлы — снимок до/после |
| «C2 без перестановки» | нет перестановки; терциль не переставлен; ≤; (1+n)/20; y в переставляемых; 18 перестановок | ctl · `c2_*` |
| «регистрация после расчёта» | результат до регистрации; нет регистрации; абляции регистрируются после расчёта | reg · `reg_*`, `abl_after_calc` |
| «множитель L1 по будущим годам» | L1 по всей выборке; «закрыто + 1» в конверсии; порог 252 вместо 126 | pit · `l1_whole_sample`, `l1_min252` |
| «D1 с баром t⁺» | будущие бары не меняют дни ≤ d0 | dre · `test_day_table_pit_*` |
| № 178 `--check` и записи реестра | — | авторский `test_gl3v_t4_c1_nprog.py`; здесь только `n_written` |

## Дефекты (xfail strict — снять метку после исправления)

1. **VERIFY З5:** `c1_pit.run` подменяет каналы ПОСЛЕ конверсии (`make_channels` на исходном кадре) — утечка множителя L1 по всей выборке им не ловится (тест `test_c1_pit_run_catches_leak_inside_l1_conversion`). Ступени L1/L2 как ступени он ловит.
2. **VERIFY З1:** `C1_STATS.csv`, `confirmed = True` у C h=5/L и C h=22/X при пустой цепочке (F ≡ B0 = H) — это превосходство H над ML-каналом, не улучшение гибрида (`test_confirmed_never_true_when_chain_empty`).
3. **VERIFY З3:** карточка — «без сессий выходного дня», код оставляет рабочие субботы (28.04.2018, 20.02.2021; `models_v2.daily.main_session` фильтрует только время суток); поведение закреплено тестом `test_working_saturday_session_is_kept_by_code`, расхождение с карточкой — xfail `test_card_no_weekend_sessions`.
4. **Новое:** `c1_run.run` не проверяет регистрацию до расчёта единицы: `_unit` и запись рядов/pkl идут раньше первого `reestr.record`; на незарегистрированной паре `record` падает после записи pkl, а повторный запуск пропускает единицу («пропуск (есть)») — результат не попадёт в реестр (`test_run_refuses_before_computing_when_unregistered`). Боевой реестр это сейчас не затрагивает (регистрация выполнена, `check_reg` пуст).

## Эквивалентные и непокрытые

- Эквивалентен: нормировка `w / w.sum()` в `fit_simplex` (SLSQP держит Σw = 1 до 1e-16); `mean_a` ≡ 1,0 при корректном S (ловится только вместе с ошибкой в k — этим покрыт `ridge_s_not_applied_log_lies`).
- Не покрыто: MT4-09 (фильтр W1-A — код `s18/wa_filt`, не T4), MT4-10 (сдвиг W1p на 252 сессии: `filter_states` зовёт `WF.fit`, на синтетике не поднимается; в реальной таблице не проверялся), MT4-20…22 (каналы-зёрна, sha заморозки — `D.channels`/`C1_CHANNEL_SHA.csv` читают реальные ряды; мутации MT4-20 не подкладывались), сверка D1 каналов с `D1_FROZEN`; V1c на h = 1, 22. Данные ≥ 2022 не читались; реальные бары не открывались (синтетика в tmp).
- 4 дефекта выше — замечания разработчику; код не правился.
