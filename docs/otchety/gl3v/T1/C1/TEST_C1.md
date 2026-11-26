# TEST_C1 — тестировщик команды №1 (HAR-J), цикл 1 (Ж-309, лист T1-T)

Статус: разработка, scope dev; код `models_v2/gl3v/t1/` не правился. Тесты: `tests/test_gl3v_t1_*.py`, `tests/gl3v_t1_helpers.py`.
Мутанты — копии модулей в scratchpad `.../scratchpad/gl3v/T1T/` (основное дерево не меняется). Реальные ряды `data/regen/gl3v/T1/`,
реестр и отчёты только читаются; запись тестов — в tmp.

## Гейты (GATES)

Общая команда: `python3 -m pytest tests/test_gl3v_t1_*.py -q -W ignore -rxX` — EXPECT: `110 passed, 3 xfailed`, код 0.

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | известные ответы и мутанты К1/К6 (М-3, М-4, М-12, М-15, М-17; d0 с днём t+1) | `pytest tests/test_gl3v_t1_feat.py` | 16 passed | 16 passed |
| G2 | К3: F = exp(s²/2), κ, ddof, MAD·1,4826, Duan (сетка QLIKE), пул «закрыто + 1» (М-1, М-7, М-8, М-9) | `pytest tests/test_gl3v_t1_k3.py` | 16 passed | 16 passed |
| G3 | К5: метки бумаг, γ, вложения γ=0/1 (М-13, М-14, М-19) | `pytest tests/test_gl3v_t1_fit.py` | 13 passed | 13 passed |
| G4 | граница обучения К0/К2 (t⁺), PIT по целям, окна и веса К4 (М-2, М-5, М-6, М-11, М-13) | `pytest tests/test_gl3v_t1_engine.py` | 20 passed | 20 passed |
| G5 | Шепли (Σ = FINAL, 2^m, факториал) и перестановочный контроль (М-10, М-17) | `pytest tests/test_gl3v_t1_shapley_perm.py` | 14 passed | 14 passed |
| G6 | реестр ДО расчёта, ключ кэша (Д5) (М-18) | `pytest tests/test_gl3v_t1_runner.py` | 8 passed | 8 passed |
| G7 | правило выбора разд. 4: пороги 1–6, простота, К2, Холм по числу вариантов | `pytest tests/test_gl3v_t1_rules.py` | 16 passed | 16 passed |
| G8 | отчёт и реальные ряды (только чтение): К0 dev = A1 до 5e-7 за 2017–2020; нет дат ≥ 2022; нет RV ≤ 0; реестр до рядов | `pytest tests/test_gl3v_t1_report.py -k "not xfail"` | passed | см. общий прогон |
| G9 | № 212 (б): `t1.report --check` не зависит от чужих строк реестра | `pytest tests/test_gl3v_t1_report.py::test_check_independent_of_other_teams_registry_rows -rx` | XFAIL (strict) — дефект есть | XFAIL |
| G10 | № 212 (в): CLI отчёта на неизвестном флаге отказывает без записи | `pytest tests/test_gl3v_t1_report.py -k unknown_flag -rx` | 2 XFAIL (strict) — дефект есть | 2 XFAIL |
| G11 | реальный реестр и отчёт не тронуты тестами | `python3 -m models_v2.gl3v.t1.check --reg`; `md5 docs/otchety/gl3v/T1/C1/C1_DEV.md` | `reg: рядов T1 129 … ok`; md5 до = после | ok; 175dbc42… = 175dbc42… |

Закрыто 11 из 11; дефектов, поймавших боевой код, — 2 (G9, G10; xfail strict — снять метку после исправления разработчиком).

## Карточка разд. 6.2: покрытие мутаций

| М | ловит | где |
|---|---|---|
| М-1 прогноз без exp | `check_lognormal` (f = exp(ln ŷ)·F) | k3 · мутант `no_exp_in_forecast` |
| М-2 год Y−1 в обучении К0 | `check_counts_diss`, `pit_diss_pool` | engine · `k0_year_Y_minus_1_in_training`; на реальных рядах — `test_k0_dev_by_year_equals_a1_table` |
| М-3 К1 с днём t+1 / не применён | PIT признака и прогноза, известный ответ окон | feat · `d0_plus1`; engine · `test_k1_with_day_t_plus_1_caught_through_engine` |
| М-4 окна 4/6, 21/23 | `check_d0_known` | feat · `w5_to_4/6`, `w22_to_21/23` |
| М-5 очистка по t вместо t⁺ | число пар шага = счёт по t⁺; PIT при h = 22 | engine · `purge_by_t_not_tplus` |
| М-6 будущее меняет прошлое | подмена целей с t⁺ > 31.12.(Y−1) не меняет шаги ≤ Y (pool, fe, tick, eb) | engine |
| М-7 пул s² без «закрыто + 1» / с годом Y | `check_pit` | k3 · `no_closed_plus_one`, `pool_with_year_Y_no_tp` |
| М-8 κ = 1, ddof = 0, MAD без 1,4826 | точные известные ответы на пуле (0, 1, 2) | k3 |
| М-9 Duan: log среднего | `check_known`, `check_duan_grid` | k3 · `duan_log_of_mean` |
| М-10 Σ Шепли ≠ FINAL, ступень выпала | `check_known`, `check_efficiency_random`, `check_shapley_ok`; Холм по числу вариантов | shapley_perm, rules |
| М-11 окно ±1 год, веса EW обращены, hl в днях | счёт пар с окном; веса через шпиона на `fit.fit` | engine |
| М-12 подстановка RV = 0 | `check_zero_substitution`; на dev нулей нет | feat, report |
| М-13 эффекты по данным года Y | PIT с het = fe / tick / eb | engine · `k5_effects_with_year_Y` |
| М-14 γ без max(0,·), γ ≡ 1 / 0; метки бумаг | `check_gamma_known`, `check_nest_gamma`, `check_labels` | fit |
| М-15 C := BV | тождество C + J = RV | feat · `c_equals_bv` |
| М-16 z-тест скачка | **не покрыто**: К6c — ABANDON (K6c_gate.csv), код детектора в `t1/` отсутствует |
| М-17 сдвиг блока вне бумаги; перестановка без перестановки | `check_shift22`; `check_perm` | feat, shapley_perm |
| М-18 реестр: дубль пары, регистрация после расчёта | `check_order_and_rows`; повтор пары без второй строки reg | runner · `register_after_calc` |
| М-19 вложения | γ = 0 → пул побитно; `nest` при пустом пуле | fit; engine |

## Замечания разработчику

1. **№ 212 (б)** (xfail): `report.build()` берёт `reestr.n_program()` — N всей программы; после записи любой другой команды в реестр
   `--check` закрытого этапа краснеет. Исправление — брать N как записанную при регистрации величину/по ключу своей команды.
2. **№ 212 (в)** (xfail): запуск `python3 -m models_v2.gl3v.t1.report` с любым флагом, кроме `--check`, молча перезаписывает отчёт.
3. Эквивалентные мутанты (не ловятся, различия нет): по отдельности нижняя граница τ² (`np.maximum` в `eb_gamma`) и нижняя граница γ
   дублируют друг друга — ловятся только вместе; условие `yr <= Y − 1` в пуле К3 дублируется фильтром t⁺ ≤ 31.12.(Y−1).
4. 2021 в К0 dev не сверяется с A1 (другая выборка: обрезка t⁺ ≤ 2021-12-31): разности h = 1, 5, 22 — +0,000627; +0,000372;
   −0,056844 (последний — потолок толкования «только обрезка»: проверяется только порядок величины < 0,1).
5. `data_sha()` в ключе кэша — размер и mtime файлов, не хэш содержимого (Д5 «хэш всех входов»); тест ключа проверяет зависимость от
   значения, которое отдаёт `data_sha`, но не его устойчивость к подмене содержимого файла при том же размере и mtime. Не дефект теста.

## Отступления

- ↺ GATES размещены внутри этого файла, а не в отдельном `GATES_*.md`: владение листа — только TEST_C1.md.
- Реальный путь К0 → рядов `data/regen/gl3v/T1/` проверяется по сохранённым рядам (чтение), а не пересчётом: пересчёт записал бы в реестр и в ряды.
