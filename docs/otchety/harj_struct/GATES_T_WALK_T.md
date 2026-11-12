# GATES_T_WALK_T — тесты S-T-WALK (тестировщик, 12.11.2026)

Задание: `docs/zadaniya/2026-11-12_t_walk_testy.md`. Спецификация: `docs/otchety/harj_struct/S_T_SPEC.md` разд. 4, 5, 11.3, 11.6 (коммит 4a1281c1). Файлы: `tests/test_s18_t_model*.py`, `tests/test_s18_t_walk*.py` (7 файлов, ≤ 200 строк). Код автора (`models_v2/s18/t_*.py`) не правился. Мутации — двух видов: подмена через `monkeypatch` внутри тестов (постоянная часть) и копии исходника в scratchpad `t_mut_walk/{m5,m6,m7,m11,m13,m15}/` с плагином `mutplug.py` (разовая проверка).

Общая команда T1: `python3 -m pytest tests/test_s18_t_model*.py tests/test_s18_t_walk*.py -q`
Команда копий (пример): `T_MUT_MOD=models_v2.s18.t_walk T_MUT_FILE=<scratchpad>/t_mut_walk/m5/t_walk.py PYTHONPATH=<scratchpad>/t_mut_walk python3 -W ignore -m pytest -p mutplug tests/test_s18_t_model*.py tests/test_s18_t_walk*.py -q`

| гейт | что | CHECK | EXPECT | EVIDENCE (12.11) |
|---|---|---|---|---|
| T1 | все тесты проходят на реализации автора | T1 | все прошли | `74 passed in 6.38s` |
| T2 | Н1: δ = 0 ⇒ ln C_T = ln C_R (модель, 3 формы); Н1 по рядам: C, X1_R, F, θ_R = rck побитно (5 рядов, боевые слои); Н2 на 1208 активных днях | `pytest tests/test_s18_t_model.py tests/test_s18_t_walk_real.py -q` | прошли | входят в T1 (74 passed) |
| T3 | положительность 𝓜_T (δ, z, ŝ_L = ŝ_p) и тождество разд. 4.1; формы T, T0, DT по независимому numpy; границы, признаки | `pytest tests/test_s18_t_model.py -q` | прошли | входят в T1 |
| T4 | градиент против разностей, 3 формы, пары u > ln κ; мутации detach (в lnc, в хвосте) | `pytest tests/test_s18_t_model_grad.py -q` | прошли | входят в T1 |
| T5 | PIT прохода (синтетика, реальное обучение δ): порча RV t⁺ > D, признаков/θ_R/C_R/F_fr дат ≥ конца месяца; контроль чувствительности | `pytest tests/test_s18_t_walk.py -k pit -q` | прошли | входят в T1 |
| T6 | база пары — выпущенный θ_R(d_j) (на синтетике и на 2198 днях реального окна); заморозка θ_R (AST + «бомба» на `fit_r`/`loss_r`) | `pytest tests/test_s18_t_walk.py tests/test_s18_t_walk_real.py -q` | прошли | входят в T1 |
| T7 | правило «2 из 3», ничья — больший λ, δ = 0 при отсутствии допущенных, T_b ∌ V_b, G независимо от rck.F_fr, включение 629/630 | детекторы в `test_s18_t_walk_h.py` | пусты на честном коде | входят в T1 |
| T8 | T-M5 «закрыто + 1» (3 варианта: closed_date = d; c, m по всем строкам; V со строками t⁺ > D) | `pytest tests/test_s18_t_walk_mut.py -k m5 -q` | падает на мутанте, проходит на коде | 3 passed в T1; копия m5: `1 failed, 73 passed` (honest_detectors) — поймана |
| T9 | T-M6 δ = 0 ≠ копия rck.C (2 варианта + реальные даты) | `… -k m6`; `test_s18_t_walk_real.py::test_m6…` | то же | 3+1 passed в T1; копия m6: `7 failed` (Н1 ×5, check_nest, honest_detectors) — поймана |
| T10 | T-M7 θ_R переобучается | `… -k m7`; `test_s18_t_walk.py::test_fit_month_refit…` | то же | passed в T1; копия m7: 10+ failed — поймана |
| T11 | T-M13 база пары — θ_R текущего месяца (V.mr/ep; F_fr) | `… -k m13` | то же | passed в T1; копия m13 (`frozen_parts` по θ последней строки): `4 failed` — поймана |
| T12 | T-M15: T_b ∋ V_b; «1 из 3»; δ = 0 нет в выборе; 0 в сетке; ничья меньшим λ; ρ_κ в валидации; включение < 630 | `… -k m15` | то же | passed в T1; копия m15 (T ∋ V): `1 failed` — поймана |
| T13 | T-M11 `--check` пишет файл (новый файл, перезапись выхода, `tree`); `--check-nest/-frozen/-grad` на боевых входах только читают | `… -k m11`; `test_s18_t_walk_real.py::test_check_commands…` | то же | passed в T1; копия m11: `3 failed` — поймана |

Закрыто 13 из 13 гейтов тестировщика. Вне гейтов — замечания автору (в отчёте): W.G6(б) красный (`--synth`: медиана δ̂0 = 0,0000 ∉ [0,35; 0,65]); причина — m в шкале R впитывает сдвиг уровня (проба: R-шкала 0,083 / 0,073 против 0,496 / 0,298 при m = 1). Мутации T-M1…T-M4, T-M8…T-M10, T-M12, T-M14 — листы T-DATA/T-REG/T-EVAL, здесь не проверялись.
