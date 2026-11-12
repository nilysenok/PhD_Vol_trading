# GATES_B10_IMPL3_T — тесты S-B10-IMPL-3 (реестр, нулевая синтетика), тестировщик, 12.11.2026

Файлы: `tests/test_s18_b10_reg.py`, `test_s18_b10_reg_mut.py`, `test_s18_b10_reg_real.py`, `test_s18_b10_null.py`, `test_s18_b10_null_mut.py`. Код автора (`models_v2/`), `data/`, реестр, CHECKPOINT не менялись; регистратор тестируется на копиях в `tmp_path`, боевые файлы только читаются.
Мутант = подмена в самом модуле (`monkeypatch`: ADD, ADD_WIDE, base_n, `N.f0_of`, `N.BL.layers`) или копия порядка действий; тест утверждает, что честный детектор чист, а мутантный непуст. Команды — из корня, `python3 -W ignore -m pytest <файлы> -q`.

| id | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| T1 | `python3 -W ignore -m pytest tests/test_s18_b10_reg.py tests/test_s18_b10_reg_mut.py tests/test_s18_b10_reg_real.py tests/test_s18_b10_null.py tests/test_s18_b10_null_mut.py -q` | все прошли | 64 passed, 1 skipped (пропуск — `S_B10_NULL.csv` ещё не посчитан, проверка файла включится сама) |
| T2 реестр позже прогноза (№ 30, 174) | `… tests/test_s18_b10_reg_mut.py -k "after_forecast or parquet_exists"` | мутант пойман | 2 passed |
| T3 проверка по позиции (№ 164 / 166) | `… tests/test_s18_b10_reg_mut.py -k by_position` | мутант пойман | 1 passed |
| T4 N максимумом по всем `S.*.registered` (№ 178) | `… tests/test_s18_b10_reg_mut.py -k max_over_all` | мутант пойман | 1 passed |
| T5 N = числу строк (№ 103) и неверные ADD / ADD_WIDE | `… tests/test_s18_b10_reg_mut.py -k "n_equals_row_count or wrong_add"` | пойманы | 3 passed |
| T6 CHECKPOINT перезаписан одним ключом / слияние по устаревшему / запись до отказа (№ 145) | `… tests/test_s18_b10_reg_mut.py -k "overwritten or stale or before_checkpoint"` | пойманы | 3 passed |
| T7 `--check` пишет (№ 123) | `… tests/test_s18_b10_reg_mut.py tests/test_s18_b10_null_mut.py -k "writes or rewrites"` | пойманы | 3 passed |
| T8 D_M сокращён | `… tests/test_s18_b10_null_mut.py -k "dm_shortened or dm_sha"` | пойман (2198 дат, sha d / t⁺ разд. 9) | 2 passed |
| T9 нулевая синтетика на реальной RV; ноль со старым состоянием (π, β над реальной RV; архивное π) | `… tests/test_s18_b10_null_mut.py -k "synthetic_on_real or old_state or frozen or real_code"` | пойманы | 4 passed |
| T10 F⁰ синтетики = S-RCK вместо W5-G | `… tests/test_s18_b10_null_mut.py -k rck` | пойман (предпосылка: ряды различаются) | 2 passed |
| T11 меры: R_c по суммам со знаком; ρ_PK по неактивным датам; \|Δ\| со знаком; ddof = 0 | `… tests/test_s18_b10_null_mut.py -k "r_c or rho_pk or abs_bounds or ddof"` | пойманы | 4 passed |
| T12 боевой реестр: 5 строк по id, `registered_at` раньше mtime 6 parquet `B10/`, N 863 / 3431 из своего ключа | `… tests/test_s18_b10_reg_real.py -rA` | 5 passed (не пропущены) | 5 passed; `b10_reg --check`: ok, N 863 / 3431, parquet 6 |

Не покрыто (честно): `b10_null.check()` на настоящем `S_B10_NULL.csv` (файла нет; тест включится сам, пересчёт seed 0 — минуты); `--run` нулевой синтетики не запускался (счёт — лист автора).
