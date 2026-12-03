# GATES Л8-Т3 (тестировщик), 03.12.2026

## G1
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14b_hjx.py tests/test_gl3v_r14e_status142.py`
EXPECT: 0 failed
EVIDENCE: `16 passed, 14 warnings in 8.16s` (повтор после паузы: кодер пересобирал PRES/TAB, красного от пересборки не было).

## G2 — три мутанта (копия `/Users/nilysenok/.claude/jobs/1f358ca9/tmp/t3/`, запуск из копии)
CHECK/EVIDENCE:
- (г3) `achieved` в `cov/cells.py:91` по точной (`b <= tg`): `FAILED tests/test_gl3v_r14e_status142.py::test_build_achieved_by_recommended_on_synthetic_cells` (`assert (True is False)`: на h1 точная проходит, рекомендованная нет). `test_real_cells_achieved_is_by_recommended` на мутанте зелёный — старое слепое место.
- Основная строка слайда 7 — простая (график 0,3025/0,4266 вместо 0,2921/0,4117): `FAILED test_slides_7_and_25_main_harj_row_is_exact_and_differs_from_simple`, `график h1: 0,3025 ≠ 0,2921`.
- Основная строка слайда 25 — простая (QLIKE 0,3714/0,6357 вместо 0,3747/0,6360): тот же тест, `['h1: 0,3714', 'h5: 0,6357']`.
- Дополнительно в тестах (без копий): `test_mutation_build_achieved_by_exact_is_caught`, `test_mutation_slide7_main_row_is_simple_is_caught` (график, таблица 3.6, статус по отдельности), `test_mutation_slide25_main_row_is_simple_is_caught`.

## G3 — было → стало
| Тест | до `75a6aa523` | на `75a6aa523`..Л6 | сейчас |
|---|---|---|---|
| `test_written_tables_and_figures_carry_exact_harj` | слайды 7, 25: требовалась «HAR-J (точная)» | слайд 7: только `HJS in text`, слайд 25: `"HAR-J" in text` (ослаблен) | табличная часть прежняя; слайдовая часть вынесена в `test_slides_7_and_25_main_harj_row_is_exact_and_differs_from_simple` — числа и id точной версии из манифеста / `calc`, h1 и h5 различают точную и простую; сила выше исходной |
| `test_real_cells_achieved_is_by_recommended` | — | не менялся | не менялся (слеп к (г3), закрыт новым тестом на синтетике) |
Новые: `test_build_achieved_by_recommended_on_synthetic_cells`, `test_mutation_build_achieved_by_exact_is_caught`, `test_slides_7_and_25_…`, `test_mutation_slide7_…`, `test_mutation_slide25_…`.

## G4
`git status --porcelain --untracked-files=no | grep tests`: ` M tests/test_gl3v_r14b_hjx.py`, ` M tests/test_gl3v_r14e_status142.py` (+ этот файл). Код `models_v2/` не менялся мной.
Оговорка: слайд 25 проверен только по QLIKE (числа RMSE/MAE точной версии вне манифеста и `calc` не берутся без нового источника).
