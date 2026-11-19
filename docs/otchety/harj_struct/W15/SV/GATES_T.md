# W15-SV — гейты тестировщика (вариант 03; раздел 3T пакета W15)

Тестировщик (`kodir`, не автор), 19.11.2026, 17:2x MSK по `date`. Код под тестом не менялся. Тесты: `tests/test_s18_wsv_{data,model,walk,run,adm,zz_guard}.py`, помощник `tests/s18_wsv_helpers.py`. Мутанты — копии в tmp_path; seeds тестов 85300…85399; допуск не запускался; боевые FREEZE/ADMIT, CHECKPOINT, ALL_TRIALS и каталог данных W15 не тронуты (сторож `zz_guard`).

CHECK (общий): `OMP_NUM_THREADS=2 python3 -m pytest tests/test_s18_wsv_*.py -q -p no:cacheprovider`
EXPECT: все passed. EVIDENCE: см. итог в ответе (прогон 17:2x).

| № | Гейт | Тест |
|---|---|---|
| T1 | склад: известный ответ (независимый расчёт по барам, бары r = 0), тождества Y⁺+Y⁻=Y, перестановка сохраняет RV и числа знаков и действует, PIT склада, запись (перезапись и нарушение тождеств отказаны) | `test_s18_wsv_data.py` (D1…D8 + 2 мутанта записи) |
| T2 | модель: Ньютон = независимый градиент и BFGS, свободный член без штрафа, отказы, смесь, нормировка и обрезка, части | `test_s18_wsv_model.py` (M1…M13 + гессиан) |
| T3 | проход: вложение в W9 побитно (пустой пул, нулевые наклоны), 75 месяцев с 2020-08-03, mean_T A = 1 для применённого множителя, PIT («закрыто + 1», нормировка, s), матрица зависимости от целей, леммы 1–2, части выпуска, маска, выравнивание склада | `test_s18_wsv_walk.py` (W1…W17 + нормировка по всей выборке) |
| T4 | run / check: реестр до прогона, повторная запись, `--check` только читает и не слеп, CLI с `__main__` (№ 187), REG.json | `test_s18_wsv_run.py` (R1…R5, CLI × 3) |
| T5 | допуск: эталон один, замок до расчёта, отказ до замка, исключение не снимает замок, sha по каждому файлу (№ 192), seeds, пороги A-B8/A-NZ/A-DEN | `test_s18_wsv_adm.py` (A1…A12) |
| T6 | сторож: боевые артефакты не тронуты; seeds тестов; литералы seeds допуска только в `wsv_adm.py` | `test_s18_wsv_zz_guard.py` |

Эквивалентный мутант (не засчитан): «A-NZ без `mv < m0`» — при доле оракула ≥ 0,40 и q̄_orc < q̄_W9 условие выполнено автоматически. Мутанты «Y⁻ := Y − Y⁺» и «s сокращается, значит не влияет» наблюдаемы только через столбец `s` (проверен PIT и известным ответом).

| T7 | (19.11, класс D1 листа BD) ворота свойства уровня в рабочем пути видят подмену строки применения множителя `lnR, m, nclip = SV.final(LT, LR)`: мутанты (а) clip(h − mean_T h) и «k_T применён» (`M.calibrate`) | `test_s18_wsv_gate_applied.py`: `run`/`--check` (prop_bad + sum_bad) слепы к обоим — xfail strict (дефект кода: `dA, ncT = SV.prop(LT)` считается отдельно от применённого `lnR`); `--pre` видит k_T (nest 6, лемма 1), слеп к (а) (level, nest, lemma = 0) — xfail strict |

| T8 | (19.11, повторная проверка исправления D1: `wsv_walk._applied` строки 85–109, `wsv_chk` строки 154–177) ворота видят оба мутанта строки применения: `run`/`--check` (prop_bad + sum_bad) и `--pre` level (нормировка (а) clip(h − mean_T h) и «k_T применён»); честный путь не изменился | `test_s18_wsv_gate_applied.py`: xfail сняты, 5 passed. CHECK: `python3 -W ignore -m pytest tests/test_s18_wsv_data.py tests/test_s18_wsv_model.py tests/test_s18_wsv_walk.py tests/test_s18_wsv_run.py tests/test_s18_wsv_adm.py tests/test_s18_wsv_gate_applied.py tests/test_s18_wsv_zz_guard.py -q`. EVIDENCE: 83 passed in 37.57 s |

Реестр: закрыто 8 из 8 (T1–T8); находки T7 (xfail) закрыты исправлением автора, xfail сняты.

| T9 | (19.11, после законной регистрации и расчёта; класс № 189/190/204 г) сторож `test_snapshot_files_untouched_by_real_check` требовал отсутствия `W15/SV` и краснел; `test_control_copy_is_clean` зависел от боевого реестра. Исправлено в тестах: сторож сверяет sha боевого каталога выходов и CHECKPOINT/ALL_TRIALS со снимком до тестов; контроль — реальный `w1_reg.require` на временном реестре без строк SV. Мутанты R1…R5 ловятся (R3 — проверка, пишущая файл, краснеет) | `test_s18_wsv_run.py`. CHECK: `python3 -W ignore -m pytest tests/test_s18_wsv_*.py tests/test_s18_whw_*.py -q`. EVIDENCE: 194 passed, 8 skipped |
